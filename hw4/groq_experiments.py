"""Groq experiments, prompt optimization, and time-window measurements."""

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from common import (
    DATA,
    ENGLISH,
    GPT,
    MODEL,
    OUT,
    PROBES,
    PROMPT,
    SHORT,
    api_key,
    check_split,
    load_benchmark,
    messages,
    payload,
    price_tokens,
    save,
    score,
)
from gepa import optimize
from gepa.adapters.default_adapter.default_adapter import EvaluationResult

CACHE = OUT / "groq_v1.json"
RU = PROMPT.replace("Верни только одну цифру без пояснений.", "")
EN = ENGLISH.replace("Return one digit only, no explanation.", "")
COMPACT = SHORT.replace("Только цифра: ", "")
FORMAT = (
    "\nДля каждого номера верни код темы. Только JSON вида "
    '{"1":0,"2":3}, без пояснений.'
)
EN_FORMAT = (
    "\nReturn the topic code for each number. Only JSON like "
    '{"1":0,"2":3}, no explanation.'
)
LOG = json.loads(CACHE.read_text("utf8")) if CACHE.exists() else {}
LAST = {}


def make_request(data: bytes) -> Request:
    """Build the common request without exposing the API key."""
    return Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=data,
        headers={
            "Authorization": "Bearer " + api_key(),
            "Content-Type": "application/json",
            "User-Agent": "course-pilot/1.0",
        },
    )


def call(model: str, chat: list[dict], stage: str, limit: int = 1024) -> dict:
    body = dict(
        model=model,
        messages=chat,
        temperature=0,
        reasoning_effort="none" if model == MODEL else "low",
        max_completion_tokens=limit,
    )
    data = json.dumps(body).encode()
    key = hashlib.sha256(data).hexdigest()
    if key in LOG and "answer" in LOG[key]:
        return LOG[key]
    if not LIVE:
        raise RuntimeError("Cache miss in offline mode")
    request = make_request(data)
    row = LOG.setdefault(
        key, dict(stage=stage, model=model, wait=0, limited=0, seconds=0)
    )
    for attempt in range(2):
        delay = max(0, LAST.get(model, 0) - time.monotonic())
        if delay:
            time.sleep(delay)
            row["wait"] += delay
        start = time.monotonic()
        LAST[model] = start + 6.2
        row["utc"] = datetime.now(timezone.utc).isoformat()
        try:
            with urlopen(request, timeout=60) as response:
                result = json.load(response)
                left = response.headers.get("x-ratelimit-remaining-requests")
        except HTTPError as exc:
            if exc.code != 429:
                raise
            row["limited"] += 1
            row["seconds"] += time.monotonic() - start
            save(CACHE, LOG)
            delay = float(exc.headers.get("retry-after", "60")) + 1
            if attempt or delay > 90:
                raise
            LAST[model] = time.monotonic() + delay
            continue
        row["seconds"] += time.monotonic() - start
        row.update(
            answer=result["choices"][0]["message"]["content"] or "",
            inputs=result["usage"]["prompt_tokens"],
            outputs=result["usage"]["completion_tokens"],
            left=left,
        )
        save(CACHE, LOG)
        print(stage, left, row["inputs"], row["outputs"], flush=True)
        return row
    raise RuntimeError("No response")


def batches(part: str, size: int = 12) -> list[dict]:
    rows, split = load_benchmark(DATA)
    ids = sorted(k for k in rows if split[k] == part)
    return [
        {k: rows[k] for k in ids[i : i + size]}
        for i in range(0, len(ids), size)
    ]


def titles(group: dict) -> str:
    return json.dumps(
        {str(i): r.title for i, r in enumerate(group.values(), 1)},
        ensure_ascii=False,
    )


def parse(text: str, n: int) -> list[str]:
    pairs = json.loads(
        text.strip().removeprefix("```json").strip().removesuffix("```"),
        object_pairs_hook=list,
    )
    obj = dict(pairs)
    if len(pairs) != n or len(obj) != n:
        raise ValueError("Missing or repeated ID")
    values = [str(obj[str(i)]) for i in range(1, n + 1)]
    if not set(values) <= set("012345"):
        raise ValueError("Invalid topic")
    return values

ARRAY = "\nВерни только JSON-массив кодов тем в порядке заголовков."
OPTIONS = {
    "RU": RU + FORMAT,
    "EN": EN + EN_FORMAT,
    "Compact": COMPACT + FORMAT,
    "Array": COMPACT + ARRAY,
}


def evaluate(
    model: str,
    name: str,
    prompt: str,
    part: str = "validation",
    size: int = 12,
) -> dict:
    answers, rows, logs = {}, {}, []
    for group in batches(part, size):
        row = call(model, messages(prompt, titles(group)), part + name)
        logs.append(row)
        try:
            if name == "Array":
                text = row["answer"].strip().removeprefix("```json")
                values = json.loads(text.removesuffix("```"))
                if not isinstance(values, list):
                    raise ValueError("Expected list")
                pred = [str(x) for x in values]
                if not set(pred) <= set("012345"):
                    raise ValueError("Unexpected class")
            else:
                pred = parse(row["answer"], len(group))
            if len(pred) != len(group):
                raise ValueError("Unexpected count")
        except (ValueError, KeyError, TypeError, AssertionError):
            pred = ["invalid"] * len(group)
        answers.update(zip(group, pred, strict=True))
        rows.update(group)
    stable = {k: v for k, v in rows.items() if not v.uncertain}
    clean = score(stable, {k: answers[k] for k in stable})
    return dict(
        model=model,
        name=name,
        n=len(rows),
        calls=len(logs),
        **score(rows, answers),
        stable=clean,
        **{
            k: sum(r[k] for r in logs)
            for k in ("inputs", "outputs", "seconds", "wait", "limited")
        },
    )


def validate() -> list[dict]:
    results = [
        evaluate(m, name, p)
        for name, p in OPTIONS.items()
        for m in (MODEL, GPT)
    ]
    results.append(evaluate(MODEL, "Single", OPTIONS["RU"], size=1))
    save(OUT / "cloud_val.json", results)
    return results

LIVE = False


REFLECT = """Улучши правила выбора темы русской новости по результатам.
Сохрани шесть тем и нумерацию 0-5. Не копируй сами новости.
Не добавляй формат ответа, он задан отдельно. Дай короткую инструкцию
в блоке из трех обратных кавычек.
<curr_param>
<side_info>"""


def samples(part: str) -> list[dict]:
    return [
        {
            "input": titles(group),
            "answer": [str(row.label) for row in group.values()],
        }
        for group in batches(part)
    ]


def feedback(data: dict, answer: str) -> EvaluationResult:
    gold = data["answer"]
    try:
        pred = parse(answer, len(gold))
    except (ValueError, KeyError, TypeError):
        return EvaluationResult(score=0.0, feedback="Invalid IDs or codes")
    hits = sum(a == b for a, b in zip(pred, gold, strict=True))
    return EvaluationResult(
        score=hits / len(gold),
        feedback=f"Correct in batch: {hits}/{len(gold)}",
    )


def task(chat: list[dict]) -> str:
    prompt = chat[0]["content"] + FORMAT
    return call(GPT, messages(prompt, chat[1]["content"]), "search")["answer"]


def reflect(prompt: str) -> str:
    chat = [{"role": "user", "content": prompt}]
    return call(GPT, chat, "reflection")["answer"]


def search_prompt() -> dict:
    path = OUT / "cloud_gepa.json"
    if path.exists():
        return json.loads(path.read_text("utf8"))
    result = optimize(
        seed_candidate={"instruction": COMPACT},
        trainset=samples("gepa"),
        valset=samples("validation"),
        task_lm=task,
        evaluator=feedback,
        reflection_lm=reflect,
        reflection_prompt_template=REFLECT,
        reflection_minibatch_size=2,
        skip_perfect_score=False,
        max_metric_calls=16,
        seed=42,
        raise_on_exception=True,
        display_progress_bar=False,
    )
    best = result.best_candidate["instruction"] + FORMAT
    record = dict(
        prompt=best,
        scores=result.val_aggregate_scores,
        evaluations=result.total_metric_calls,
        metrics=evaluate(GPT, "GEPA", best),
    )
    save(path, record)
    return record

LOCK = OUT / "groq_selection.json"


def price(row: dict) -> float:
    return price_tokens(row["model"], row["inputs"], row["outputs"])


def choose(rows: list[dict]) -> dict:
    winner = min(
        rows,
        key=lambda r: (-r["macro_f1"], -r["accuracy"], price(r), r["name"]),
    )
    return {"model": winner["model"], "name": winner["name"]}


def run(final: bool) -> None:
    split = check_split(DATA)
    result = search_prompt()
    validation = validate() + [result["metrics"]]
    eligible = [r for r in validation if r["name"] != "Single"]
    selection = [
        choose([r for r in eligible if r["model"] == m]) for m in (MODEL, GPT)
    ]
    decision = dict(
        selected=selection,
        primary=choose(eligible),
        prompts={**OPTIONS, "GEPA": result["prompt"]},
    )
    if LOCK.exists():
        if json.loads(LOCK.read_text("utf8")) != decision:
            raise ValueError("Frozen experiment changed")
    else:
        save(LOCK, decision)
    if not final:
        return

    tests = []
    for item in selection:
        for name in dict.fromkeys(["RU", item["name"]]):
            tests.append(
                evaluate(
                    item["model"], name, decision["prompts"][name], "test"
                )
            )
    costs = []
    for stage in ("search", "reflection", "all"):
        records = [
            r for r in LOG.values() if stage == "all" or r["stage"] == stage
        ]
        costs.append(
            dict(
                stage=stage,
                calls=len(records),
                usd=sum(map(price, records)),
                **{
                    k: sum(r[k] for r in records)
                    for k in (
                        "inputs",
                        "outputs",
                        "seconds",
                        "wait",
                        "limited",
                    )
                },
            )
        )
    for row in validation + tests:
        row["usd"] = price(row)
    report = dict(
        split=split,
        validation=validation,
        test=tests,
        primary=decision["primary"],
        costs=costs,
        scores=result["scores"],
        evaluations=result["evaluations"],
    )
    save(Path(__file__).with_name("groq_summary.json"), report)

def measure(window: str) -> None:
    if not LIVE:
        raise RuntimeError("Timing requires --live")
    path = OUT / f"timing_{window}.json"
    log = json.loads(path.read_text("utf8")) if path.exists() else {}
    for i, title in enumerate(PROBES):
        # Alternate request order to balance any warm-up effects.
        for model in ((MODEL, GPT) if i % 2 == 0 else (GPT, MODEL)):
            key = f"{model}:{i}"
            if key in log and "seconds" in log[key]:
                continue
            body = payload(title)
            if model == GPT:
                body.update(
                    model=GPT, reasoning_effort="low",
                    max_completion_tokens=256,
                )
            request = make_request(json.dumps(body).encode())
            row = log.setdefault(key, {
                "model": model, "wait": 0.0, "limited": 0, "retry_s": 0.0,
            })
            for attempt in range(2):
                start = time.perf_counter()
                row["utc"] = datetime.now(timezone.utc).isoformat()
                try:
                    with urlopen(request, timeout=40) as response:
                        result = json.load(response)
                except HTTPError as error:
                    if error.code != 429:
                        print("Stopped: HTTP", error.code)
                        return
                    row["limited"] += 1
                    row["retry_s"] += time.perf_counter() - start
                    save(path, log)
                    delay = float(error.headers.get("retry-after", "60"))
                    if attempt or delay > 90:
                        return
                    before = time.perf_counter()
                    time.sleep(delay + 1)
                    row["wait"] += time.perf_counter() - before
                    save(path, log)
                else:
                    row["seconds"] = time.perf_counter() - start
                    row["inputs"] = result["usage"]["prompt_tokens"]
                    row["outputs"] = result["usage"]["completion_tokens"]
                    text = result["choices"][0]["message"]["content"] or ""
                    row["valid"] = text.strip() in list("012345")
                    save(path, log)
                    break
    print(window, len(log))

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--timing", choices=["first", "last", "day"])
    args = parser.parse_args()
    LIVE = args.live
    if args.timing:
        measure(args.timing)
    else:
        run(args.final)
