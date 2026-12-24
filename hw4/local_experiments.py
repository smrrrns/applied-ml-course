"""Local experiments, GEPA prompt search, and aggregate results."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from common import (
    DATA,
    OUT,
    PROMPT,
    RATES,
    SHORT,
    check_split,
    messages,
    price_tokens,
    save,
    score,
    subset,
)
from gepa import optimize
from gepa.adapters.default_adapter.default_adapter import EvaluationResult
from local_inference import (
    INSTRUCT,
    LARGE,
    NAMED,
    SMALL,
    VARIANTS,
    evaluate,
    infer,
    server,
)

EXTRA = {
    "TitleFirst": SHORT, "Named": NAMED, "Grammar": NAMED, "Retry": NAMED,
}

def read(path: str) -> dict:
    return json.loads((OUT / path).read_text("utf8"))


def variants(model: str) -> dict[str, str]:
    options = VARIANTS
    if model == LARGE:
        options = {"RU": PROMPT, "Compact": SHORT}
    choices = {**options, **EXTRA}
    if model != LARGE:
        suffix = "" if model == SMALL else "_4b"
        choices["GEPA"] = read(f"gepa{suffix}.json")["prompt"]
    return choices


def freeze() -> None:
    """Choose one variant per model before opening held-out predictions."""
    path = OUT / "selection.json"
    if path.exists():
        return
    rows = subset("validation")
    choices = {}
    for model in (SMALL, LARGE, INSTRUCT):
        ranking = {}
        for name in variants(model):
            data = read(f"validation_{model}_{name}.json")
            answers = {i: r["pred"] for i, r in data.items()}
            metrics = score(rows, answers)
            tokens = sum(r["inputs"] + r["outputs"] for r in data.values())
            ranking[name] = (metrics["macro_f1"], metrics["accuracy"], -tokens)
        choices[model] = max(ranking, key=ranking.get)
    stamp = datetime.now(timezone.utc).isoformat()
    save(path, {"utc": stamp, "best": choices})


def final() -> None:
    plan = read("selection.json")
    for model, choice in plan["best"].items():
        selected = {"RU": PROMPT, choice: variants(model)[choice]}
        with server(model):
            evaluate(model, "test", selected)


def validation() -> None:

    with server(SMALL):
        evaluate(SMALL, "validation", VARIANTS)
        search(SMALL)
        evaluate(SMALL, "validation", EXTRA)
    with server(LARGE):
        evaluate(LARGE, "validation", {"RU": PROMPT, "Compact": SHORT})
        evaluate(LARGE, "validation", EXTRA)
    with server(INSTRUCT):
        evaluate(INSTRUCT, "validation", {**VARIANTS, **EXTRA})
        search(INSTRUCT)

REFLECTION = """Улучши инструкцию для классификатора русских новостей.
Сохрани все шесть классов и номера. Модель должна вернуть ровно одну цифру.
Обобщи ошибки, не копируй примеры. Верни только новую короткую инструкцию
на русском в блоке из трех обратных кавычек.
Текущая инструкция:
<curr_param>
Примеры с обратной связью:
<side_info>"""


def feedback(data: dict, answer: str) -> EvaluationResult:
    label = data["answer"]
    return EvaluationResult(
        score=float(answer.strip() == label),
        feedback=f"Expected only digit {label}. Received {answer!r}.",
    )


def search(model: str, out: Path = OUT) -> None:
    suffix = {SMALL: "", LARGE: "_17b"}.get(model, "_4b")
    result_file = out / f"gepa{suffix}.json"
    if result_file.exists():
        return
    cache_file = out / f"search_cache{suffix}.json"
    log = {}
    if cache_file.exists():
        log = json.loads(cache_file.read_text("utf8"))
    validation = subset("validation")
    base_file = out / f"validation_{model}_Compact.json"
    prior = json.loads(base_file.read_text("utf8"))

    def cached(chat: list[dict], role: str = "task") -> str:
        key = hashlib.sha256(json.dumps(chat).encode()).hexdigest()
        if key not in log:
            record = infer(chat, 8 if role == "task" else 320)
            log[key] = dict(record, role=role)
            save(cache_file, log)
        return log[key]["answer"]

    def reflect(prompt: str) -> str:
        return cached([{"role": "user", "content": prompt}], "reflection")

    def examples(part: str) -> list[dict]:
        return [
            {"input": row.title, "answer": str(row.label)}
            for row in subset(part).values()
        ]

    # Reuse the initial validation predictions without charging them twice.
    for key in validation:
        record = prior[key]
        log[record["digest"]] = dict(
            record, answer=record["pred"], role="reuse"
        )
    save(cache_file, log)
    result = optimize(
        seed_candidate={"instruction": SHORT},
        trainset=examples("gepa"), valset=examples("validation"),
        task_lm=cached, evaluator=feedback, reflection_lm=reflect,
        reflection_prompt_template=REFLECTION, reflection_minibatch_size=8,
        skip_perfect_score=False, max_metric_calls=144, seed=42,
        raise_on_exception=True, display_progress_bar=False,
    )
    best = result.best_candidate["instruction"]
    selected = {}
    for key, row in validation.items():
        chat = messages(best, row.title)
        digest = hashlib.sha256(json.dumps(chat).encode()).hexdigest()
        record = log[digest]
        selected[key] = dict(record, pred=record["answer"], digest=digest)
    save(out / f"validation_{model}_GEPA.json", selected)
    save(result_file, {
        "prompt": best, "accuracy": result.val_aggregate_scores,
        "evaluations": result.total_metric_calls,
    })

def usage(records: list[dict]) -> dict:
    return {
        "N": len(records),
        "Вход": sum(r["inputs"] for r in records),
        "Выход": sum(r["outputs"] for r in records),
        "Секунды": round(sum(r["seconds"] for r in records), 3),
    }


def quality(rows: dict, log: dict) -> dict:
    answers = {i: record["pred"] for i, record in log.items()}
    metrics = score(rows, answers)
    return {
        "Верно": sum(str(row.label) == answers[i] for i, row in rows.items()),
        "Accuracy": round(metrics["accuracy"], 4),
        "Macro-F1": round(metrics["macro_f1"], 4),
        "Сбои формата": metrics["invalid"],
        **usage(list(log.values())),
    }


def estimate(model: str, stats: dict) -> float:
    return round(price_tokens(model, stats["Вход"], stats["Выход"]), 8)


def measure_rows(part: str, plans: dict) -> list:
    rows = subset(part)
    result = []
    for model, names in plans.items():
        for name in names:
            log = read(f"{part}_{model}_{name}.json")
            label = {"Модель": model.split("-")[1], "Промпт": name}
            result.append({**label, **quality(rows, log)})
    return result


def time_windows() -> list:
    result = []
    for window in ("first", "last", "day"):
        log = read(f"timing_{window}.json")
        for model in RATES:
            calls = [r for r in log.values() if r["model"] == model]
            assert len(calls) == 6
            stats = usage(calls)
            result.append({
                "UTC": calls[0]["utc"][11:19],
                "До UTC": calls[-1]["utc"][11:19],
                "Модель": model.split("/")[-1],
                **stats,
                "Медиана, с": round(median(r["seconds"] for r in calls), 3),
                "Ожидание, с": round(sum(r["wait"] for r in calls), 3),
                "429": sum(r["limited"] for r in calls),
                "Формат OK": sum(r["valid"] for r in calls),
                "Оценка, USD": estimate(model, stats),
            })
    return result


def aggregate() -> dict:
    plan = read("selection.json")
    saved = json.loads(
        Path(__file__).with_name("summary.json").read_text("utf-8")
    )
    timing = saved["timing"]
    if all((OUT / f"timing_{tag}.json").is_file()
           for tag in ("first", "last", "day")):
        timing = time_windows()

    validation = measure_rows(
        "validation", {model: variants(model) for model in plan["best"]}
    )
    final = []
    stable = []
    rows = subset("test")
    certain = {i: r for i, r in rows.items() if not r.uncertain}
    assert len(rows) == 72 and len(certain) == 65
    for model, choice in plan["best"].items():
        for name in dict.fromkeys(["RU", choice]):
            label = {"Модель": model.split("-")[1], "Промпт": name}
            data = read(f"test_{model}_{name}.json")
            assert all(r["utc"] >= plan["utc"] for r in data.values())
            final.append({**label, **quality(rows, data)})
            filtered = {i: data[i] for i in certain}
            stable.append({**label, **quality(certain, filtered)})
    search = []
    for model, suffix in (("0.6B", ""), ("4B", "_4b")):
        cache = list(read(f"search_cache{suffix}.json").values())
        for role in ("task", "reflection", "reuse"):
            records = [r for r in cache if r["role"] == role]
            search.append({"Модель": model, "Этап": role, **usage(records)})
    return {
        "split": check_split(DATA),
        "validation": validation, "search": search,
        "evaluations": [
            {
                "Модель": name,
                "Проверок": read(f"gepa{suffix}.json")["evaluations"],
                "Accuracy кандидатов": read(f"gepa{suffix}.json")["accuracy"],
            }
            for name, suffix in (("0.6B", ""), ("4B", "_4b"))
        ],
        "selection": plan, "test": final, "stable": stable,
        "timing": timing,
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "step", choices=["validation", "freeze", "final", "report"]
    )
    step = parser.parse_args().step
    if step == "report":
        save(OUT / "aggregate.json", aggregate())
    else:
        {"validation": validation, "freeze": freeze, "final": final}[step]()
