"""Offline Qwen inference. Run from the homework directory."""

import hashlib
import json
import os
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator
from urllib.request import ProxyHandler, Request, build_opener

from common import (
    CACHE,
    ENGLISH,
    OUT,
    PROMPT,
    SHORT,
    TOPICS,
    messages,
    save,
    subset,
)

URL = "http://127.0.0.1:18446"
HTTP = build_opener(ProxyHandler({}))
SMALL = "Qwen3-0.6B"
LARGE = "Qwen3-1.7B"
INSTRUCT = "Qwen3-4B-Instruct-2507"
HASHES = {
    INSTRUCT: (
        "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"
    ),
    SMALL: "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031",
    LARGE: "061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a",
}
LONG = PROMPT.replace(
    "Верни только одну цифру без пояснений.",
    "Начни с цифры класса, затем кратко объясни выбор.",
)
NAMED = (
    "Выбери главную тему этой новости. Варианты: "
    + ", ".join(TOPICS)
    + ". Смерть человека относится к происшествиям. "
    "Напиши только название темы из списка."
)
VARIANTS = {"RU": PROMPT, "EN": ENGLISH, "Compact": SHORT, "Explain": LONG}


@contextmanager
def server(model: str) -> Iterator[None]:
    path = CACHE / (model + ".gguf")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != HASHES[model]:
            raise ValueError("Unexpected weights")
    args = [
        str(CACHE / "cpu" / "llama-server.exe"), "-m", str(path),
        "--offline", "--host", "127.0.0.1", "--port", "18446",
        "--reasoning", "off", "--no-cache-prompt", "-c", "4096",
        "-t", "4", "-np", "1", "--no-webui",
    ]
    env = {k: v for k, v in os.environ.items() if k != "GROQ_API_KEY"}
    process = subprocess.Popen(
        args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        env=env, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    try:
        for _ in range(120):
            if process.poll() is not None:
                raise RuntimeError("Local server failed to start")
            try:
                with HTTP.open(URL + "/health", timeout=1):
                    break
            except OSError:
                time.sleep(1)
        else:
            raise TimeoutError("Model did not load")
        yield
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=15)


def infer(chat: list[dict], limit: int, restrict: bool = False) -> dict:
    params = {
        "messages": chat, "temperature": 0, "max_tokens": limit,
        "seed": 42, "cache_prompt": False,
    }
    if restrict:
        # GBNF restricts generation to one of the six class names.
        names = [json.dumps(t, ensure_ascii=False) for t in TOPICS]
        params["grammar"] = "root ::= " + " | ".join(names)
    body = json.dumps(params).encode()
    request = Request(
        URL + "/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"},
    )
    stamp = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    with HTTP.open(request, timeout=240) as response:
        result = json.load(response)
    return {
        "utc": stamp, "seconds": time.perf_counter() - start,
        "inputs": result["usage"]["prompt_tokens"],
        "outputs": result["usage"]["completion_tokens"],
        "answer": result["choices"][0]["message"]["content"].strip(),
    }


def evaluate(
    model: str, part: str, variants: dict[str, str],
    out: Path = OUT,
) -> None:
    rows = subset(part)
    for name, prompt in variants.items():
        retry = name == "Retry"
        if retry:
            base = out / f"{part}_{model}_Grammar.json"
            if not base.exists():
                evaluate(model, part, {"Grammar": prompt}, out=out)
            original = json.loads(base.read_text("utf8"))
        path = out / f"{part}_{model}_{name}.json"
        log = json.loads(path.read_text("utf8")) if path.exists() else {}
        for key, row in rows.items():
            chat = messages(prompt, row.title)
            if name in ("Named", "TitleFirst", "Grammar", "Retry"):
                content = f"Заголовок: {row.title}\n{prompt}"
                chat = [{"role": "user", "content": content}]
            if name in ("Grammar", "Retry"):
                chat_key = ["grammar", chat]
            else:
                chat_key = chat
            digest = hashlib.sha256(json.dumps(chat_key).encode())
            digest = digest.hexdigest()
            if key in log:
                assert log[key]["digest"] == digest
                continue
            detailed = name == "Explain"
            if retry and original[key]["pred"] != "?":
                log[key] = original[key]
                save(path, log)
                continue
            limit = 20 if retry else (40 if detailed else 8)
            result = infer(chat, limit, name in ("Grammar", "Retry"))
            if retry:
                # Include the failed initial completion in the policy cost.
                for field in ("inputs", "outputs", "seconds"):
                    result[field] += original[key][field]
            answer = result.pop("answer")
            prediction = answer[:1] if detailed else answer
            if name in ("Named", "Grammar", "Retry"):
                names = {t.casefold(): str(i) for i, t in enumerate(TOPICS)}
                prediction = names.get(answer.casefold().strip(' ."«»'), "?")
            result["pred"] = prediction
            result["digest"] = digest
            log[key] = result
            save(path, log)
        print(part, model, name, len(log), flush=True)
