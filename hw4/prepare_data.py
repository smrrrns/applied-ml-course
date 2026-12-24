"""Restore locally the exact 144 benchmark headlines and manual labels."""

import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from common import DATA, RESOLVED_NAME

MANIFEST = Path(__file__).with_name("annotations.json")
ROWS_URL = "https://datasets-server.huggingface.co/rows"
PAGE_SIZE = 100


def fetch_page(offset: int) -> dict[int, dict]:
    query = urlencode({
        "dataset": "TopicNet/Lenta", "config": "default", "split": "train",
        "offset": offset, "length": PAGE_SIZE,
    })
    request = Request(
        f"{ROWS_URL}?{query}", headers={"Accept-Encoding": "gzip"}
    )
    with urlopen(request, timeout=60) as response:
        payload = response.read()

    if payload.startswith(b"\x1f\x8b"):
        payload = gzip.decompress(payload)
    return {entry["row_idx"]: entry["row"]
            for entry in json.loads(payload)["rows"]}


def match(records: list[dict], titles: dict[int, dict]) -> list[dict]:
    resolved = []
    for item in records:
        source = titles.get(item["source_row"])
        if source is None or str(source["id"]) != item["source_id"]:
            raise ValueError(f"Dataset row changed: {item['example_id']}")

        title = " ".join(source["title"].split())
        if sha256(title.encode()).hexdigest() != item["title_sha256"]:
            raise ValueError(f"Dataset headline changed: {item['example_id']}")

        keys = ("example_id", "label", "uncertain", "split")
        row = {key: item[key] for key in keys}
        resolved.append({**row, "title": title})
    return resolved


def main() -> None:
    records = json.loads(MANIFEST.read_text(encoding="utf-8"))
    offsets = sorted({row["source_row"] // PAGE_SIZE * PAGE_SIZE
                      for row in records})
    titles = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for page in pool.map(fetch_page, offsets):
            titles.update(page)

    resolved = match(records, titles)
    DATA.mkdir(exist_ok=True)
    path = DATA / RESOLVED_NAME
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(resolved, ensure_ascii=False), encoding="utf-8"
    )
    temporary.replace(path)
    print(f"Prepared {len(resolved)} local benchmark rows.")


if __name__ == "__main__":
    main()
