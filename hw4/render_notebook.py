"""Execute the saved-results notebook without model or API calls."""

import asyncio
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main() -> None:
    if sys.platform == "win32":
        # ZeroMQ needs add_reader support on Windows.
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    path = Path(__file__).with_name("llm_annotation.ipynb").resolve()
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(
        notebook, timeout=120,
        resources={"metadata": {"path": str(path.parent)}}
    )
    client.execute()
    nbformat.write(notebook, path)


if __name__ == "__main__":
    main()

