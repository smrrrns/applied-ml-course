from hashlib import md5
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile

import pandas as pd


def load_relevance_data(cache_dir: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Return one row per vote and reference labels indexed by task."""
    base_url = "https://tlk.s3.yandex.net/dataset/crowd-kit/"
    archive = cache_dir / "relevance-2.zip"
    checksum = cache_dir / "relevance-2.md5"
    cache_dir.mkdir(parents=True, exist_ok=True)

    def verify(zip_path: Path, checksum_path: Path) -> None:
        expected = checksum_path.read_text(encoding="ascii").strip()
        if md5(zip_path.read_bytes()).hexdigest() != expected:
            raise OSError("Relevance-2 archive does not match its checksum.")

    if not (archive.is_file() and checksum.is_file()):
        # Cache only downloads that pass the published checksum.
        with TemporaryDirectory(dir=cache_dir) as temporary_dir:
            downloaded_zip = Path(temporary_dir) / archive.name
            downloaded_checksum = Path(temporary_dir) / checksum.name
            urlretrieve(base_url + archive.name, downloaded_zip)
            urlretrieve(base_url + checksum.name, downloaded_checksum)
            verify(downloaded_zip, downloaded_checksum)
            downloaded_zip.replace(archive)
            downloaded_checksum.replace(checksum)
    else:
        verify(archive, checksum)

    # Close the ZIP and both CSV streams after reading them.
    with ZipFile(archive) as dataset:
        with dataset.open("relevance-2/crowd_labels.csv") as labels:
            votes = pd.read_csv(labels).rename(columns={"performer": "worker"})
        with dataset.open("relevance-2/gt.csv") as reference:
            gold = pd.read_csv(reference).set_index("task")["label"]
    return votes, gold.rename("true_label")
