"""Read Fashion Product Images and prepare fixed splits."""

import csv
import hashlib
from collections import Counter
from dataclasses import dataclass
from io import TextIOWrapper
from pathlib import Path, PurePosixPath
from random import Random
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile


@dataclass(frozen=True)
class Product:
    """An archive member and its optional class index."""

    member: str
    label: int | None


def ensure_archive(archive_path: Path, url: str) -> None:
    """Download once and keep only a ZIP with the expected catalog."""
    if archive_path.is_file():
        return
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=archive_path.parent) as temp_dir:
        temporary = Path(temp_dir) / archive_path.name
        try:
            with urlopen(url, timeout=60) as response:
                with temporary.open("wb") as target:
                    copyfileobj(response, target, length=1024 * 1024)
            with ZipFile(temporary) as archive:
                if not any(
                    PurePosixPath(member).name == "styles.csv"
                    for member in archive.namelist()
                ):
                    raise ValueError("styles.csv is missing from the archive")
        except (URLError, OSError, BadZipFile, ValueError) as error:
            raise RuntimeError(
                f"Download failed. Save the original Kaggle ZIP to "
                f"{archive_path} and rerun this cell."
            ) from error
        temporary.replace(archive_path)


def load_records(
    archive_path: Path, classes: tuple[str, ...]
) -> list[Product]:
    """Match catalog rows to images and discard exact duplicates."""
    class_to_label = {name: index for index, name in enumerate(classes)}
    records = []
    fingerprints = set()
    with ZipFile(archive_path) as archive:
        members = archive.namelist()
        catalogs = [
            item for item in members
            if PurePosixPath(item).name == "styles.csv"
        ]
        if not catalogs:
            raise ValueError("styles.csv is missing from the archive")
        images = {}
        for member in sorted(members, key=lambda x: (x.count("/"), x)):
            path = PurePosixPath(member)
            if path.parent.name == "images" and path.suffix.lower() == ".jpg":
                images.setdefault(path.stem, member)
        with archive.open(catalogs[0]) as source:
            catalog = csv.DictReader(
                TextIOWrapper(source, encoding="utf-8-sig")
            )
            for row in catalog:
                label = class_to_label.get(row.get("articleType"))
                member = images.get(row.get("id"))
                if label is None or member is None:
                    continue
                image = archive.read(member)
                if not image:
                    continue
                fingerprint = hashlib.sha256(image).digest()
                if fingerprint not in fingerprints:
                    fingerprints.add(fingerprint)
                    records.append(Product(member, label))
    return records


def split_records(
    records: list[Product],
    classes: tuple[str, ...],
    images_per_class: int,
    seed: int,
) -> dict[str, list[Product]]:
    """Sample each class reproducibly and hide the unlabeled targets."""
    splits: dict[str, list[Product]] = {
        name: [] for name in ("labeled", "unlabeled", "validation", "test")
    }
    counts = Counter(item.label for item in records)
    rng = Random(seed)
    for label, name in enumerate(classes):
        if counts[label] < images_per_class:
            raise ValueError(f"{name} has only {counts[label]} usable images")
        members = sorted(
            (item for item in records if item.label == label),
            key=lambda item: item.member,
        )
        sample = rng.sample(members, images_per_class)
        train_end = images_per_class * 50 // 100
        pool_end = images_per_class * 70 // 100
        val_end = images_per_class * 85 // 100
        splits["labeled"].extend(sample[:train_end])
        splits["unlabeled"].extend(
            Product(item.member, None) for item in sample[train_end:pool_end]
        )
        splits["validation"].extend(sample[pool_end:val_end])
        splits["test"].extend(sample[val_end:])
    for part in splits.values():
        rng.shuffle(part)
    members = [item.member for part in splits.values() for item in part]
    if len(set(members)) != len(members):
        raise ValueError("An image appears in more than one split")
    return splits
