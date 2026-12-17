"""Data archives: download from Zenodo, checksum and extraction.

Each set (train-100, ..., val, test) has two archives, one with the Sentinel-1
tiles (``s1``) and one with the AGB label maps (``agb``). An archive is
extracted to ``<data_dir>/<archive name without .tar.gz>/``.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml

from gfm_agb.config import ConfigError, repo_root
from gfm_agb.data import DataError
from gfm_agb.data.download import Log, download
from gfm_agb.data.splits import SETS

CONTENTS: tuple[str, ...] = ("s1", "agb")
ZENODO_URL = "https://zenodo.org/api/records/{record}/files/{name}/content"
MARKER = ".extraction_done"
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class Archive:
    name: str
    set_name: str
    content: str
    sha256: str | None

    @property
    def stem(self) -> str:
        return self.name.removesuffix(".tar.gz")


@dataclass(frozen=True)
class DataConfig:
    zenodo_record: int | None
    archives: tuple[Archive, ...]

    def select(self, sets: Iterable[str], labels_only: bool = False) -> list[Archive]:
        wanted = set(SETS) if "all" in sets else set(sets)
        unknown = wanted - set(SETS)
        if unknown:
            raise DataError(f"Unknown set(s): {', '.join(sorted(unknown))}.")
        return [
            a
            for a in self.archives
            if a.set_name in wanted and (a.content == "agb" or not labels_only)
        ]


def default_data_dir(root: Path | None = None) -> Path:
    return (root if root is not None else repo_root()) / "data" / "biomassters"


def load_data_config(root: Path | None = None) -> DataConfig:
    path = (root if root is not None else repo_root()) / "configs" / "data.yaml"
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"Configuration file not found: {path}") from exc
    if not isinstance(data, dict) or set(data) != {"zenodo_record", "archives"}:
        raise ConfigError(f"{path}: expected the keys 'zenodo_record' and 'archives'.")
    record = data["zenodo_record"]
    if record is not None and (isinstance(record, bool) or not isinstance(record, int)):
        raise ConfigError(f"{path}: zenodo_record must be an integer or null.")

    archives = []
    for name, entry in (data["archives"] or {}).items():
        if not isinstance(entry, dict) or set(entry) != {"set", "content", "sha256"}:
            raise ConfigError(f"{path}: archive '{name}' needs the keys set, content, sha256.")
        if not str(name).endswith(".tar.gz"):
            raise ConfigError(f"{path}: archive '{name}' must be a .tar.gz file.")
        if entry["set"] not in SETS or entry["content"] not in CONTENTS:
            raise ConfigError(f"{path}: archive '{name}' has an unknown set or content.")
        sha = entry["sha256"]
        if sha is not None and not (isinstance(sha, str) and _SHA256.fullmatch(sha)):
            raise ConfigError(f"{path}: archive '{name}' has an invalid sha256.")
        archives.append(Archive(str(name), entry["set"], entry["content"], sha))

    pairs = sorted((a.set_name, a.content) for a in archives)
    if pairs != sorted((s, c) for s in SETS for c in CONTENTS):
        raise ConfigError(f"{path}: every set needs exactly one s1 and one agb archive.")
    return DataConfig(record, tuple(archives))


def extracted_dir(archive: Archive, data_dir: Path) -> Path:
    return data_dir / archive.stem


def is_extracted(archive: Archive, data_dir: Path) -> bool:
    return (extracted_dir(archive, data_dir) / MARKER).is_file()


def downloaded_path(archive: Archive, data_dir: Path) -> Path:
    return data_dir / "archives" / archive.name


def sha256_of(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(
    archive: Archive,
    data_dir: Path,
    *,
    record: int | None = None,
    source: Path | None = None,
    keep_archive: bool = False,
    url_template: str = ZENODO_URL,
    log: Log = print,
) -> Path:
    """Make the extracted archive available in ``data_dir`` and return its folder."""
    target = extracted_dir(archive, data_dir)
    if is_extracted(archive, data_dir):
        log(f"{archive.name}: already extracted")
        return target

    if source is not None:
        path = source / archive.name
        if not path.is_file():
            raise DataError(f"{archive.name} not found in {source}.")
        remove_after = False
    else:
        path = downloaded_path(archive, data_dir)
        if not path.is_file():
            if record is None:
                raise DataError(
                    "The data archives are not published on Zenodo yet. "
                    "Use --source DIR with local copies of the archives."
                )
            download(url_template.format(record=record, name=archive.name), path, log)
        remove_after = not keep_archive

    log(f"{archive.name}: checking SHA-256")
    digest = sha256_of(path)
    if archive.sha256 is None:
        log(f"{archive.name}: no reference checksum available, SHA-256 is {digest}")
    elif digest != archive.sha256:
        if source is None:
            path.unlink()
        raise DataError(
            f"{archive.name}: SHA-256 mismatch (expected {archive.sha256}, got {digest}). "
            "The file is damaged or incomplete."
        )

    log(f"{archive.name}: extracting")
    extract(path, target)
    (target / MARKER).write_text(digest + "\n", encoding="utf-8")
    if remove_after:
        path.unlink()
    return target


def extract(path: Path, target: Path) -> None:
    """Extract a .tar.gz archive and reject members that would leave ``target``."""
    partial = target.with_name(target.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    try:
        with tarfile.open(path, "r:gz") as tar:
            tar.extractall(partial, filter="data")
    except (tarfile.TarError, OSError, EOFError) as exc:
        shutil.rmtree(partial, ignore_errors=True)
        raise DataError(f"Could not extract {path.name}: {exc}") from exc
    if target.exists():
        shutil.rmtree(target)
    partial.rename(target)
