"""Check that an archive contains exactly the tiles of its split list."""

from __future__ import annotations

import tarfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Iterable

from gfm_agb import constants
from gfm_agb.data.archives import MARKER, Archive, extracted_dir
from gfm_agb.data.splits import tile_ids

SUFFIXES: dict[str, str] = {"s1": constants.SAR_FILE_SUFFIX, "agb": constants.LABEL_FILE_SUFFIX}


@dataclass
class ContentReport:
    name: str
    expected: int
    found: int
    missing: list[str] = field(default_factory=list)
    unexpected: list[str] = field(default_factory=list)
    duplicates: list[str] = field(default_factory=list)
    other_files: list[str] = field(default_factory=list)
    top_level: list[str] = field(default_factory=list)  # folder names at the top of the archive

    @property
    def ok(self) -> bool:
        return not (self.missing or self.unexpected or self.duplicates)


def compare(name: str, file_names: Iterable[str], content: str, expected_ids: Iterable[str]) -> ContentReport:
    """Compare relative file paths (POSIX style) with the expected tile IDs."""
    suffix = SUFFIXES[content]
    counts: Counter[str] = Counter()
    other: list[str] = []
    top: set[str] = set()
    for file_name in file_names:
        parts = PurePosixPath(file_name).parts
        if len(parts) > 1:
            top.add(parts[0])
        if parts[-1].endswith(suffix):
            counts[parts[-1][: -len(suffix)]] += 1
        else:
            other.append(file_name)
    expected = set(expected_ids)
    return ContentReport(
        name=name,
        expected=len(expected),
        found=len(counts),
        missing=sorted(expected - set(counts)),
        unexpected=sorted(set(counts) - expected),
        duplicates=sorted(i for i, n in counts.items() if n > 1),
        other_files=sorted(other),
        top_level=sorted(top),
    )


def check_directory(archive: Archive, data_dir: Path, root: Path | None = None) -> ContentReport:
    folder = extracted_dir(archive, data_dir)
    names = [
        p.relative_to(folder).as_posix()
        for p in folder.rglob("*")
        if p.is_file() and p.name != MARKER
    ]
    return compare(archive.name, names, archive.content, tile_ids(archive.set_name, root))


def check_tar(path: Path, set_name: str, content: str, root: Path | None = None) -> ContentReport:
    """Same check on an archive file, without extracting it."""
    with tarfile.open(path, "r|gz") as tar:
        names = [m.name for m in tar if m.isfile()]
    return compare(path.name, names, content, tile_ids(set_name, root))


def describe(report: ContentReport, limit: int = 5) -> list[str]:
    """Readable lines for a report, with long ID lists shortened."""

    def ids(values: list[str]) -> str:
        shown = ", ".join(values[:limit])
        return shown + (f", ... ({len(values)} in total)" if len(values) > limit else "")

    if report.ok:
        lines = [f"{report.name}: ok ({report.found} tiles)"]
    else:
        lines = [f"{report.name}: {report.found} tiles found, {report.expected} expected"]
        if report.missing:
            lines.append(f"  missing: {ids(report.missing)}")
        if report.unexpected:
            lines.append(f"  not in the split list: {ids(report.unexpected)}")
        if report.duplicates:
            lines.append(f"  more than one file: {ids(report.duplicates)}")
    if report.other_files:
        lines.append(f"  other files: {ids(report.other_files)}")
    return lines
