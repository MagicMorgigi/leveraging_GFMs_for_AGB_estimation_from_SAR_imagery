"""Published checkpoints of the 18 runs (``<run_id>.pt``): configuration and download.

Each file is the unchanged ``best_model.pt`` of the run. Record number and
SHA-256 checksums are in ``configs/models.yaml``.
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import yaml

from gfm_agb.config import ConfigError, list_run_ids, repo_root
from gfm_agb.data import DataError
from gfm_agb.data.archives import ZENODO_URL, sha256_of
from gfm_agb.data.download import Log, download

_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class ModelsConfig:
    zenodo_record: int | None
    sha256: dict[str, str | None]


def default_checkpoint_dir(root: Path | None = None) -> Path:
    return (root if root is not None else repo_root()) / "data" / "checkpoints"


def checkpoint_path(run_id: str, checkpoint_dir: Path) -> Path:
    return checkpoint_dir / f"{run_id}.pt"


def load_models_config(root: Path | None = None) -> ModelsConfig:
    root = root if root is not None else repo_root()
    path = root / "configs" / "models.yaml"
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"Configuration file not found: {path}") from exc
    if not isinstance(data, dict) or set(data) != {"zenodo_record", "sha256"}:
        raise ConfigError(f"{path}: expected the keys 'zenodo_record' and 'sha256'.")
    record = data["zenodo_record"]
    if record is not None and (isinstance(record, bool) or not isinstance(record, int)):
        raise ConfigError(f"{path}: zenodo_record must be an integer or null.")
    sums = data["sha256"] or {}
    if set(sums) != set(list_run_ids(root)):
        raise ConfigError(f"{path}: 'sha256' needs exactly one entry per run.")
    for run_id, sha in sums.items():
        if sha is not None and not (isinstance(sha, str) and _SHA256.fullmatch(sha)):
            raise ConfigError(f"{path}: invalid sha256 for '{run_id}'.")
    return ModelsConfig(record, dict(sums))


def _matches(path: Path, expected: str | None) -> tuple[bool, str]:
    digest = sha256_of(path)
    return expected is None or digest == expected, digest


def fetch_checkpoint(
    run_id: str,
    checkpoint_dir: Path,
    config: ModelsConfig,
    *,
    source: Path | None = None,
    url_template: str = ZENODO_URL,
    log: Log = print,
) -> Path:
    """Make ``<run_id>.pt`` available in ``checkpoint_dir`` and return its path."""
    target = checkpoint_path(run_id, checkpoint_dir)
    expected = config.sha256[run_id]
    if target.is_file():
        ok, _ = _matches(target, expected)
        if ok:
            log(f"{target.name}: already present")
            return target
        log(f"{target.name}: present but damaged, fetching it again")
        target.unlink()

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if source is not None:
        origin = source / target.name
        if not origin.is_file():
            raise DataError(f"{target.name} not found in {source}.")
        log(f"{target.name}: copying from {source}")
        partial = target.with_name(target.name + ".copy")
        shutil.copyfile(origin, partial)
        partial.replace(target)
    elif config.zenodo_record is None:
        raise DataError(
            "The checkpoints are not published on Zenodo yet. "
            "Use --source DIR with local copies named <run_id>.pt."
        )
    else:
        download(url_template.format(record=config.zenodo_record, name=target.name), target, log)

    ok, digest = _matches(target, expected)
    if expected is None:
        log(f"{target.name}: no reference checksum available, SHA-256 is {digest}")
    elif not ok:
        target.unlink()
        raise DataError(
            f"{target.name}: SHA-256 mismatch (expected {expected}, got {digest}). "
            "The file is damaged or incomplete."
        )
    return target
