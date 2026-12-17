from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import pytest
import yaml

from gfm_agb.cli import main
from gfm_agb.config import ConfigError, list_run_ids, repo_root
from gfm_agb.data import DataError
from gfm_agb.models import anysat, checkpoints
from gfm_agb.models.checkpoints import (
    ModelsConfig,
    checkpoint_path,
    fetch_checkpoint,
    load_models_config,
)


def no_log(message: str) -> None:
    pass


def config(**sha256: str | None) -> ModelsConfig:
    sums = {run_id: None for run_id in list_run_ids()}
    sums.update(sha256)
    return ModelsConfig(None, sums)


def write_checkpoint(folder: Path, run_id: str, content: bytes = b"weights") -> str:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{run_id}.pt").write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def test_models_config_lists_every_run() -> None:
    cfg = load_models_config()
    assert set(cfg.sha256) == set(list_run_ids())
    assert all(sha is not None for sha in cfg.sha256.values())
    assert cfg.zenodo_record == 25017342


def test_models_config_rejects_missing_run(tmp_path: Path) -> None:
    shutil.copytree(repo_root() / "configs", tmp_path / "configs")
    path = tmp_path / "configs" / "models.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    del data["sha256"]["lp_1"]
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ConfigError, match="one entry per run"):
        load_models_config(tmp_path)


def test_fetch_from_source(tmp_path: Path) -> None:
    sha = write_checkpoint(tmp_path / "source", "unet_1")
    target = fetch_checkpoint("unet_1", tmp_path / "ckpt", config(unet_1=sha),
                              source=tmp_path / "source", log=no_log)
    assert target == checkpoint_path("unet_1", tmp_path / "ckpt")
    assert target.read_bytes() == b"weights"
    assert (tmp_path / "source" / "unet_1.pt").is_file()


def test_fetch_without_reference_checksum_reports_it(tmp_path: Path) -> None:
    sha = write_checkpoint(tmp_path / "source", "lp_1")
    messages: list[str] = []
    fetch_checkpoint("lp_1", tmp_path / "ckpt", config(), source=tmp_path / "source",
                     log=messages.append)
    assert messages[-1] == f"lp_1.pt: no reference checksum available, SHA-256 is {sha}"


def test_checksum_mismatch(tmp_path: Path) -> None:
    write_checkpoint(tmp_path / "source", "unet_1")
    with pytest.raises(DataError, match="SHA-256 mismatch"):
        fetch_checkpoint("unet_1", tmp_path / "ckpt", config(unet_1="0" * 64),
                         source=tmp_path / "source", log=no_log)
    assert not checkpoint_path("unet_1", tmp_path / "ckpt").exists()


def test_present_checkpoint_is_kept_or_replaced(tmp_path: Path) -> None:
    sha = write_checkpoint(tmp_path / "source", "unet_1")
    messages: list[str] = []
    fetch_checkpoint("unet_1", tmp_path / "ckpt", config(unet_1=sha),
                     source=tmp_path / "source", log=no_log)
    fetch_checkpoint("unet_1", tmp_path / "ckpt", config(unet_1=sha),
                     source=tmp_path / "missing", log=messages.append)
    assert messages == ["unet_1.pt: already present"]
    checkpoint_path("unet_1", tmp_path / "ckpt").write_bytes(b"damaged")
    fetch_checkpoint("unet_1", tmp_path / "ckpt", config(unet_1=sha),
                     source=tmp_path / "source", log=messages.append)
    assert messages[1] == "unet_1.pt: present but damaged, fetching it again"
    assert checkpoint_path("unet_1", tmp_path / "ckpt").read_bytes() == b"weights"


def test_not_on_zenodo_yet(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="not published on Zenodo yet"):
        fetch_checkpoint("unet_1", tmp_path, config(), log=no_log)


def test_zenodo_address(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    requested: list[str] = []

    def fake_download(url: str, path: Path, log) -> None:
        requested.append(url)
        raise DataError("stop")

    monkeypatch.setattr("gfm_agb.models.checkpoints.download", fake_download)
    cfg = ModelsConfig(12345, config().sha256)
    with pytest.raises(DataError, match="stop"):
        fetch_checkpoint("mlp_5", tmp_path, cfg, log=no_log)
    assert requested == ["https://zenodo.org/api/records/12345/files/mlp_5.pt/content"]


@pytest.fixture()
def without_checksums(monkeypatch: pytest.MonkeyPatch) -> None:
    """The CLI tests use stand-in files, which cannot match the real checksums."""
    monkeypatch.setattr(checkpoints, "load_models_config", lambda root=None: config())


def test_cli_models_fetch_unet(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                               monkeypatch: pytest.MonkeyPatch, without_checksums: None) -> None:
    monkeypatch.setattr(anysat, "default_cache_dir", lambda root=None: tmp_path / "anysat")
    write_checkpoint(tmp_path / "source", "unet_1")
    write_checkpoint(tmp_path / "source", "unet_5")
    code = main(["models", "fetch", "--run", "unet_1", "unet_5", "--source",
                 str(tmp_path / "source"), "--checkpoint-dir", str(tmp_path / "ckpt")])
    assert code == 0
    assert sorted(p.name for p in (tmp_path / "ckpt").iterdir()) == ["unet_1.pt", "unet_5.pt"]
    assert not (tmp_path / "anysat").exists()
    assert "AnySat" not in capsys.readouterr().out


def test_cli_models_fetch_anysat_run_includes_anysat(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
    anysat_remote: dict, without_checksums: None,
) -> None:
    monkeypatch.setattr(anysat, "default_cache_dir", lambda root=None: tmp_path / "anysat")
    write_checkpoint(tmp_path / "source", "mlp_1")
    code = main(["models", "fetch", "--run", "mlp_1", "--source", str(tmp_path / "source"),
                 "--checkpoint-dir", str(tmp_path / "ckpt")])
    assert code == 0
    assert anysat.is_fetched(tmp_path / "anysat")
    assert "AnySat code and weights in" in capsys.readouterr().out


def test_cli_models_fetch_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["models", "fetch", "--run", "nope", "--source", str(tmp_path)]) == 2
    assert main(["models", "fetch", "--run", "unet_1", "--source", str(tmp_path),
                 "--checkpoint-dir", str(tmp_path / "ckpt")]) == 2
    assert "unet_1.pt not found" in capsys.readouterr().err
    write_checkpoint(tmp_path / "source", "unet_1")
    assert main(["models", "fetch", "--run", "unet_1", "--source", str(tmp_path / "source"),
                 "--checkpoint-dir", str(tmp_path / "ckpt")]) == 2
    assert "SHA-256 mismatch" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["models", "fetch"])
