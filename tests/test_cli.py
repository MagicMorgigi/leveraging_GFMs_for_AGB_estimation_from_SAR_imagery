from __future__ import annotations

import hashlib
import io
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
import yaml

from gfm_agb import __version__
from gfm_agb.cli import main
from gfm_agb.config import repo_root
from gfm_agb.data.splits import tile_ids


def test_runs_list(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["runs", "list"]) == 0
    out = capsys.readouterr().out
    assert "18 runs" in out
    assert "unet_100_wloss1p5" in out
    assert "U-Net, Weighted Loss (Factor 1.5), 100%" in out
    assert out.isascii()


def test_runs_show(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["runs", "show", "mlp_1"]) == 0
    data = yaml.safe_load(capsys.readouterr().out)
    assert data["run_id"] == "mlp_1"
    assert data["label"] == "MLP, 1%"
    assert data["anysat"] == {"patch_size_m": 80, "mlp_hidden": 512}
    assert "unet" not in data and "loss" not in data


def test_runs_show_unknown(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["runs", "show", "nope"]) == 2
    assert "Unknown run" in capsys.readouterr().err


def test_runs_without_subcommand_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["runs"]) == 0
    assert "list" in capsys.readouterr().out


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_module_entry_point() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "gfm_agb", "runs", "list"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "18 runs" in result.stdout


def _write_tar(path: Path, members: list[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tar:
        for name in members:
            info = tarfile.TarInfo(name)
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _synthetic_train_1(source: Path) -> dict[str, str]:
    ids = tile_ids("train-1")
    return {
        "s1_train_1.tar.gz": _write_tar(source / "s1_train_1.tar.gz", [f"{i}_S1_10.tif" for i in ids]),
        "labels_train_1.tar.gz": _write_tar(source / "labels_train_1.tar.gz", [f"{i}_agbm.tif" for i in ids]),
    }


def test_data_fetch_and_verify(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # A copy of the repository configuration with the checksums of the synthetic archives.
    root = tmp_path / "repo"
    shutil.copytree(repo_root() / "configs", root / "configs")
    shutil.copytree(repo_root() / "data" / "splits", root / "data" / "splits")
    source = tmp_path / "source"
    checksums = _synthetic_train_1(source)
    config_path = root / "configs" / "data.yaml"
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    for name, sha in checksums.items():
        data["archives"][name]["sha256"] = sha
    config_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    monkeypatch.setenv("GFM_AGB_ROOT", str(root))
    data_dir = tmp_path / "data"

    code = main(["data", "fetch", "train-1", "--source", str(source), "--data-dir", str(data_dir)])
    out = capsys.readouterr().out
    assert code == 0
    assert "s1_train_1.tar.gz: ok (69 tiles)" in out
    assert "labels_train_1.tar.gz: ok (69 tiles)" in out

    assert main(["data", "list", "--data-dir", str(data_dir)]) == 0
    assert capsys.readouterr().out.count("extracted") == 2

    ids = tile_ids("train-1")
    (data_dir / "labels_train_1" / f"{ids[0]}_agbm.tif").unlink()
    assert main(["data", "verify", "--data-dir", str(data_dir)]) == 1
    assert f"missing: {ids[0]}" in capsys.readouterr().out


def test_data_fetch_detects_wrong_archive(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = tmp_path / "source"
    _synthetic_train_1(source)
    code = main(["data", "fetch", "train-1", "--source", str(source), "--data-dir", str(tmp_path / "data")])
    assert code == 2
    assert "SHA-256 mismatch" in capsys.readouterr().err


def test_data_verify_without_data(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["data", "verify", "--data-dir", str(tmp_path)]) == 0
    assert "No extracted archives" in capsys.readouterr().out
