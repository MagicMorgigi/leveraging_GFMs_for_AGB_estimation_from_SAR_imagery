from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from gfm_agb.config import (
    ConfigError,
    RunConfig,
    list_run_ids,
    load_all_runs,
    load_run,
    repo_root,
)

EXPECTED_LABELS = {
    "unet_100": "U-Net, Vanilla, 100%",
    "unet_100_mask400": "U-Net, Masking AGB targets > 400, 100%",
    "unet_100_wloss1p5": "U-Net, Weighted Loss (Factor 1.5), 100%",
    "unet_100_wloss5": "U-Net, Weighted Loss (Factor 5.0), 100%",
    "unet_100_wloss10": "U-Net, Weighted Loss (Factor 10.0), 100%",
    "unet_100_wloss100": "U-Net, Weighted Loss (Factor 100.0), 100%",
    "unet_100_wloss1000": "U-Net, Weighted Loss (Factor 1000.0), 100%",
    "unet_10": "U-Net, 10%",
    "unet_5": "U-Net, 5%",
    "unet_1": "U-Net, 1%",
    "lp_100": "LP, 100%",
    "lp_10": "LP, 10%",
    "lp_5": "LP, 5%",
    "lp_1": "LP, 1%",
    "mlp_100": "MLP, 100%",
    "mlp_10": "MLP, 10%",
    "mlp_5": "MLP, 5%",
    "mlp_1": "MLP, 1%",
}
CANONICAL_ORDER = list(EXPECTED_LABELS)

TABLE_4_2 = {100: (100, 10), 10: (200, 20), 5: (400, 40), 1: (2000, 200)}

WEIGHT_FACTORS = {
    "unet_100_wloss1p5": 1.5,
    "unet_100_wloss5": 5.0,
    "unet_100_wloss10": 10.0,
    "unet_100_wloss100": 100.0,
    "unet_100_wloss1000": 1000.0,
}


@pytest.fixture(scope="module")
def runs() -> dict[str, RunConfig]:
    return {cfg.run_id: cfg for cfg in load_all_runs()}


@pytest.fixture()
def tmp_root(tmp_path: Path) -> Path:
    shutil.copytree(repo_root() / "configs", tmp_path / "configs")
    return tmp_path


def _write_run(root: Path, run_id: str, data: dict) -> None:
    path = root / "configs" / "runs" / f"{run_id}.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def _base_run(run_id: str = "custom") -> dict:
    return {
        "run_id": run_id,
        "label": "Test",
        "description": "test run",
        "model": "unet",
        "data_volume": 100,
        "training": {"num_epochs": 100, "early_stopping_patience": 10},
    }


def test_all_18_runs_present(runs: dict[str, RunConfig]) -> None:
    assert set(runs) == set(EXPECTED_LABELS)


def test_canonical_order() -> None:
    assert list_run_ids() == CANONICAL_ORDER


def test_labels(runs: dict[str, RunConfig]) -> None:
    for run_id, cfg in runs.items():
        assert cfg.label == EXPECTED_LABELS[run_id]
        assert cfg.label.isascii()


@pytest.mark.parametrize("run_id", CANONICAL_ORDER)
def test_epochs_and_patience_follow_table_4_2(runs: dict[str, RunConfig], run_id: str) -> None:
    cfg = runs[run_id]
    assert (cfg.training.num_epochs, cfg.training.early_stopping_patience) == TABLE_4_2[cfg.data_volume]


def test_hyperparameters_follow_table_4_1(runs: dict[str, RunConfig]) -> None:
    for cfg in runs.values():
        t = cfg.training
        assert (t.batch_size, t.learning_rate, t.weight_decay) == (8, 1e-4, 0.05)
        assert t.seed == 42


def test_model_specific_settings(runs: dict[str, RunConfig]) -> None:
    for cfg in runs.values():
        if cfg.is_anysat:
            assert (cfg.anysat.patch_size_m, cfg.anysat.mlp_hidden) == (80, 512)
        else:
            assert cfg.unet.dropout == 0.5


def test_model_and_volume_from_run_id(runs: dict[str, RunConfig]) -> None:
    for run_id, cfg in runs.items():
        model, volume = run_id.split("_")[:2]
        assert cfg.model == model
        assert cfg.data_volume == int(volume)


def test_loss_variants(runs: dict[str, RunConfig]) -> None:
    for run_id, cfg in runs.items():
        if run_id in WEIGHT_FACTORS:
            assert cfg.loss.variant == "weighted"
            assert cfg.loss.factor == WEIGHT_FACTORS[run_id]
            assert cfg.loss.weight_range == (5.0, 300.0)
        elif run_id == "unet_100_mask400":
            assert cfg.loss.variant == "masked"
            assert cfg.loss.threshold == 400.0
        else:
            assert cfg.loss.variant == "mse"


def test_to_dict_contains_only_relevant_sections(runs: dict[str, RunConfig]) -> None:
    lp = runs["lp_10"].to_dict()
    assert "anysat" in lp and "unet" not in lp and "loss" not in lp
    unet = runs["unet_100_wloss5"].to_dict()
    assert "unet" in unet and "anysat" not in unet
    assert unet["loss"] == {"variant": "weighted", "weight_range": [5.0, 300.0], "factor": 5.0}


def test_unknown_run(tmp_root: Path) -> None:
    with pytest.raises(ConfigError, match="Unknown run"):
        load_run("does_not_exist", tmp_root)


def test_valid_custom_run(tmp_root: Path) -> None:
    _write_run(tmp_root, "custom", _base_run())
    cfg = load_run("custom", tmp_root)
    assert cfg.training.batch_size == 8  # taken from defaults.yaml
    assert cfg.loss.variant == "mse"


def test_run_id_must_match_file_name(tmp_root: Path) -> None:
    _write_run(tmp_root, "custom", _base_run(run_id="other"))
    with pytest.raises(ConfigError, match="does not match"):
        load_run("custom", tmp_root)


@pytest.mark.parametrize("section", ["training", "unet", "anysat"])
def test_unknown_key_rejected(tmp_root: Path, section: str) -> None:
    data = _base_run()
    data.setdefault(section, {})["typo_key"] = 1
    _write_run(tmp_root, "custom", data)
    with pytest.raises(ConfigError, match="unknown key"):
        load_run("custom", tmp_root)


def test_unknown_top_level_key_rejected(tmp_root: Path) -> None:
    data = _base_run()
    data["precision"] = {"use_amp_train": True}
    _write_run(tmp_root, "custom", data)
    with pytest.raises(ConfigError, match="unknown top-level key"):
        load_run("custom", tmp_root)


def test_wrong_type_rejected(tmp_root: Path) -> None:
    data = _base_run()
    data["training"]["num_epochs"] = "100"
    _write_run(tmp_root, "custom", data)
    with pytest.raises(ConfigError, match="expected an integer"):
        load_run("custom", tmp_root)


def test_label_must_be_ascii(tmp_root: Path) -> None:
    data = _base_run()
    data["label"] = "U-Net " + chr(0x2013) + " 100 %"
    _write_run(tmp_root, "custom", data)
    with pytest.raises(ConfigError, match="ASCII"):
        load_run("custom", tmp_root)


def test_loss_variant_only_for_unet_100(tmp_root: Path) -> None:
    data = _base_run()
    data["model"] = "lp"
    data["loss"] = {"variant": "masked", "threshold": 400}
    _write_run(tmp_root, "custom", data)
    with pytest.raises(ConfigError, match="loss variants"):
        load_run("custom", tmp_root)


def test_loss_variant_needs_its_parameters(tmp_root: Path) -> None:
    data = _base_run()
    data["loss"] = {"variant": "weighted", "factor": 5.0}
    _write_run(tmp_root, "custom", data)
    with pytest.raises(ConfigError, match="missing key"):
        load_run("custom", tmp_root)


def test_loss_variant_rejects_foreign_parameters(tmp_root: Path) -> None:
    data = _base_run()
    data["loss"] = {"variant": "masked", "threshold": 400, "factor": 5.0}
    _write_run(tmp_root, "custom", data)
    with pytest.raises(ConfigError, match="unknown key"):
        load_run("custom", tmp_root)


def test_invalid_patch_size(tmp_root: Path) -> None:
    data = _base_run()
    data["model"] = "mlp"
    data["anysat"] = {"patch_size_m": 30}  # multiple of 10, but does not divide 2560 m
    _write_run(tmp_root, "custom", data)
    with pytest.raises(ConfigError, match="patch_size_m"):
        load_run("custom", tmp_root)


def test_repo_root_from_environment(tmp_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GFM_AGB_ROOT", str(tmp_root))
    assert repo_root() == tmp_root
