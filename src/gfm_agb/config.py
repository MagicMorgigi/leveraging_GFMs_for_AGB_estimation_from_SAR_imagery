"""Loading and validation of the run configurations in ``configs/``.

A run file from ``configs/runs/`` is merged with ``configs/defaults.yaml``.
Unknown or missing keys and wrong types are errors.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from gfm_agb import constants

MODELS: tuple[str, ...] = ("unet", "lp", "mlp")
DATA_VOLUMES: tuple[int, ...] = (100, 10, 5, 1)  # percent of the training split
LOSS_VARIANTS: tuple[str, ...] = ("mse", "masked", "weighted")
_LOSS_VARIANT_KEYS: dict[str, frozenset[str]] = {
    "mse": frozenset(),
    "masked": frozenset({"threshold"}),
    "weighted": frozenset({"weight_range", "factor"}),
}


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class TrainingConfig:
    seed: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    num_epochs: int
    early_stopping_patience: int


@dataclass(frozen=True)
class UNetConfig:
    dropout: float


@dataclass(frozen=True)
class AnySatConfig:
    patch_size_m: int
    mlp_hidden: int


@dataclass(frozen=True)
class LossConfig:
    # AGB in t per 10 m x 10 m pixel. Both variants act on the training loss only.
    variant: str = "mse"
    threshold: float | None = None
    weight_range: tuple[float, float] | None = None  # bounds inclusive
    factor: float | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"variant": self.variant}
        if self.variant == "masked":
            data["threshold"] = self.threshold
        elif self.variant == "weighted":
            data["weight_range"] = list(self.weight_range or ())
            data["factor"] = self.factor
        return data


@dataclass(frozen=True)
class RunConfig:
    run_id: str
    label: str
    description: str
    model: str
    data_volume: int
    training: TrainingConfig
    unet: UNetConfig
    anysat: AnySatConfig
    loss: LossConfig

    @property
    def is_anysat(self) -> bool:
        return self.model in ("lp", "mlp")

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration without the sections that do not apply to the run."""
        t = self.training
        data: dict[str, Any] = {
            "run_id": self.run_id,
            "label": self.label,
            "description": self.description,
            "model": self.model,
            "data_volume": self.data_volume,
            "training": {
                "seed": t.seed,
                "batch_size": t.batch_size,
                "learning_rate": t.learning_rate,
                "weight_decay": t.weight_decay,
                "num_epochs": t.num_epochs,
                "early_stopping_patience": t.early_stopping_patience,
            },
        }
        if self.is_anysat:
            data["anysat"] = {
                "patch_size_m": self.anysat.patch_size_m,
                "mlp_hidden": self.anysat.mlp_hidden,
            }
        else:
            data["unet"] = {"dropout": self.unet.dropout}
        if self.loss.variant != "mse":
            data["loss"] = self.loss.to_dict()
        return data


_TOP_LEVEL: dict[str, str] = {
    "run_id": "str",
    "label": "str",
    "description": "str",
    "model": "str",
    "data_volume": "int",
}
_SECTIONS: dict[str, tuple[type, dict[str, str]]] = {
    "training": (
        TrainingConfig,
        {
            "seed": "int",
            "batch_size": "int",
            "learning_rate": "float",
            "weight_decay": "float",
            "num_epochs": "int",
            "early_stopping_patience": "int",
        },
    ),
    "unet": (UNetConfig, {"dropout": "float"}),
    "anysat": (AnySatConfig, {"patch_size_m": "int", "mlp_hidden": "int"}),
}


def repo_root() -> Path:
    """Return the repository root. ``GFM_AGB_ROOT`` takes precedence."""
    candidates: list[Path] = []
    env = os.environ.get("GFM_AGB_ROOT")
    if env:
        candidates.append(Path(env))
    # Works for a clone installed with "pip install -e ." (src layout).
    candidates.append(Path(__file__).resolve().parents[2])
    for candidate in candidates:
        if (candidate / "configs" / "runs").is_dir():
            return candidate
    raise ConfigError(
        "Could not find the 'configs/runs' directory. Install the package from a "
        "clone of the repository with 'pip install -e .' or set GFM_AGB_ROOT to "
        "the repository root."
    )


def configs_dir(root: Path | None = None) -> Path:
    return (root if root is not None else repo_root()) / "configs"


def list_run_ids(root: Path | None = None) -> list[str]:
    return [cfg.run_id for cfg in load_all_runs(root)]


def load_all_runs(root: Path | None = None) -> list[RunConfig]:
    """Load all run configurations, ordered by model, data volume and loss variant."""
    runs_dir = configs_dir(root) / "runs"
    configs = [load_run(path.stem, root) for path in runs_dir.glob("*.yaml")]
    return sorted(configs, key=_sort_key)


def load_run(run_id: str, root: Path | None = None) -> RunConfig:
    """Load, merge and validate the configuration of one run."""
    cdir = configs_dir(root)
    run_path = cdir / "runs" / f"{run_id}.yaml"
    if not run_path.is_file():
        raise ConfigError(f"Unknown run '{run_id}': {run_path} does not exist.")
    merged = _deep_merge(_read_yaml(cdir / "defaults.yaml"), _read_yaml(run_path))
    cfg = _build_run_config(merged, source=run_path)
    if cfg.run_id != run_id:
        raise ConfigError(
            f"{run_path}: run_id '{cfg.run_id}' does not match the file name '{run_id}'."
        )
    validate(cfg)
    return cfg


def validate(cfg: RunConfig) -> None:
    where = f"run '{cfg.run_id}'"
    if cfg.model not in MODELS:
        raise ConfigError(f"{where}: model must be one of {MODELS}, got '{cfg.model}'.")
    if cfg.data_volume not in DATA_VOLUMES:
        raise ConfigError(
            f"{where}: data_volume must be one of {DATA_VOLUMES}, got {cfg.data_volume}."
        )
    # Labels are printed by the CLI, and non-ASCII text breaks some Windows consoles.
    if not cfg.label or not cfg.label.isascii():
        raise ConfigError(f"{where}: label must be a non-empty ASCII string.")

    t = cfg.training
    for key in ("batch_size", "num_epochs", "early_stopping_patience"):
        if getattr(t, key) <= 0:
            raise ConfigError(f"{where}: training.{key} must be positive.")
    if t.learning_rate <= 0:
        raise ConfigError(f"{where}: training.learning_rate must be positive.")
    if t.weight_decay < 0:
        raise ConfigError(f"{where}: training.weight_decay must not be negative.")

    if not 0.0 <= cfg.unet.dropout < 1.0:
        raise ConfigError(f"{where}: unet.dropout must lie in [0, 1).")

    if cfg.is_anysat:
        a = cfg.anysat
        if (
            a.patch_size_m <= 0
            or a.patch_size_m % constants.PIXEL_SIZE_M != 0
            or constants.TILE_EXTENT_M % a.patch_size_m != 0
        ):
            raise ConfigError(
                f"{where}: anysat.patch_size_m must be a positive multiple of "
                f"{constants.PIXEL_SIZE_M} m that divides {constants.TILE_EXTENT_M} m, "
                f"got {a.patch_size_m}."
            )
        if a.mlp_hidden <= 0:
            raise ConfigError(f"{where}: anysat.mlp_hidden must be positive.")

    if cfg.loss.variant != "mse" and (cfg.model != "unet" or cfg.data_volume != 100):
        raise ConfigError(
            f"{where}: loss variants are only used for the U-Net with 100 % training data."
        )


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"Configuration file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML ({exc}).") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level.")
    return data


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _coerce(value: Any, type_name: str, where: str) -> Any:
    # bool is a subclass of int, so "true" must not pass as a number.
    if type_name == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where}: expected an integer, got {value!r}.")
        return value
    if type_name == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{where}: expected a number, got {value!r}.")
        return float(value)
    if type_name == "str":
        if not isinstance(value, str):
            raise ConfigError(f"{where}: expected a string, got {value!r}.")
        return value
    raise ConfigError(f"{where}: unsupported field type {type_name!r}.")


def _check_keys(
    values: Mapping[str, Any], expected: set[str] | frozenset[str], section: str, source: Path
) -> None:
    unknown = sorted(set(values) - set(expected))
    missing = sorted(set(expected) - set(values))
    if unknown:
        raise ConfigError(f"{source}: unknown key(s) in '{section}': {', '.join(unknown)}.")
    if missing:
        raise ConfigError(f"{source}: missing key(s) in '{section}': {', '.join(missing)}.")


def _build_section(
    cls: type, schema: dict[str, str], values: Any, section: str, source: Path
) -> Any:
    if not isinstance(values, Mapping):
        raise ConfigError(f"{source}: section '{section}' must be a mapping.")
    _check_keys(values, set(schema), section, source)
    kwargs = {
        name: _coerce(values[name], type_name, f"{source}: {section}.{name}")
        for name, type_name in schema.items()
    }
    return cls(**kwargs)


def _build_loss(values: Any, source: Path) -> LossConfig:
    if values is None:
        return LossConfig()
    if not isinstance(values, Mapping):
        raise ConfigError(f"{source}: section 'loss' must be a mapping.")
    variant = values.get("variant")
    if variant not in LOSS_VARIANTS:
        raise ConfigError(
            f"{source}: loss.variant must be one of {LOSS_VARIANTS}, got {variant!r}."
        )
    _check_keys(values, {"variant"} | _LOSS_VARIANT_KEYS[variant], "loss", source)
    if variant == "masked":
        threshold = _coerce(values["threshold"], "float", f"{source}: loss.threshold")
        if threshold <= 0:
            raise ConfigError(f"{source}: loss.threshold must be positive.")
        return LossConfig(variant=variant, threshold=threshold)
    if variant == "weighted":
        bounds = values["weight_range"]
        if not isinstance(bounds, list) or len(bounds) != 2:
            raise ConfigError(f"{source}: loss.weight_range must be a list [lower, upper].")
        lower = _coerce(bounds[0], "float", f"{source}: loss.weight_range[0]")
        upper = _coerce(bounds[1], "float", f"{source}: loss.weight_range[1]")
        if not 0 <= lower < upper:
            raise ConfigError(f"{source}: loss.weight_range needs 0 <= lower < upper.")
        factor = _coerce(values["factor"], "float", f"{source}: loss.factor")
        if factor <= 0:
            raise ConfigError(f"{source}: loss.factor must be positive.")
        return LossConfig(variant=variant, weight_range=(lower, upper), factor=factor)
    return LossConfig()


def _build_run_config(values: Mapping[str, Any], source: Path) -> RunConfig:
    required = set(_TOP_LEVEL) | set(_SECTIONS)
    unknown = sorted(set(values) - required - {"loss"})
    missing = sorted(required - set(values))
    if unknown:
        raise ConfigError(f"{source}: unknown top-level key(s): {', '.join(unknown)}.")
    if missing:
        raise ConfigError(f"{source}: missing top-level key(s): {', '.join(missing)}.")
    kwargs: dict[str, Any] = {
        key: _coerce(values[key], type_name, f"{source}: {key}")
        for key, type_name in _TOP_LEVEL.items()
    }
    for section, (cls, schema) in _SECTIONS.items():
        kwargs[section] = _build_section(cls, schema, values[section], section, source)
    kwargs["loss"] = _build_loss(values.get("loss"), source)
    return RunConfig(**kwargs)


def _sort_key(cfg: RunConfig) -> tuple[int, int, int, float, str]:
    def index(items: tuple, item: Any) -> int:
        return items.index(item) if item in items else len(items)

    return (
        index(MODELS, cfg.model),
        index(DATA_VOLUMES, cfg.data_volume),
        index(LOSS_VARIANTS, cfg.loss.variant),
        cfg.loss.factor or 0.0,
        cfg.run_id,
    )
