"""Build the model of a run configuration."""

from __future__ import annotations

from torch import nn

from gfm_agb import constants
from gfm_agb.config import RunConfig
from gfm_agb.models.anysat import AnySatProbe
from gfm_agb.models.heads import LinearProbeHead, MLPHead
from gfm_agb.models.unet import UNet


def _head(cfg: RunConfig) -> nn.Module:
    if cfg.model == "lp":
        return LinearProbeHead(constants.ANYSAT_FEATURE_DIM)
    return MLPHead(constants.ANYSAT_FEATURE_DIM, cfg.anysat.mlp_hidden)


def build_model(cfg: RunConfig, encoder: nn.Module | None = None) -> nn.Module:
    """U-Net, or AnySat encoder with LP or MLP head (``encoder`` from ``load_encoder``)."""
    if cfg.model == "unet":
        return UNet(constants.IN_CHANNELS, 1, dropout=cfg.unet.dropout)
    if encoder is None:
        raise ValueError(f"run '{cfg.run_id}' needs the AnySat encoder.")
    return AnySatProbe(encoder, _head(cfg), cfg.anysat.patch_size_m)


def build_trainable_module(cfg: RunConfig) -> nn.Module:
    """The trained part alone: the U-Net, or the head of an AnySat run."""
    if cfg.model == "unet":
        return UNet(constants.IN_CHANNELS, 1, dropout=cfg.unet.dropout)
    return _head(cfg)


def trainable_parameter_count(cfg: RunConfig) -> int:
    return sum(p.numel() for p in build_trainable_module(cfg).parameters())


def trainable_module(model: nn.Module) -> nn.Module:
    """The part that is trained and stored in the checkpoints."""
    return model.head if isinstance(model, AnySatProbe) else model


def set_mode(model: nn.Module, training: bool) -> None:
    """Switch only the trainable part. The AnySat encoder stays in eval mode."""
    trainable_module(model).train(training)
