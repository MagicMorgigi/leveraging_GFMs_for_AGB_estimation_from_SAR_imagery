from __future__ import annotations

import pytest
import torch
from torch import nn

from gfm_agb.config import load_run
from gfm_agb.models.anysat import AnySatProbe
from gfm_agb.models.factory import build_model, set_mode, trainable_module
from gfm_agb.models.heads import LinearProbeHead, MLPHead
from gfm_agb.models.unet import UNet


def n_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


# Tab. 4.12 of the thesis
def test_parameter_counts() -> None:
    assert n_params(UNet(3, 1, dropout=0.5)) == 31_037_633
    assert n_params(LinearProbeHead(1536)) == 1_537
    assert n_params(MLPHead(1536, 512)) == 787_969


def test_unet_output_is_non_negative() -> None:
    torch.manual_seed(0)
    model = UNet().eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 1, 64, 64)
    assert out.min() >= 0


def test_state_dict_names_match_the_original_checkpoints() -> None:
    assert set(LinearProbeHead(1536).state_dict()) == {"proj.weight", "proj.bias"}
    assert set(MLPHead(1536, 512).state_dict()) == {
        "net.0.weight",
        "net.1.weight",
        "net.1.bias",
        "net.1.running_mean",
        "net.1.running_var",
        "net.1.num_batches_tracked",
        "net.3.weight",
        "net.3.bias",
    }
    keys = UNet().state_dict()
    for name in ("down1.conv.0.weight", "bottleneck.conv.4.running_var", "upconv4.weight", "outc.0.bias"):
        assert name in keys


class FakeEncoder(nn.Module):
    """Records the call and returns dense features [B, H, W, 1536]."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[dict, dict]] = []

    def forward(self, data: dict, **kwargs) -> torch.Tensor:
        self.calls.append((data, kwargs))
        batch, _, _, height, width = data["s1"].shape
        return torch.ones(batch, height, width, 1536)


def test_anysat_probe_passes_the_expected_inputs() -> None:
    encoder = FakeEncoder()
    probe = AnySatProbe(encoder, LinearProbeHead(1536), patch_size_m=80)
    out = probe(torch.zeros(2, 3, 32, 32))
    assert out.shape == (2, 1, 32, 32)
    data, kwargs = encoder.calls[0]
    assert data["s1"].shape == (2, 1, 3, 32, 32)
    assert data["s1_dates"].tolist() == [[196], [196]]
    assert data["s1_dates"].dtype == torch.long
    assert kwargs == {"patch_size": 80, "output": "dense", "output_modality": "s1"}


def test_build_model_from_run_configuration() -> None:
    assert isinstance(build_model(load_run("unet_100")), UNet)
    model = build_model(load_run("mlp_1"), encoder=FakeEncoder())
    assert isinstance(model.head, MLPHead) and model.patch_size_m == 80
    assert trainable_module(model) is model.head
    with pytest.raises(ValueError, match="needs the AnySat encoder"):
        build_model(load_run("lp_100"))


def test_set_mode_keeps_the_encoder_in_eval_mode() -> None:
    encoder = FakeEncoder().eval()
    model = build_model(load_run("lp_10"), encoder=encoder)
    set_mode(model, True)
    assert model.head.training and not encoder.training
