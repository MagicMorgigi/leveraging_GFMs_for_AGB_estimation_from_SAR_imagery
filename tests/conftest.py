"""Shared fixtures: stand-ins for the AnySat code archive and weights."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest
import torch

from gfm_agb.data.archives import sha256_of
from gfm_agb.models import anysat

FAKE_HUBCONF = '''
import torch
from torch import nn

dependencies = ["torch"]


class _Attention(nn.Module):
    def __init__(self, flash_attn):
        super().__init__()
        self.flash_attn_func = "flash" if flash_attn else None


class _Inner(nn.Module):
    def __init__(self, flash_attn):
        super().__init__()
        self.layer = nn.Linear(2, 2)
        self.blocks = nn.ModuleList([_Attention(flash_attn), _Attention(flash_attn)])


class _AnySat(nn.Module):
    def __init__(self, flash_attn):
        super().__init__()
        self.flash_attn = flash_attn
        self.model = _Inner(flash_attn)


def anysat(pretrained=False, **kwargs):
    assert not pretrained
    return _AnySat(**kwargs)
'''


@pytest.fixture()
def anysat_remote(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """A code archive and a weights file in place of GitHub and Hugging Face."""
    remote = tmp_path / "remote"
    source = remote / "src" / f"AnySat-{anysat.ANYSAT_COMMIT}"
    source.mkdir(parents=True)
    (source / "hubconf.py").write_text(FAKE_HUBCONF, encoding="utf-8")
    archive = remote / "code.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(source / "hubconf.py", f"{source.name}/hubconf.py")
    weights = remote / "weights.pth"
    torch.manual_seed(0)
    state = {"layer.weight": torch.randn(2, 2), "layer.bias": torch.randn(2)}
    torch.save({"state_dict": state}, weights)
    monkeypatch.setattr(anysat, "ANYSAT_CODE_URL", archive.resolve().as_uri())
    monkeypatch.setattr(anysat, "ANYSAT_CODE_SHA256", anysat.tree_sha256(source))
    monkeypatch.setattr(anysat, "ANYSAT_WEIGHTS_URL", weights.resolve().as_uri())
    monkeypatch.setattr(anysat, "ANYSAT_WEIGHTS_SHA256", sha256_of(weights))
    return {"state": state}
