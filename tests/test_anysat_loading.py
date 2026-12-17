"""Download, checksum and loading of AnySat (with a stand-in for the real code and weights),
and the PyTorch replica of FlashAttention."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from gfm_agb.data import DataError
from gfm_agb.models import anysat


def no_log(message: str) -> None:
    pass


def test_fetch_code(tmp_path: Path, anysat_remote: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = anysat.fetch_code(tmp_path / "cache", no_log)
    assert (folder / "hubconf.py").is_file()
    assert not (tmp_path / "cache" / f"AnySat-{anysat.ANYSAT_COMMIT}.zip").exists()
    # A second call uses the extracted copy and does not download again.
    monkeypatch.setattr(anysat, "ANYSAT_CODE_URL", "file:///nonexistent.zip")
    assert anysat.fetch_code(tmp_path / "cache", no_log) == folder


def test_fetch_code_rejects_other_content(
    tmp_path: Path, anysat_remote: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(anysat, "ANYSAT_CODE_SHA256", "0" * 64)
    with pytest.raises(DataError, match="AnySat code: checksum mismatch"):
        anysat.fetch_code(tmp_path / "cache", no_log)
    assert not (tmp_path / "cache" / f"AnySat-{anysat.ANYSAT_COMMIT}").exists()


def test_fetch_weights_rejects_other_content(
    tmp_path: Path, anysat_remote: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(anysat, "ANYSAT_WEIGHTS_SHA256", "0" * 64)
    with pytest.raises(DataError, match="AnySat weights: checksum mismatch"):
        anysat.fetch_weights(tmp_path / "cache", no_log)
    assert not list((tmp_path / "cache").glob("*.pth"))


def fetch(cache_dir: Path) -> None:
    anysat.fetch_code(cache_dir, no_log)
    anysat.fetch_weights(cache_dir, no_log)


def test_load_encoder(tmp_path: Path, anysat_remote: dict) -> None:
    fetch(tmp_path / "cache")
    encoder = anysat.load_encoder(use_flash_attn=True, cache_dir=tmp_path / "cache")
    assert encoder.flash_attn is True
    assert [b.flash_attn_func for b in encoder.model.blocks] == ["flash", "flash"]
    assert not encoder.training
    assert not any(p.requires_grad for p in encoder.parameters())
    torch.testing.assert_close(encoder.model.layer.weight, anysat_remote["state"]["layer.weight"])


def test_load_encoder_without_flash_attn_uses_replica(tmp_path: Path, anysat_remote: dict) -> None:
    fetch(tmp_path / "cache")
    encoder = anysat.load_encoder(use_flash_attn=False, cache_dir=tmp_path / "cache")
    assert encoder.flash_attn is False
    assert all(b.flash_attn_func is anysat.flash_attn_replica for b in encoder.model.blocks)


def test_load_encoder_does_not_download(tmp_path: Path, anysat_remote: dict) -> None:
    with pytest.raises(DataError, match="gfm-agb models fetch"):
        anysat.load_encoder(use_flash_attn=True, cache_dir=tmp_path / "cache")
    assert not (tmp_path / "cache").exists()


def test_load_encoder_checks_the_weights(tmp_path: Path, anysat_remote: dict) -> None:
    fetch(tmp_path / "cache")
    anysat.weights_path(tmp_path / "cache").write_bytes(b"damaged")
    with pytest.raises(DataError, match="AnySat weights: checksum mismatch"):
        anysat.load_encoder(use_flash_attn=True, cache_dir=tmp_path / "cache")


def flash_attn_reference(q, k, v):
    """flash_attn_func as documented: inputs [batch, seqlen, heads, head_dim]."""
    scores = torch.einsum("bshd,bthd->bhst", q, k) / q.shape[-1] ** 0.5
    return torch.einsum("bhst,bthd->bshd", scores.softmax(-1), v)


def test_replica_computes_flash_attn_on_anysat_layout() -> None:
    torch.manual_seed(0)
    # [B, heads, tokens, head_dim] as AnySat passes them.
    q, k, v = (torch.randn(2, 12, 33, 64) for _ in range(3))
    replica = anysat.flash_attn_replica(q, k, v, causal=False)
    torch.testing.assert_close(replica, flash_attn_reference(q, k, v))
    standard = F.scaled_dot_product_attention(q, k, v)
    assert (replica - standard).abs().max() > 0.1
    with pytest.raises(ValueError):
        anysat.flash_attn_replica(q, k, v, causal=True)


def test_tree_checksum_depends_on_names_and_contents(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.py").write_text("1", encoding="utf-8")
    first = anysat.tree_sha256(tmp_path / "a")
    (tmp_path / "a" / "x.py").write_text("2", encoding="utf-8")
    second = anysat.tree_sha256(tmp_path / "a")
    (tmp_path / "a" / "x.py").rename(tmp_path / "a" / "y.py")
    third = anysat.tree_sha256(tmp_path / "a")
    assert len({first, second, third}) == 3
