"""AnySat encoder at a fixed version, and the encoder-head model (Sect. 3.3 of the thesis).

The AnySat code is taken from the GitHub archive of one commit and the
pretrained weights from one revision on Hugging Face. Both are downloaded by
``gfm-agb models fetch`` and checked against SHA-256 checksums. Loading the
encoder needs no network access.
"""

from __future__ import annotations

import hashlib
import shutil
import zipfile
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from gfm_agb import constants
from gfm_agb.config import repo_root
from gfm_agb.data import DataError
from gfm_agb.data.archives import sha256_of
from gfm_agb.data.download import Log, download

ANYSAT_COMMIT = "5f6f475e1a22ce5e3a56a5b18f4ed6d24eca2a4a"
ANYSAT_CODE_URL = f"https://github.com/gastruc/AnySat/archive/{ANYSAT_COMMIT}.zip"
# Over all files of the archive, see tree_sha256().
ANYSAT_CODE_SHA256 = "a91e1b0d88a9e69ca994a44c966a2e59574f60ea62781eeb4859ac808fc02794"
ANYSAT_WEIGHTS_REVISION = "f56149c4a4164ff6e33eb05bb173eb7e310c35fe"
ANYSAT_WEIGHTS_URL = (
    f"https://huggingface.co/g-astruc/AnySat/resolve/{ANYSAT_WEIGHTS_REVISION}/models/AnySat.pth"
)
ANYSAT_WEIGHTS_SHA256 = "ce1246527a28bade624048c448a1fa473ca85791b998f562ce2bcc3dcac93d4f"
_MARKER = ".checked"


def default_cache_dir(root: Path | None = None) -> Path:
    return (root if root is not None else repo_root()) / "data" / "anysat"


def tree_sha256(folder: Path) -> str:
    """Checksum over the relative paths and contents of all files in ``folder``."""
    digest = hashlib.sha256()
    files = sorted(
        (p for p in folder.rglob("*") if p.is_file() and p.name != _MARKER),
        key=lambda p: p.relative_to(folder).as_posix(),
    )
    for path in files:
        digest.update(path.relative_to(folder).as_posix().encode() + b"\0")
        digest.update(bytes.fromhex(sha256_of(path)))
    return digest.hexdigest()


def code_dir(cache_dir: Path) -> Path:
    return cache_dir / f"AnySat-{ANYSAT_COMMIT}"


def weights_path(cache_dir: Path) -> Path:
    return cache_dir / f"AnySat-{ANYSAT_WEIGHTS_REVISION[:7]}.pth"


def is_fetched(cache_dir: Path) -> bool:
    return (code_dir(cache_dir) / _MARKER).is_file() and weights_path(cache_dir).is_file()


def fetch_code(cache_dir: Path, log: Log = print) -> Path:
    """Return the folder with the AnySat code (containing ``hubconf.py``)."""
    target = code_dir(cache_dir)
    if (target / _MARKER).is_file():
        return target
    archive = cache_dir / f"AnySat-{ANYSAT_COMMIT}.zip"
    if not archive.is_file():
        download(ANYSAT_CODE_URL, archive, log)
    partial = cache_dir / f"{target.name}.partial"
    if partial.exists():
        shutil.rmtree(partial)
    with zipfile.ZipFile(archive) as zf:
        for member in zf.namelist():
            if member.startswith("/") or ".." in Path(member).parts:
                raise DataError(f"{archive.name}: unsafe member {member}")
        zf.extractall(partial)
    # GitHub archives contain one top-level folder.
    tops = [p for p in partial.iterdir()]
    if len(tops) != 1 or not tops[0].is_dir():
        raise DataError(f"{archive.name}: unexpected layout")
    digest = tree_sha256(tops[0])
    if digest != ANYSAT_CODE_SHA256:
        shutil.rmtree(partial)
        archive.unlink()
        raise DataError(
            f"AnySat code: checksum mismatch (expected {ANYSAT_CODE_SHA256}, got {digest})."
        )
    if target.exists():
        shutil.rmtree(target)
    tops[0].rename(target)
    shutil.rmtree(partial)
    archive.unlink()
    (target / _MARKER).write_text(digest + "\n", encoding="utf-8")
    return target


def fetch_weights(cache_dir: Path, log: Log = print) -> Path:
    """Return the path of the pretrained AnySat weights."""
    path = weights_path(cache_dir)
    if not path.is_file():
        download(ANYSAT_WEIGHTS_URL, path, log)
    return check_weights(path)


def check_weights(path: Path) -> Path:
    digest = sha256_of(path)
    if digest != ANYSAT_WEIGHTS_SHA256:
        path.unlink()
        raise DataError(
            f"AnySat weights: checksum mismatch (expected {ANYSAT_WEIGHTS_SHA256}, got {digest})."
        )
    return path


def flash_attn_replica(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = False
) -> torch.Tensor:
    """PyTorch version of ``flash_attn.flash_attn_func`` (non-causal, without dropout).

    Used when FlashAttention is not available. Like ``flash_attn_func``, it reads
    its inputs as [batch, seqlen, heads, head_dim], the layout in which AnySat
    calls it, so that the result matches the AnySat runs of the thesis, which all
    used FlashAttention.
    """
    if causal:
        raise ValueError("Only non-causal attention is supported.")
    return F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    ).transpose(1, 2)


def use_flash_attn_replica(encoder: nn.Module) -> int:
    """Let the attention modules of ``encoder`` use flash_attn_replica and return their number."""
    count = 0
    for module in encoder.modules():
        if hasattr(module, "flash_attn_func"):
            module.flash_attn_func = flash_attn_replica
            count += 1
    return count


def load_encoder(
    use_flash_attn: bool,
    device: torch.device | str = "cpu",
    cache_dir: Path | None = None,
) -> nn.Module:
    """Load the pretrained AnySat encoder and freeze it.

    FlashAttention needs fp16/bf16 inputs (AMP) and a supported GPU. Without
    it, the attention modules use flash_attn_replica, so both settings compute
    the same features up to rounding.
    """
    cache_dir = cache_dir if cache_dir is not None else default_cache_dir()
    if not is_fetched(cache_dir):
        raise DataError(
            f"AnySat code and weights not found in {cache_dir}. Download them with "
            "'gfm-agb models fetch --run RUN_ID' for an AnySat run, where internet "
            "access is available."
        )
    weights = check_weights(weights_path(cache_dir))
    encoder = torch.hub.load(
        str(code_dir(cache_dir)), "anysat", source="local", pretrained=False,
        flash_attn=use_flash_attn,
    )
    if not use_flash_attn and use_flash_attn_replica(encoder) == 0:
        raise RuntimeError("AnySat: no attention modules found for the FlashAttention replica.")
    state = torch.load(weights, map_location="cpu", weights_only=True)["state_dict"]
    encoder.model.load_state_dict(state)
    encoder.to(device).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    return encoder


class AnySatProbe(nn.Module):
    """Frozen AnySat encoder followed by a trainable head.

    Encoder input: ``s1`` [B, T=1, 3, H, W] and ``s1_dates`` [B, T=1] (day of
    year). Its dense output [B, H, W, 1536] is permuted to [B, 1536, H, W].
    """

    def __init__(self, encoder: nn.Module, head: nn.Module, patch_size_m: int):
        super().__init__()
        self.encoder = encoder
        self.head = head
        self.patch_size_m = patch_size_m

    def forward(self, sar: torch.Tensor) -> torch.Tensor:
        batch = sar.shape[0]
        data = {
            "s1": sar.unsqueeze(1),
            "s1_dates": torch.full(
                (batch, 1), constants.DAY_OF_YEAR, device=sar.device, dtype=torch.long
            ),
        }
        with torch.no_grad():
            features = self.encoder(
                data,
                patch_size=self.patch_size_m,
                output=constants.ANYSAT_OUTPUT_TYPE,
                output_modality=constants.ANYSAT_MODALITY,
            )
        return self.head(features.permute(0, 3, 1, 2).contiguous())
