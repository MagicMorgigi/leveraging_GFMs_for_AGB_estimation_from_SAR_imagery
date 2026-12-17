"""Checks before evaluation and training: CUDA GPU for AMP, FlashAttention for AnySat."""

from __future__ import annotations

import importlib.metadata
import platform
from dataclasses import dataclass

import torch

from gfm_agb.models.anysat import flash_attn_replica

# Environment of the final runs of the thesis.
REFERENCE = {
    "python": "3.13",
    "torch": "2.11.0+cu128",
    "cuda": "12.8",
    "flash-attn": "2.8.3",
    "gpu": "NVIDIA A100-SXM4-40GB",
}

GPU = "CUDA GPU (AMP)"
FLASH_ATTN = "FlashAttention"

# [B, heads, tokens, head_dim], the layout in which AnySat calls flash_attn_func.
PROBE_SHAPE = (2, 12, 64, 64)
# Two fp16 implementations of the same attention are compared. A wrong computation differs by O(1).
PROBE_TOLERANCE = 1e-2

GPU_HINT = "Evaluation and training need an NVIDIA GPU with CUDA."
FLASH_ATTN_HINT = (
    "FlashAttention 2 needs an NVIDIA GPU of the Ampere generation or newer and a "
    "flash-attn build that matches the installed torch and CUDA versions. The thesis "
    "used torch 2.11.0+cu128 with "
    "flash_attn-2.8.3+cu12torch2.11cxx11abiTRUE-cp313-cp313-linux_x86_64.whl "
    "(community build, github.com/lesj0610/flash-attention, release v2.8.3-cu12-torch2.11), "
    "which is also in the Zenodo record https://doi.org/10.5281/zenodo.25017342 "
    "(README.md shows the install command)."
)
FALLBACK_HINT = (
    "Rerun with --allow-fallback to continue anyway. Results may then differ slightly "
    "from the thesis."
)


class EnvironmentCheckError(RuntimeError):
    def __init__(self, problems: dict[str, str], hints: list[str]):
        self.problems = problems
        self.hints = hints
        lines = [f"{name}: {problem}" for name, problem in problems.items()]
        super().__init__("\n".join([*lines, *hints]))


@dataclass(frozen=True)
class Environment:
    python: str
    torch: str
    cuda: str | None
    flash_attn: str | None
    gpu: str | None

    def as_dict(self) -> dict[str, str | None]:
        return {
            "python": self.python,
            "torch": self.torch,
            "cuda": self.cuda,
            "flash-attn": self.flash_attn,
            "gpu": self.gpu,
        }


@dataclass(frozen=True)
class RunSetup:
    """How a run is executed on this machine."""

    device: str
    use_amp: bool
    use_flash_attn: bool
    fallbacks: tuple[str, ...] = ()


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def current_environment() -> Environment:
    has_gpu = torch.cuda.is_available()
    return Environment(
        python=platform.python_version(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        flash_attn=_package_version("flash_attn"),
        gpu=torch.cuda.get_device_name(0) if has_gpu else None,
    )


def differs_from_reference(key: str, value: str | None) -> bool:
    expected = REFERENCE[key]
    if value is None:
        return True
    if key == "python":
        return value != expected and not value.startswith(expected + ".")
    if key == "flash-attn":
        # Builds carry a local version label, e.g. 2.8.3+cu12torch2.11...
        return value.split("+")[0] != expected
    return value != expected


def _first_line(exc: BaseException) -> str:
    text = str(exc).strip().splitlines()
    return f"{type(exc).__name__}: {text[0]}" if text else type(exc).__name__


def compare_with_replica(flash_fn, device: torch.device | str) -> str | None:
    """Run ``flash_fn`` once, compare it with flash_attn_replica and return a problem or None."""
    device = torch.device(device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    generator = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(PROBE_SHAPE, generator=generator).to(device, dtype) for _ in range(3))
    try:
        with torch.no_grad():
            out = flash_fn(q, k, v, causal=False)
            ref = flash_attn_replica(q, k, v)
        if device.type == "cuda":
            torch.cuda.synchronize()
    except Exception as exc:
        return f"flash-attn fails on this machine ({_first_line(exc)})"
    diff = (out.float() - ref.float()).abs().max().item()
    if not diff <= PROBE_TOLERANCE:
        return f"flash-attn gives wrong results (max. difference {diff:.2e} to the reference)"
    return None


def flash_attn_problem() -> str | None:
    """Return why FlashAttention cannot be used here, or None if a test call works."""
    if not torch.cuda.is_available():
        return "no CUDA GPU"
    try:
        from flash_attn import flash_attn_func
    except Exception as exc:
        return f"flash-attn cannot be imported ({_first_line(exc)})"
    return compare_with_replica(flash_attn_func, "cuda")


def check(anysat: bool) -> dict[str, str | None]:
    """Problems per requirement (None = fulfilled). AnySat runs also need FlashAttention."""
    problems: dict[str, str | None] = {
        GPU: None if torch.cuda.is_available() else "no CUDA GPU found"
    }
    if anysat:
        problems[FLASH_ATTN] = flash_attn_problem()
    return problems


def run_setup(problems: dict[str, str | None], allow_fallback: bool) -> RunSetup:
    """Decide device, AMP and FlashAttention. Without ``allow_fallback``, fail on any problem."""
    failed = {name: problem for name, problem in problems.items() if problem is not None}
    if failed and not allow_fallback:
        hints = [GPU_HINT] if GPU in failed else []
        if FLASH_ATTN in failed:
            hints.append(FLASH_ATTN_HINT)
        hints.append(FALLBACK_HINT)
        raise EnvironmentCheckError(failed, hints)
    has_gpu = GPU not in failed
    fallbacks = []
    if not has_gpu:
        fallbacks.append("no CUDA GPU: fp32 on the CPU instead of fp16 (AMP) on a GPU")
    if FLASH_ATTN in failed:
        fallbacks.append("FlashAttention not usable: PyTorch replica of its computation")
    return RunSetup(
        device="cuda" if has_gpu else "cpu",
        use_amp=has_gpu,
        use_flash_attn=FLASH_ATTN in problems and FLASH_ATTN not in failed,
        fallbacks=tuple(fallbacks),
    )
