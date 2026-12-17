from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from gfm_agb import env_check
from gfm_agb.cli import main
from gfm_agb.models.anysat import flash_attn_replica

REFERENCE_ENV = env_check.Environment(
    python="3.13.15",
    torch="2.11.0+cu128",
    cuda="12.8",
    flash_attn="2.8.3",
    gpu="NVIDIA A100-SXM4-40GB",
)


def test_reference_comparison() -> None:
    values = REFERENCE_ENV.as_dict()
    assert not any(env_check.differs_from_reference(k, v) for k, v in values.items())
    assert not env_check.differs_from_reference("flash-attn", "2.8.3+cu12torch2.11cxx11abitrue")
    assert env_check.differs_from_reference("python", "3.12.9")
    assert env_check.differs_from_reference("python", "3.130")
    assert env_check.differs_from_reference("torch", "2.11.0+cu130")
    assert env_check.differs_from_reference("gpu", "NVIDIA L4")
    assert env_check.differs_from_reference("flash-attn", None)


def test_probe_accepts_a_correct_and_rejects_a_wrong_flash_attn() -> None:
    assert env_check.compare_with_replica(flash_attn_replica, "cpu") is None

    def token_attention(q, k, v, causal=False):
        return F.scaled_dot_product_attention(q, k, v)

    assert "wrong results" in env_check.compare_with_replica(token_attention, "cpu")

    def broken(q, k, v, causal=False):
        raise RuntimeError("FlashAttention only supports Ampere GPUs or newer.")

    problem = env_check.compare_with_replica(broken, "cpu")
    assert "fails on this machine" in problem and "Ampere" in problem


def test_flash_attn_needs_a_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert env_check.flash_attn_problem() == "no CUDA GPU"


def test_check_lists_flash_attn_only_for_anysat(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(env_check, "flash_attn_problem", lambda: None)
    assert env_check.check(anysat=False) == {env_check.GPU: None}
    assert env_check.check(anysat=True) == {env_check.GPU: None, env_check.FLASH_ATTN: None}


def test_run_setup() -> None:
    ok = {env_check.GPU: None, env_check.FLASH_ATTN: None}
    assert env_check.run_setup(ok, allow_fallback=False) == env_check.RunSetup(
        device="cuda", use_amp=True, use_flash_attn=True
    )
    unet = env_check.run_setup({env_check.GPU: None}, allow_fallback=False)
    assert unet.use_flash_attn is False and unet.fallbacks == ()

    no_flash = {env_check.GPU: None, env_check.FLASH_ATTN: "flash-attn cannot be imported"}
    with pytest.raises(env_check.EnvironmentCheckError) as exc:
        env_check.run_setup(no_flash, allow_fallback=False)
    assert env_check.FLASH_ATTN_HINT in exc.value.hints
    assert env_check.GPU_HINT not in exc.value.hints
    setup = env_check.run_setup(no_flash, allow_fallback=True)
    assert (setup.device, setup.use_amp, setup.use_flash_attn) == ("cuda", True, False)
    assert len(setup.fallbacks) == 1

    no_gpu = {env_check.GPU: "no CUDA GPU found", env_check.FLASH_ATTN: "no CUDA GPU"}
    setup = env_check.run_setup(no_gpu, allow_fallback=True)
    assert (setup.device, setup.use_amp, setup.use_flash_attn) == ("cpu", False, False)
    assert len(setup.fallbacks) == 2


def fake_machine(monkeypatch: pytest.MonkeyPatch, env: env_check.Environment, gpu: bool,
                 flash_problem: str | None) -> None:
    monkeypatch.setattr(env_check, "current_environment", lambda: env)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: gpu)
    monkeypatch.setattr(env_check, "flash_attn_problem", lambda: flash_problem)


def test_cli_env_check_on_the_reference_machine(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_machine(monkeypatch, REFERENCE_ENV, gpu=True, flash_problem=None)
    assert main(["env", "check"]) == 0
    out = capsys.readouterr().out
    assert "differs" not in out and "Warning" not in out
    assert "All runs: all requirements met." in out
    assert out.isascii()


def test_cli_env_check_without_flash_attn(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    env = env_check.Environment("3.13.16", "2.14.1+cu130", "13.0", None, "Tesla T4")
    fake_machine(monkeypatch, env, gpu=True, flash_problem="flash-attn cannot be imported")
    assert main(["env", "check", "--run", "lp_1"]) == 1
    out = capsys.readouterr().out
    assert "not installed" in out and "Warning" in out
    assert "lp_1: requirements not met." in out and "--allow-fallback" in out

    assert main(["env", "check", "--run", "unet_100"]) == 0
    out = capsys.readouterr().out
    assert env_check.FLASH_ATTN not in out
    assert "unet_100: all requirements met." in out

    assert main(["env", "check", "--run", "lp_1", "--allow-fallback"]) == 0
    assert "PyTorch replica" in capsys.readouterr().out


def test_cli_env_check_unknown_run(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["env", "check", "--run", "nope"]) == 2
    assert "Unknown run" in capsys.readouterr().err
