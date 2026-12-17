from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

import pytest

from gfm_agb import cli

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "reproduce.ipynb"


def _notebook() -> dict:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def _commands() -> list[str]:
    lines = [line.strip() for cell in _notebook()["cells"] if cell["cell_type"] == "code"
             for line in "".join(cell["source"]).splitlines()]
    return [line[len("!gfm-agb "):] for line in lines if line.startswith("!gfm-agb ")]


def test_notebook_is_saved_without_outputs() -> None:
    nb = _notebook()
    assert nb["nbformat"] == 4
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
    assert NOTEBOOK.read_text(encoding="utf-8").isascii()


@pytest.mark.parametrize("command", _commands())
def test_notebook_commands_are_valid(command: str) -> None:
    args = cli.build_parser().parse_args(shlex.split(command))
    assert callable(args.func)


def test_readme_links_point_to_files() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    targets = re.findall(r"\]\(([^)#\s]+)\)", text)
    local = [t for t in targets if not t.startswith(("http://", "https://"))]
    assert local
    missing = [t for t in local if not (ROOT / t).exists()]
    assert missing == []
