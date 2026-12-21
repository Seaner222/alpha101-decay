"""Phase 0: the package imports, paths resolve, and secrets and data stay out of git."""

import importlib

import pytest

from alpha101 import config


@pytest.mark.parametrize(
    "module",
    [
        "alpha101.data",
        "alpha101.inputs",
        "alpha101.operators",
        "alpha101.formulas",
        "alpha101.alphas",
        "alpha101.crosscheck",
        "alpha101.edgar",
        "alpha101.industry",
        "alpha101.evaluate",
    ],
)
def test_modules_import(module):
    importlib.import_module(module)


def test_project_root_holds_pyproject():
    assert (config.PROJECT_ROOT / "pyproject.toml").is_file()


def test_env_file_and_data_are_gitignored():
    lines = (config.PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".env" in lines
    assert "data/*" in lines
