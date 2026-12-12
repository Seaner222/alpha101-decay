"""Phase 0: the Tiingo key loads from the environment or from a .env file."""

import pytest

from alpha101 import config


def test_key_from_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("TIINGO_API_KEY", "abc123")
    assert config.get_tiingo_key(env_file=tmp_path / "missing.env") == "abc123"


def test_key_from_env_file(monkeypatch, tmp_path):
    monkeypatch.delenv("TIINGO_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("TIINGO_API_KEY=from-file\n", encoding="utf-8")
    assert config.get_tiingo_key(env_file=env_file) == "from-file"


def test_environment_beats_env_file(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("TIINGO_API_KEY=from-file\n", encoding="utf-8")
    monkeypatch.setenv("TIINGO_API_KEY", "from-env")
    assert config.get_tiingo_key(env_file=env_file) == "from-env"


@pytest.mark.parametrize(
    "content",
    ["", "TIINGO_API_KEY=\n", "TIINGO_API_KEY=your-key-here\n"],
    ids=["empty-file", "blank-key", "placeholder"],
)
def test_missing_or_placeholder_key_raises(monkeypatch, tmp_path, content):
    monkeypatch.delenv("TIINGO_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(content, encoding="utf-8")
    with pytest.raises(config.MissingAPIKeyError, match="TIINGO_API_KEY"):
        config.get_tiingo_key(env_file=env_file)
