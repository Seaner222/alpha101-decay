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


# Task 2.8: the name and email that SEC asks scripts to send.

AGENT = "Jane Doe jane@example.com"


def test_sec_user_agent_from_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("SEC_USER_AGENT", AGENT)
    assert config.get_sec_user_agent(env_file=tmp_path / "missing.env") == AGENT


def test_sec_user_agent_from_env_file(monkeypatch, tmp_path):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(f"TIINGO_API_KEY=abc\nSEC_USER_AGENT={AGENT}\n", encoding="utf-8")
    assert config.get_sec_user_agent(env_file=env_file) == AGENT


def test_environment_beats_env_file_for_sec(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("SEC_USER_AGENT=File Name file@example.com\n", encoding="utf-8")
    monkeypatch.setenv("SEC_USER_AGENT", AGENT)
    assert config.get_sec_user_agent(env_file=env_file) == AGENT


@pytest.mark.parametrize(
    "content",
    ["", "SEC_USER_AGENT=\n", f"SEC_USER_AGENT={config.SEC_PLACEHOLDER}\n",
     "SEC_USER_AGENT=jane@example.com\n", "SEC_USER_AGENT=Jane Doe\n"],
    ids=["empty-file", "blank", "placeholder", "email-only", "name-only"],
)
def test_a_user_agent_without_a_name_and_an_email_raises(monkeypatch, tmp_path, content):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(content, encoding="utf-8")
    with pytest.raises(config.MissingUserAgentError, match="SEC_USER_AGENT"):
        config.get_sec_user_agent(env_file=env_file)


def test_the_example_env_file_holds_both_placeholders():
    example = (config.PROJECT_ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    assert "TIINGO_API_KEY=your-key-here" in example
    assert f"SEC_USER_AGENT={config.SEC_PLACEHOLDER}" in example
