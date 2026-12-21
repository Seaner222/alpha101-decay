"""Project paths, the study's date span, the Tiingo API key and the User-Agent for SEC.

The key comes from the TIINGO_API_KEY environment variable or, if that is not set,
from a .env file in the project root. Copy .env.example to .env and paste your key
there; git ignores .env, so the key never reaches GitHub. SEC_USER_AGENT, the name and
email that SEC asks scripts to send, comes from the same two places.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"  # one cached CSV per ticker (Phase 1)
PROCESSED_DIR = DATA_DIR / "processed"  # Parquet tables: rows = dates, columns = tickers
REPORTS_DIR = PROJECT_ROOT / "reports"
REFERENCE_DIR = PROJECT_ROOT / "reference"  # hand-checked tables, kept in git
# Your copy of the paper (arXiv 1601.00991) and its text, from which the formulas are read;
# they stay local with the rest of data/, since WorldQuant keeps the copyright in the formulas.
PAPER_DIR = DATA_DIR / "paper"
PAPER_PDF = PAPER_DIR / "1601.00991.pdf"
PAPER_TEXT = PAPER_DIR / "1601.00991.txt"
ALPHAS_DIR = PROCESSED_DIR / "alphas"  # one Parquet table per alpha (Phase 2)
# The cross-check of task 2.7: its sample, the outside code it runs, and that code's values.
CROSSCHECK_DIR = DATA_DIR / "crosscheck"
# SEC's bulk file of company records, from which task 2.8 takes industry codes.
EDGAR_DIR = RAW_DIR / "edgar"

# The study span. The paper's sample starts on 4 Jan 2010, and the membership file's
# last change row is Tuesday 18 Aug 2026, so the study ends that day.
STUDY_START = "2010-01-04"
STUDY_END = "2026-08-18"
# The first test window, the paper's own sample, runs from STUDY_START to the end of 2013.
PAPER_END = "2013-12-31"
# The three test windows: the paper's own sample, the two years before the paper was
# public, and everything since.
WINDOWS = {
    "2010-13": (STUDY_START, PAPER_END),
    "2014-15": ("2014-01-01", "2015-12-31"),
    "2016-26": ("2016-01-01", STUDY_END),
}

TOKEN_PAGE = "https://api.tiingo.com/account/api/token"
_PLACEHOLDER = "your-key-here"


class MissingAPIKeyError(RuntimeError):
    """Raised when no usable Tiingo API key is configured."""


def get_tiingo_key(env_file: Path | None = None) -> str:
    """Return the Tiingo API key.

    The environment variable wins over the .env file, so a key set in the shell
    (or by CI) is never overridden by a stale file. Reading the file does not
    change os.environ.
    """
    key = os.environ.get("TIINGO_API_KEY", "").strip()
    if not key:
        path = env_file if env_file is not None else PROJECT_ROOT / ".env"
        key = (dotenv_values(path).get("TIINGO_API_KEY") or "").strip()
    if not key or key == _PLACEHOLDER:
        raise MissingAPIKeyError(
            "TIINGO_API_KEY is not set. Copy .env.example to .env in the project root "
            f"and paste your key from {TOKEN_PAGE}"
        )
    return key


SEC_RULES_PAGE = "https://www.sec.gov/os/accessing-edgar-data"
SEC_PLACEHOLDER = "your-name your-email@example.com"


class MissingUserAgentError(RuntimeError):
    """Raised when no name and email are configured for requests to SEC."""


def get_sec_user_agent(env_file: Path | None = None) -> str:
    """Return the User-Agent for requests to SEC: a name and an email.

    SEC refuses scripts that do not name themselves this way. Like the Tiingo key, the
    value comes from the environment variable SEC_USER_AGENT or, if that is not set,
    from the .env file, so it never reaches GitHub. It must hold at least one word with
    an @ in it (the email) and one without (the name).
    """
    agent = os.environ.get("SEC_USER_AGENT", "").strip()
    if not agent:
        path = env_file if env_file is not None else PROJECT_ROOT / ".env"
        agent = (dotenv_values(path).get("SEC_USER_AGENT") or "").strip()
    words = agent.split()
    has_email = any("@" in word for word in words)
    has_name = any("@" not in word for word in words)
    if agent == SEC_PLACEHOLDER or not (has_email and has_name):
        raise MissingUserAgentError(
            "SEC_USER_AGENT is not set to a name and an email. Add a line"
            f" SEC_USER_AGENT={SEC_PLACEHOLDER} with your own to .env in the project root;"
            f" SEC's rules for scripts are at {SEC_RULES_PAGE}"
        )
    return agent


def ensure_data_dirs() -> None:
    """Create the git-ignored data folders if they do not exist yet."""
    for folder in (RAW_DIR, PROCESSED_DIR):
        folder.mkdir(parents=True, exist_ok=True)
