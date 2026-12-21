# alpha101-decay: notes for Claude Code

This repo tests whether the 101 alphas in Kakushadze's "101 Formulaic Alphas" (2016) still predict next-day US stock returns after publication, net of trading costs. The phase plan is private and lives outside this repo, at `../Alpha101_Plan.md`; the latest session handover is `../Alpha101_Handover.md`. Read the handover before starting work.

## Where this folder sits

- It is a nested git repo inside an Obsidian vault. The vault's own `.gitignore` excludes this whole folder, so never add it to the vault's repo or run vault git commands from here.
- The vault's CLAUDE.md also loads from the parent folders and points to the vault's AGENTS.md. Its study workflows (week prep, marking, flashcards) do not apply here. Two of its rules do: never commit secrets, and the Markdown rule below.
- Markdown rule for every .md file here: never write two colons in a row, or two runs of doubled equals signs on one line, unless the line is indented or inside a code fence. The vault's flashcard plugin rewrites such lines into cards.

## Commands

Run from this folder with the virtual environment's Python; nothing needs activating.

```text
Windows   .venv\Scripts\python -m pytest
          .venv\Scripts\python scripts\check_tiingo.py
macOS     .venv/bin/python -m pytest
          .venv/bin/python scripts/check_tiingo.py
Install   <venv python> -m pip install -r requirements.txt
```

Python 3.12 or newer: the pinned numpy has no 3.11 wheels.

## Rules

- The Tiingo key lives only in `.env` (git-ignored). `.env.example` keeps the placeholder `your-key-here`. Before every commit, check that `git diff --cached` contains no key.
- Send the key in the `Authorization: Token <key>` header, never in a URL. Free plan: 50 requests an hour, 1,000 a day, 1 GB a month, and reportedly 500 unique tickers a month.
- `SEC_USER_AGENT`, the name and email that SEC asks scripts to send, also lives only in `.env`; `.env.example` keeps the placeholder `your-name your-email@example.com`. Never write the real one into a tracked file.
- `data/` stays local: raw CSVs in `data/raw/`, Parquet tables in `data/processed/` with rows as dates and columns as tickers.
- Pin every new dependency in `requirements.txt` and add a loose lower bound in `pyproject.toml`.
- Every operator and alpha gets unit tests, and the tests run offline.
- No look-ahead: a signal computed after day t's close trades at the next open.
- The code runs on Windows and macOS, so build paths with `pathlib`.
