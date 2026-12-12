r"""Phase 0 check: confirm the Tiingo key loads and the API accepts it.

Run from the project root:
    Windows:  .venv\Scripts\python scripts\check_tiingo.py
    macOS:    .venv/bin/python scripts/check_tiingo.py

Uses one request of the free plan's hourly allowance.
"""

from __future__ import annotations

import sys

import requests

from alpha101.config import TOKEN_PAGE, MissingAPIKeyError, get_tiingo_key

META_URL = "https://api.tiingo.com/tiingo/daily/{ticker}"


def main(ticker: str = "AAPL") -> int:
    try:
        key = get_tiingo_key()
    except MissingAPIKeyError as err:
        print(f"Key not found. {err}")
        return 1

    try:
        response = requests.get(
            META_URL.format(ticker=ticker),
            headers={"Content-Type": "application/json", "Authorization": f"Token {key}"},
            timeout=30,
        )
    except requests.RequestException as err:
        print(f"Could not reach Tiingo: {err}")
        return 1

    if not response.ok:
        print(f"Tiingo answered HTTP {response.status_code}: {response.text[:200]}")
        if response.status_code in (401, 403):
            print(f"Check the key at {TOKEN_PAGE}")
        return 1

    meta = response.json()
    print(
        f"Key works. {str(meta.get('ticker', ticker)).upper()} ({meta.get('name', '?')}): "
        f"prices from {meta.get('startDate')} to {meta.get('endDate')}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
