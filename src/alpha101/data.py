"""Phase 1: the point-in-time S&P 500 universe and the daily price tables.

To build:
    membership   dates x tickers table, True when the stock was in the index
    tickers      every member since 2010, with renamed tickers mapped
    download     Tiingo end-of-day prices, one cached CSV per ticker in data/raw/,
                 yfinance for gaps, within the free plan's request limits
    clean        adjusted OHLCV on one trading calendar, saved to data/processed/
                 as one Parquet file per field (rows = dates, columns = tickers)
    coverage     share of each year's members with prices, and the constant universe
"""
