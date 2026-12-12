"""Phase 2: the paper's operators on dates x tickers DataFrames.

Each input is a DataFrame with a row per trading day and a column per stock.
Time-series operators work down each column over the last d days; cross-sectional
operators work across each row (one day, every stock). Definitions follow
Appendix A of the paper; a non-integer d means floor(d) days.

To implement, each with unit tests:
    time series     delay, delta, sum, product, stddev, correlation, covariance,
                    ts_min, ts_max, ts_argmin, ts_argmax, ts_rank, decay_linear
    cross-section   rank, scale, indneutralize
    element-wise    abs, log, sign, signedpower

min(x, d) and max(x, d) are ts_min and ts_max.
"""
