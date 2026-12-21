"""
Fetch 10 years of adjusted daily prices for the 50 FBM KLCI constituents
and KLCI benchmark. Write annualized return, volatility, and correlation
data to data.json for index.html.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# Bursa stock code plus .KL is the Yahoo Finance symbol.
# The names are also the labels shown in the portfolio selector.
STOCKS = [
    ("99 Speed Mart", "5326.KL"),
    ("Alliance Bank", "2488.KL"),
    ("AMMB", "1015.KL"),
    ("Axiata", "6888.KL"),
    ("CelcomDigi", "6947.KL"),
    ("CIMB", "1023.KL"),
    ("Dialog Group", "7277.KL"),
    ("Eco-Shop", "5337.KL"),
    ("Frontken", "0128.KL"),
    ("Gamuda", "5398.KL"),
    ("Gas Malaysia", "5209.KL"),
    ("Hong Leong Bank", "5819.KL"),
    ("IHH Healthcare", "5225.KL"),
    ("IGB REIT", "5227.KL"),
    ("IJM", "3336.KL"),
    ("Inari Amertron", "0166.KL"),
    ("IOI Corporation", "1961.KL"),
    ("IOI Properties", "5249.KL"),
    ("KL Kepong", "2445.KL"),
    ("KPJ Healthcare", "5878.KL"),
    ("Malayan Banking (Maybank)", "1155.KL"),
    ("Malayan Cement", "3794.KL"),
    ("Maxis", "6012.KL"),
    ("Malaysian Pacific Industries", "3867.KL"),
    ("MISC", "3816.KL"),
    ("MR DIY", "5296.KL"),
    ("Nestlé Malaysia", "4707.KL"),
    ("Petronas Chemicals", "5183.KL"),
    ("Petronas Dagangan", "5681.KL"),
    ("Petronas Gas", "6033.KL"),
    ("PPB Group", "4065.KL"),
    ("Press Metal", "8869.KL"),
    ("Public Bank", "1295.KL"),
    ("QL Resources", "7084.KL"),
    ("RHB Bank", "1066.KL"),
    ("SD Guthrie", "5285.KL"),
    ("Sime Darby", "4197.KL"),
    ("Sime Darby Property", "5288.KL"),
    ("Sunway", "5211.KL"),
    ("Sunway Construction", "5263.KL"),
    ("Sunway Healthcare", "5310.KL"),
    ("Tenaga Nasional", "5347.KL"),
    ("Telekom Malaysia", "4863.KL"),
    ("TIME dotCom", "5031.KL"),
    ("Top Glove", "7113.KL"),
    ("United Plantations", "2089.KL"),
    ("ViTrox", "0097.KL"),
    ("Westports", "5246.KL"),
    ("YTL Corporation", "4677.KL"),
    ("YTL Power", "6742.KL"),
]

BENCHMARK = ("KLCI", "^KLSE")
YEARS = 10
TRADING_DAYS = 252
OUT = Path(__file__).resolve().parent.parent / "data.json"


def download_prices() -> pd.DataFrame:
    import yfinance as yf

    symbols = [symbol for _, symbol in STOCKS] + [BENCHMARK[1]]
    last_error = None

    for attempt in range(1, 4):
        try:
            end = pd.Timestamp.today().normalize() + pd.Timedelta(days=1)
            start = end - pd.DateOffset(years=YEARS)
            raw = yf.download(
                symbols,
                start=start,
                end=end,
                auto_adjust=True,
                progress=False,
                threads=True,
                group_by="column",
            )

            if raw.empty:
                raise RuntimeError("Yahoo Finance returned no prices.")

            close = raw["Close"] if "Close" in raw.columns.get_level_values(0) else raw

            # yfinance returns a Series in some single-symbol cases; normalize
            # it to a DataFrame so the rest of the script has one shape.
            if isinstance(close, pd.Series):
                close = close.to_frame(name=symbols[0])

            close = close.reindex(columns=symbols)
            close = close.sort_index()
            close = close.loc[:, ~close.columns.duplicated()]

            # Reject a failed ticker rather than silently omitting a stock
            # that would still appear in the selector.
            missing = [s for s in symbols if s not in close.columns or close[s].count() < 180]
            if missing:
                raise RuntimeError(
                    "Insufficient Yahoo Finance history for: " + ", ".join(missing)
                )

            return close

        except Exception as exc:  # noqa: BLE001
            last_error = repr(exc)
            print(f"Download attempt {attempt} failed: {last_error}", file=sys.stderr)
            time.sleep(4 * attempt)

    raise RuntimeError(f"Could not download the full stock universe: {last_error}")


def nearest_correlation(matrix: np.ndarray) -> np.ndarray:
    """Make a symmetric correlation matrix positive definite."""
    matrix = (matrix + matrix.T) / 2
    np.fill_diagonal(matrix, 1.0)

    values, vectors = np.linalg.eigh(matrix)
    values = np.maximum(values, 1e-8)
    fixed = vectors @ np.diag(values) @ vectors.T

    scale = np.sqrt(np.maximum(np.diag(fixed), 1e-12))
    fixed = fixed / np.outer(scale, scale)
    fixed = np.clip((fixed + fixed.T) / 2, -0.999, 0.999)
    np.fill_diagonal(fixed, 1.0)
    return fixed


def compute(prices: pd.DataFrame) -> dict:
    log_returns = np.log(prices / prices.shift(1))
    count = len(STOCKS) + 1

    names = [name for name, _ in STOCKS] + [BENCHMARK[0]]
    tickers = [ticker for _, ticker in STOCKS] + [BENCHMARK[1]]

    ann_ret = []
    vol = []
    for ticker in tickers:
        series = log_returns[ticker].dropna()
        if len(series) < 180:
            raise RuntimeError(f"Too little usable history for {ticker}: {len(series)} days")
        ann_ret.append(float(np.exp(series.mean() * TRADING_DAYS) - 1))
        vol.append(float(series.std(ddof=1) * np.sqrt(TRADING_DAYS)))

    corr = log_returns.corr(min_periods=180).to_numpy(dtype=float)
    if corr.shape != (count, count) or not np.isfinite(corr).all():
        raise RuntimeError("Could not calculate a complete correlation matrix.")

    # Each pair can have a different overlapping date range, so repair the
    # resulting matrix before the browser uses Cholesky decomposition.
    corr = nearest_correlation(corr)

    return {
        "names": names,
        "tickers": tickers,
        "annRet": ann_ret,
        "vol": vol,
        "corr": corr.tolist(),
    }


def main() -> None:
    prices = download_prices()
    stats = compute(prices)

    output = {
        "asOf": prices.index[-1].strftime("%Y-%m-%d"),
        "start": prices.index[0].strftime("%Y-%m-%d"),
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "Yahoo Finance via yfinance, adjusted close",
        "benchmarkIndex": len(STOCKS),
        **stats,
    }

    OUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT}; prices through {output['asOf']}")
    print(f"Stocks: {len(STOCKS)} plus {BENCHMARK[0]} benchmark")


if __name__ == "__main__":
    main()
