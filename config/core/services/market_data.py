"""Market data download and cleaning rules adapted from the uploaded Data.ipynb files."""

from __future__ import annotations

from datetime import date
import time

import numpy as np
import pandas as pd
import yfinance as yf
from django.core.cache import cache

from .universes import UNIVERSES


START_DATE = "2021-01-01"
CHUNK_SIZE = 10
MAX_ATTEMPTS = 3
ROW_COVERAGE_THRESHOLD = 0.90
FFILL_LIMIT = 5
OUTLIER_THRESHOLDS = {
    "Turkey": 0.15,
    "China": 0.25,
}
OUTLIER_EXCEPTION_DATES = {"2023-02-15", "2022-02-24"}

COUNTRY_LABELS = {
    "USA": "Amerika",
    "Turkey": "Türkiye",
    "Japan": "Japonya",
    "Germany": "Almanya",
    "UK": "İngiltere",
    "China": "Çin",
}


class MarketDataError(RuntimeError):
    """Raised when market data cannot be downloaded or cleaned."""


def _extract_close(downloaded: pd.DataFrame, batch: list[str]) -> pd.DataFrame:
    """Extract the adjusted Close field across yfinance's column layouts."""
    if downloaded is None or downloaded.empty:
        return pd.DataFrame()

    close = None
    if isinstance(downloaded.columns, pd.MultiIndex):
        for level in range(downloaded.columns.nlevels):
            if "Close" in downloaded.columns.get_level_values(level):
                close = downloaded.xs("Close", axis=1, level=level)
                break
    elif "Close" in downloaded.columns:
        close = downloaded["Close"]

    if close is None:
        return pd.DataFrame()

    if isinstance(close, pd.Series):
        ticker = batch[0] if batch else close.name
        close = close.to_frame(name=ticker)

    # Keep only the symbols requested in this batch, in their original order.
    usable = [ticker for ticker in batch if ticker in close.columns]
    if not usable and len(batch) == 1 and close.shape[1] == 1:
        close.columns = [batch[0]]
        usable = [batch[0]]

    return close.loc[:, usable].copy() if usable else pd.DataFrame()


def _download_prices(country: str) -> tuple[pd.DataFrame, list[str]]:
    tickers = UNIVERSES[country]
    end_date = (pd.Timestamp.today().normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    series_by_ticker: dict[str, pd.Series] = {}
    remaining = list(tickers)

    for attempt in range(1, MAX_ATTEMPTS + 1):
        if not remaining:
            break

        failed: list[str] = []
        for start in range(0, len(remaining), CHUNK_SIZE):
            batch = remaining[start:start + CHUNK_SIZE]
            try:
                downloaded = yf.download(
                    tickers=batch,
                    start=START_DATE,
                    end=end_date,              # yfinance end is exclusive
                    interval="1d",
                    auto_adjust=True,          # same adjusted-price convention as Data.ipynb
                    progress=False,
                    threads=False,
                    group_by="column",
                    multi_level_index=True,
                    timeout=25,
                )
                close = _extract_close(downloaded, batch)
                for ticker in batch:
                    if ticker in close.columns:
                        values = close[ticker].dropna()
                        if not values.empty:
                            series_by_ticker[ticker] = close[ticker].rename(ticker)
                        else:
                            failed.append(ticker)
                    else:
                        failed.append(ticker)
            except Exception:
                failed.extend(batch)

            time.sleep(0.5)

        remaining = list(dict.fromkeys(failed))
        if remaining and attempt < MAX_ATTEMPTS:
            time.sleep(1.0)

    if not series_by_ticker:
        raise MarketDataError(
            "Yahoo Finance'ten fiyat verisi alınamadı. Biraz sonra tekrar deneyin."
        )

    prices = pd.concat(series_by_ticker.values(), axis=1).sort_index()
    prices = prices.loc[:, ~prices.columns.duplicated()]
    prices.index = pd.to_datetime(prices.index)
    if getattr(prices.index, "tz", None) is not None:
        prices.index = prices.index.tz_localize(None)
    prices.index.name = "Date"
    prices.columns.name = "Ticker"
    return prices, remaining


def get_market_returns(country: str, use_cache: bool = True) -> tuple[pd.DataFrame, dict]:
    """
    Download prices, apply the uploaded notebooks' missing-data protocol,
    and return a complete daily log-return panel.
    """
    if country not in UNIVERSES:
        raise MarketDataError("Geçersiz ülke seçimi.")

    cache_key = f"econophysics_returns_v2_{country}_{date.today().isoformat()}"
    if use_cache:
        cached = cache.get(cache_key)
        if cached is not None:
            cached_returns, cached_meta = cached
            return cached_returns.copy(), dict(cached_meta)

    prices, failed_tickers = _download_prices(country)
    prices = prices.dropna(axis=1, how="all")
    prices = prices[prices.index.dayofweek < 5]

    if prices.empty:
        raise MarketDataError("Seçilen ülke için kullanılabilir fiyat verisi bulunamadı.")

    # Coverage is measured before removing sparse dates or filling short gaps.
    coverage = pd.DataFrame({
        "first_date": prices.apply(lambda col: col.first_valid_index()),
        "last_date": prices.apply(lambda col: col.last_valid_index()),
        "observations": prices.count(),
        "missing": prices.isna().sum(),
        "coverage_pct": (prices.count() / max(len(prices), 1) * 100).round(2),
    })

    # Remove dates with less than 90% coverage across the available universe.
    prices = prices[prices.notna().mean(axis=1) >= ROW_COVERAGE_THRESHOLD]

    # Fill no more than five consecutive trading-day gaps per share.
    prices = prices.ffill(limit=FFILL_LIMIT)

    if prices.empty:
        raise MarketDataError("Eksik veri temizliğinden sonra kullanılabilir veri kalmadı.")

    # Daily logarithmic returns; equivalent to log(P_t / P_(t-1)).
    returns = np.log(prices).diff().iloc[1:]
    returns = returns.replace([np.inf, -np.inf], np.nan)

    threshold = OUTLIER_THRESHOLDS.get(country, 0.5)
    allowed_dates = returns.index.isin(
        pd.to_datetime(list(OUTLIER_EXCEPTION_DATES))
    )
    outlier_mask = returns.abs().gt(threshold)
    if len(allowed_dates):
        outlier_mask.loc[allowed_dates, :] = False

    # Keep the same synchronized-sample rule as the notebooks:
    # if one stock has an extreme return, drop that entire date.
    returns = returns.loc[~outlier_mask.any(axis=1)]

    # If a stock still contains missing values after the five-day fill,
    # exclude that entire stock rather than pairwise-dropping observations.
    returns = returns.dropna(axis=1, how="any")
    returns = returns.dropna(axis=0, how="any")

    # Constant or non-finite columns cannot produce meaningful dependence measures.
    valid_columns = [
        col for col in returns.columns
        if np.isfinite(returns[col].to_numpy(dtype=float)).all()
        and returns[col].std(ddof=1) > 0
    ]
    returns = returns.loc[:, valid_columns]

    if returns.shape[1] < 2 or returns.shape[0] < 100:
        raise MarketDataError(
            "Temizlikten sonra analiz için yeterli hisse veya işlem günü kalmadı."
        )

    metadata = {
        "country": country,
        "country_label": COUNTRY_LABELS[country],
        "universe_count": len(UNIVERSES[country]),
        "downloaded_count": int(prices.shape[1]),
        "usable_count": int(returns.shape[1]),
        "removed_tickers": sorted(set(prices.columns) - set(returns.columns)),
        "failed_tickers": failed_tickers,
        "observation_count": int(returns.shape[0]),
        "start_date": returns.index.min().strftime("%Y-%m-%d"),
        "end_date": returns.index.max().strftime("%Y-%m-%d"),
        "coverage_rows": int(coverage.shape[0]),
        "average_coverage_pct": round(float(coverage["coverage_pct"].mean()), 2),
        "outlier_threshold": threshold,
    }

    if use_cache:
        cache.set(cache_key, (returns.copy(), dict(metadata)), timeout=60 * 60)

    return returns, metadata
