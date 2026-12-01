"""Download, validate and cache Binance BTC/USDT 1h candles, build features, split data.

Download/validation/feature logic is taken from the instruction notebook unchanged;
only the train/val split is added.
"""

import json
import ssl
import time
from urllib.parse import urlencode
from urllib.request import urlopen

import certifi
import numpy as np
import pandas as pd

from rl_trading.config import (
    DATA_DIR, DOWNLOAD_START, EVAL_END, EVAL_START, TRAIN_START, VAL_START,
)

DATA_PATH = DATA_DIR / f"binance-BTCUSDT-1h-{DOWNLOAD_START:%Y%m%d}-{EVAL_END:%Y%m%d}.pkl"


def validate_hourly(frame, start, end, label, verbose=True):
    expected = pd.date_range(start, end, freq="h", inclusive="left")
    missing = expected.difference(frame.index)
    unexpected = frame.index.difference(expected)
    if (frame.empty or frame.index.has_duplicates or not frame.index.is_monotonic_increasing
            or len(missing) or len(unexpected)):
        raise ValueError(f"{label}: incomplete/invalid hourly data; "
                         f"missing={len(missing)}, unexpected={len(unexpected)}, "
                         f"first missing={missing[:5].tolist()}")
    values = frame[["open", "high", "low", "close", "volume"]]
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError(f"{label}: non-finite OHLCV values")
    if ((values[["open", "high", "low", "close"]] <= 0).any().any()
            or (values["volume"] < 0).any()
            or (values["high"] < values[["open", "low", "close"]].max(axis=1)).any()
            or (values["low"] > values[["open", "high", "close"]].min(axis=1)).any()):
        raise ValueError(f"{label}: invalid OHLCV values")
    if verbose:
        print(f"{label}: {len(frame):,} candles, {frame.index.min()} to {frame.index.max()}; no missing hours")


def _download_klines(start, end):
    """Paginate the public Binance kline endpoint (no API key)."""
    rows = []
    cursor = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)
    while cursor < end_ms:
        query = urlencode(dict(symbol="BTCUSDT", interval="1h", startTime=cursor,
                               endTime=end_ms - 1, limit=1000))
        with urlopen("https://data-api.binance.vision/api/v3/klines?" + query, timeout=30,
                     context=ssl.create_default_context(cafile=certifi.where())) as response:
            batch = json.load(response)
        if not isinstance(batch, list) or not batch:
            raise RuntimeError(f"Binance returned no usable data at {cursor}: {batch}")
        next_cursor = int(batch[-1][0]) + 3_600_000
        if next_cursor <= cursor:
            raise RuntimeError("Binance pagination did not advance")
        rows.extend(batch)
        cursor = next_cursor
        time.sleep(0.1)
    df = pd.DataFrame([row[1:6] for row in rows],
                      columns=["open", "high", "low", "close", "volume"], dtype=float,
                      index=pd.to_datetime([row[0] for row in rows], unit="ms", utc=True))
    df.index.name = "date_open"
    df["date_close"] = pd.to_datetime([row[6] for row in rows], unit="ms", utc=True)
    return df


def _fill_training_gaps(df, start, verbose=True):
    """Forward-fill missing hours (Binance maintenance) located BEFORE the validation window.

    A missing candle becomes a flat candle (OHLC = previous close, volume 0). Val/eval candles
    are never filled: a gap there still raises in validate_hourly.
    """
    full = pd.date_range(start, EVAL_END, freq="h", inclusive="left")
    missing = full.difference(df.index)
    fillable = missing[missing < VAL_START]
    if len(fillable) == 0:
        return df
    df = df.reindex(df.index.union(fillable))
    prev_close = df["close"].ffill()
    for col in ["open", "high", "low", "close"]:
        df.loc[fillable, col] = prev_close.loc[fillable]
    df.loc[fillable, "volume"] = 0.0
    df.loc[fillable, "date_close"] = fillable + pd.Timedelta(hours=1) - pd.Timedelta(milliseconds=1)
    if verbose:
        print(f"Filled {len(fillable)} missing training hours: {fillable.tolist()}")
    return df


def load_raw(verbose=True, download_start=DOWNLOAD_START):
    """Raw OHLCV from cache, downloading it on first call (one cache file per start date)."""
    path = DATA_PATH if download_start == DOWNLOAD_START else \
        DATA_DIR / f"binance-BTCUSDT-1h-{download_start:%Y%m%d}-{EVAL_END:%Y%m%d}.pkl"
    if path.exists():
        df = pd.read_pickle(path)
    else:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        df = _fill_training_gaps(_download_klines(download_start, EVAL_END), download_start, verbose)
        validate_hourly(df, download_start, EVAL_END, "Downloaded data", verbose)
        # Write the cache only after a download: parallel training processes read it concurrently
        df.to_pickle(path)
        return df
    validate_hourly(df, download_start, EVAL_END, "Downloaded data", verbose)
    return df


def add_features(df, extra=False):
    """Causal features: all rolling windows use only present/past candles.

    Env convention: every column whose name contains "feature" is part of the observation.
    extra=True adds context the notebook features lack (they only describe the current candle):
    multi-horizon log-returns (momentum / mean reversion), realized volatility (regime),
    hour of day as sin/cos (intraday seasonality, continuous across midnight).
    """
    df = df.copy()
    df["feature_close"] = df["close"].pct_change()
    df["feature_open"] = df["open"] / df["close"]
    df["feature_high"] = df["high"] / df["close"]
    df["feature_low"] = df["low"] / df["close"]
    df["feature_volume"] = df["volume"] / df["volume"].rolling(7 * 24).max()
    if extra:
        log_close = np.log(df["close"])
        for h in (6, 24, 168):  # 168h = the 7-day download warm-up, so no row is lost
            df[f"feature_ret_{h}h"] = log_close - log_close.shift(h)
        df["feature_vol_24h"] = log_close.diff().rolling(24).std()
        hour = df.index.hour
        df["feature_hour_sin"] = np.sin(2 * np.pi * hour / 24)
        df["feature_hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return df.replace([np.inf, -np.inf], np.nan).dropna()


def load_splits(verbose=True, train_start=None, extra_features=False):
    """Return {"train", "val", "train_full", "eval"} DataFrames with features.

    train_start: optional earlier start of the training range (default: notebook's TRAIN_START,
    one year before eval). Val and eval windows never change.

    train      : TRAIN_START -> VAL_START   (fit the agent)
    val        : VAL_START   -> EVAL_START  (compare experiments, select the model)
    train_full : TRAIN_START -> EVAL_START  (optional final retraining = train + val)
    eval       : EVAL_START  -> EVAL_END    (submission only, opened once)
    """
    train_start = TRAIN_START if train_start is None else pd.Timestamp(train_start, tz="UTC")
    assert train_start <= TRAIN_START, "training range can only be extended backwards"
    df = add_features(load_raw(verbose, download_start=train_start - pd.Timedelta(days=7)), extra=extra_features)
    bounds = {
        "train": (train_start, VAL_START),
        "val": (VAL_START, EVAL_START),
        "train_full": (train_start, EVAL_START),
        "eval": (EVAL_START, EVAL_END),
    }
    splits = {}
    for name, (start, end) in bounds.items():
        part = df.loc[(df.index >= start) & (df.index < end)].copy()
        validate_hourly(part, start, end, name, verbose)
        splits[name] = part
    assert splits["train"].index.max() < splits["val"].index.min(), "Train/val overlap"
    assert splits["train_full"].index.max() < splits["eval"].index.min(), "Train/eval overlap"
    return splits


def prepare_splits(feature_cfg=None, verbose=False, train_start=None):
    """load_splits() + the feature options of an experiment config.

    feature_cfg keys (all optional):
      drop      : list of feature columns to remove (e.g. the redundant "feature_open")
      normalize : z-score every feature column, with mean/std fitted on `fit_on` ONLY
      fit_on    : "train" for experiments, "train_full" for the final model (never "val"/"eval")
      extra     : add the enriched context features (see add_features)
    """
    cfg = feature_cfg or {}
    splits = load_splits(verbose, train_start, extra_features=cfg.get("extra", False))
    drop = cfg.get("drop", [])
    splits = {k: v.drop(columns=drop) for k, v in splits.items()}
    if cfg.get("normalize"):
        fit_on = cfg.get("fit_on", "train")
        assert fit_on in ("train", "train_full"), "normalisation stats must come from training data only"
        cols = [c for c in splits[fit_on].columns if "feature" in c]
        mean, std = splits[fit_on][cols].mean(), splits[fit_on][cols].std()
        for part in splits.values():
            part[cols] = (part[cols] - mean) / std
    return splits
