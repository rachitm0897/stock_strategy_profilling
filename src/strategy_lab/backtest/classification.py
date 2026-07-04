from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


DEFAULT_BOUNDARIES = {
    "Now": 21,
    "Hurry": 63,
    "Fast": 252,
    "Build": 756,
    "Grow": 1764,
    "Compound": None,
}


def bucket_from_days(days: float, boundaries: dict[str, int | None] | None = None) -> str:
    boundaries = boundaries or DEFAULT_BOUNDARIES
    value = max(float(days), 0.25)
    for bucket in ("Now", "Hurry", "Fast", "Build", "Grow"):
        upper = boundaries[bucket]
        if upper is not None and value <= upper:
            return bucket
    return "Compound"


def _median_cross_sectional_ic(scores: pd.DataFrame, price_panel: pd.DataFrame, horizon: int) -> float:
    prices = price_panel[["date", "symbol", "close"]].drop_duplicates(["date", "symbol"])
    wide = prices.pivot(index="date", columns="symbol", values="close").sort_index()
    forward = wide.shift(-horizon) / wide - 1
    forward_long = forward.stack(future_stack=True).rename("forward_return").reset_index()
    merged = scores.merge(forward_long, on=["date", "symbol"], how="inner").dropna(subset=["strategy_score", "forward_return"])
    values: list[float] = []
    for _, group in merged.groupby("date"):
        if len(group) < 5:
            continue
        correlation = spearmanr(group["strategy_score"], group["forward_return"], nan_policy="omit").statistic
        if np.isfinite(correlation):
            values.append(abs(float(correlation)))
    return float(np.median(values)) if values else np.nan


def calculate_signal_half_life(scores: pd.DataFrame, price_panel: pd.DataFrame, horizons: list[int], periods_per_day: float = 1.0) -> tuple[float, dict[int, float]]:
    if scores.empty:
        return np.nan, {}
    decay = {int(horizon): _median_cross_sectional_ic(scores, price_panel, int(horizon)) for horizon in horizons}
    valid = {h: v for h, v in decay.items() if np.isfinite(v)}
    if not valid:
        return np.nan, decay
    peak_horizon = max(valid, key=valid.get)
    threshold = valid[peak_horizon] * 0.5
    later = [h for h in sorted(valid) if h >= peak_horizon and valid[h] <= threshold]
    return float((later[0] if later else max(valid)) / periods_per_day), decay


def calculate_entry_delay_tolerance(scores: pd.DataFrame, delays: list[int], periods_per_day: float = 1.0) -> tuple[float, dict[int, float]]:
    if scores.empty:
        return np.nan, {}
    wide = scores.pivot_table(index="date", columns="symbol", values="strategy_score", aggfunc="last").sort_index()
    persistence: dict[int, float] = {0: 1.0}
    for delay in delays:
        if delay == 0 or delay >= len(wide):
            continue
        correlations: list[float] = []
        for index in range(len(wide) - delay):
            left = wide.iloc[index]
            right = wide.iloc[index + delay]
            pair = pd.concat([left, right], axis=1).dropna()
            if len(pair) < 5:
                continue
            correlation = spearmanr(pair.iloc[:, 0], pair.iloc[:, 1], nan_policy="omit").statistic
            if np.isfinite(correlation):
                correlations.append(float(correlation))
        persistence[int(delay)] = float(np.median(correlations)) if correlations else np.nan
    valid = [delay for delay, value in persistence.items() if np.isfinite(value) and value >= 0.80]
    return float(max(valid, default=0.25) / periods_per_day), persistence


def calculate_rebalance_interval(rebalance_dates: list[pd.Timestamp], periods_per_day: float = 1.0) -> float:
    if len(rebalance_dates) < 2:
        return np.nan
    if periods_per_day > 1:
        gaps = []
        for left, right in zip(rebalance_dates[:-1], rebalance_dates[1:]):
            left = pd.Timestamp(left)
            right = pd.Timestamp(right)
            business_days = np.busday_count(left.date(), right.date())
            if business_days == 0:
                business_days = max(0.25, (right - left).total_seconds() / 3600 / periods_per_day)
            gaps.append(float(business_days))
        return float(np.median(gaps)) if gaps else np.nan
    dates = np.array([np.datetime64(pd.Timestamp(value).date()) for value in rebalance_dates])
    gaps = [np.busday_count(dates[index], dates[index + 1]) for index in range(len(dates) - 1)]
    return float(np.median(gaps)) if gaps else np.nan


def effective_horizon(metrics: dict[str, float], weights: dict[str, float]) -> float:
    terms = []
    total_weight = 0.0
    for name, weight in weights.items():
        value = metrics.get(name)
        if value is None or not np.isfinite(value):
            continue
        terms.append(float(weight) * math.log(max(float(value), 0.25)))
        total_weight += float(weight)
    if not terms or total_weight <= 0:
        return np.nan
    return float(math.exp(sum(terms) / total_weight))


def classification_confidence(
    horizon_metrics: dict[str, float],
    trades: pd.DataFrame,
    effective_days: float,
) -> tuple[float, dict[str, float]]:
    required = ["median_holding_days", "signal_half_life_days", "rebalance_interval_days", "entry_delay_tolerance_days"]
    measured = [horizon_metrics.get(name) for name in required]
    completeness = 100 * sum(value is not None and np.isfinite(value) for value in measured) / len(required)
    trade_count = len(trades)
    sample = min(100.0, 100 * math.log1p(trade_count) / math.log1p(500))
    valid = np.array([max(float(value), 0.25) for value in measured if value is not None and np.isfinite(value)])
    if len(valid) >= 2:
        log_dispersion = np.std(np.log(valid))
        agreement = float(100 * math.exp(-log_dispersion))
    else:
        agreement = 25.0
    if trades.empty or "entry_date" not in trades:
        stability = 25.0
    else:
        ordered = trades.sort_values("entry_date")
        midpoint = len(ordered) // 2
        halves = [ordered.iloc[:midpoint], ordered.iloc[midpoint:]]
        half_medians = [half["holding_days"].median() for half in halves if not half.empty]
        stability = 100.0 if len(half_medians) == 2 and max(half_medians) / max(min(half_medians), 0.25) <= 2 else 60.0
    confidence = 0.30 * completeness + 0.25 * sample + 0.25 * agreement + 0.20 * stability
    return float(np.clip(confidence, 0, 100)), {
        "metric_completeness_score": completeness,
        "sample_size_score": sample,
        "metric_agreement_score": agreement,
        "temporal_stability_score": stability,
    }


def classify_strategy(
    *,
    trades: pd.DataFrame,
    signal_scores: pd.DataFrame,
    price_panel: pd.DataFrame,
    rebalance_dates: list[pd.Timestamp],
    weights: dict[str, float],
    boundaries: dict[str, int | None],
    decay_horizons: list[int],
    delay_grid: list[int],
    periods_per_day: float = 1.0,
) -> dict[str, Any]:
    median_holding = float(trades["holding_days"].median()) if not trades.empty else np.nan
    period_horizons = [max(1, int(round(value * periods_per_day))) for value in decay_horizons]
    period_delays = [max(0, int(round(value * periods_per_day))) for value in delay_grid]
    half_life, decay_curve = calculate_signal_half_life(signal_scores, price_panel, period_horizons, periods_per_day)
    rebalance_interval = calculate_rebalance_interval(rebalance_dates, periods_per_day)
    entry_tolerance, persistence_curve = calculate_entry_delay_tolerance(signal_scores, period_delays, periods_per_day)
    horizon_metrics = {
        "median_holding_days": median_holding,
        "signal_half_life_days": half_life,
        "rebalance_interval_days": rebalance_interval,
        "entry_delay_tolerance_days": entry_tolerance,
    }
    effective_days = effective_horizon(horizon_metrics, weights)
    bucket = bucket_from_days(effective_days if np.isfinite(effective_days) else median_holding, boundaries)
    confidence, components = classification_confidence(horizon_metrics, trades, effective_days)
    return {
        **horizon_metrics,
        "effective_horizon_days": effective_days,
        "horizon_bucket": bucket,
        "classification_confidence": confidence,
        "confidence_components": components,
        "signal_decay_curve": decay_curve,
        "signal_persistence_curve": persistence_curve,
        "classification_method": "weighted geometric horizon from measured holding period, signal half-life, rebalance interval and entry-delay tolerance",
    }
