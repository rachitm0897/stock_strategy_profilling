from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


LOWER_IS_BETTER = {
    "probability_of_loss_at_horizon",
    "downside_deviation",
    "max_recovery_days",
}


def _winsorized_percentile(series: pd.Series, *, lower_is_better: bool = False) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.dropna()
    if valid.empty:
        return pd.Series(np.nan, index=series.index)
    low, high = valid.quantile([0.05, 0.95])
    clipped = numeric.clip(low, high)
    count = clipped.notna().sum()
    ordinal = clipped.rank(method="average")
    ranks = ((ordinal - 0.5) / max(count, 1)) * 100
    return 100 - ranks if lower_is_better else ranks


def _weighted_score(frame: pd.DataFrame, weights: dict[str, float], suffix: str = "_score_component") -> pd.Series:
    numerator = pd.Series(0.0, index=frame.index)
    denominator = pd.Series(0.0, index=frame.index)
    for metric, weight in weights.items():
        column = f"{metric}{suffix}"
        if column not in frame:
            continue
        values = frame[column]
        available = values.notna()
        numerator.loc[available] += values.loc[available] * float(weight)
        denominator.loc[available] += float(weight)
    return numerator / denominator.replace(0, np.nan)


def score_results(
    results: pd.DataFrame,
    *,
    peer_columns: list[str],
    return_weights: dict[str, float],
    risk_weights: dict[str, float],
    efficiency_weights: dict[str, float],
    final_weights: dict[str, float],
) -> pd.DataFrame:
    scored = results.copy()
    all_metrics = set(return_weights) | set(risk_weights) | set(efficiency_weights)

    for metric in all_metrics:
        if metric not in scored:
            scored[metric] = np.nan
        component = pd.Series(np.nan, index=scored.index)
        for _, group in scored.groupby(peer_columns, dropna=False):
            component.loc[group.index] = _winsorized_percentile(
                group[metric], lower_is_better=metric in LOWER_IS_BETTER
            )
        scored[f"{metric}_score_component"] = component

    scored["return_score"] = _weighted_score(scored, return_weights)
    scored["risk_score"] = _weighted_score(scored, risk_weights)
    scored["risk_adjusted_score"] = _weighted_score(scored, efficiency_weights)

    # Robustness is computed from directly measured diagnostics, then percentile-normalized.
    robustness_raw = (
        0.35 * scored.get("oos_return_retention", 0).clip(-1, 2).fillna(0)
        + 0.25 * scored.get("positive_year_ratio", 0).clip(0, 1).fillna(0)
        + 0.20 * scored.get("parameter_stability", 0).clip(0, 1).fillna(0)
        + 0.20 * scored.get("cost_resilience", 0).clip(0, 1).fillna(0)
    )
    scored["robustness_raw"] = robustness_raw
    robustness_score = pd.Series(np.nan, index=scored.index)
    for _, group in scored.groupby(peer_columns, dropna=False):
        robustness_score.loc[group.index] = _winsorized_percentile(group["robustness_raw"])
    scored["robustness_score"] = robustness_score

    final = pd.Series(0.0, index=scored.index)
    weight_sum = pd.Series(0.0, index=scored.index)
    for column, weight in final_weights.items():
        if column not in scored:
            continue
        available = scored[column].notna()
        final.loc[available] += scored.loc[available, column] * float(weight)
        weight_sum.loc[available] += float(weight)
    scored["risk_return_score"] = final / weight_sum.replace(0, np.nan)
    return scored
