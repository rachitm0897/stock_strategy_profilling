from __future__ import annotations

import ast

import numpy as np
import pandas as pd

from strategy_lab.models import RankingFactor, Rule, StrategyDefinition


def _coerce_value(value):
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return value
    if text[0] in "[(" and text[-1] in "])":
        try:
            parsed = ast.literal_eval(text)
            return parsed
        except (SyntaxError, ValueError):
            return value
    try:
        return float(text)
    except ValueError:
        return value


def apply_rule(frame: pd.DataFrame, rule: Rule) -> pd.Series:
    series = frame[rule.field]
    op = rule.op
    value = _coerce_value(rule.value)
    if op == ">=":
        return series >= value
    if op == ">":
        return series > value
    if op == "<=":
        return series <= value
    if op == "<":
        return series < value
    if op == "==":
        return series == value
    if op == "between":
        return series.between(value[0], value[1], inclusive="both")
    percentile = series.rank(pct=True, method="average")
    if op == "top_pct":
        return percentile >= 1 - float(value)
    if op == "bottom_pct":
        return percentile <= float(value)
    raise ValueError(f"Unsupported operator: {op}")


def apply_screen(frame: pd.DataFrame, rules: list[Rule]) -> pd.DataFrame:
    if not rules:
        return frame.copy()
    mask = pd.Series(True, index=frame.index)
    for rule in rules:
        mask &= apply_rule(frame, rule).fillna(False)
    return frame.loc[mask].copy()


def composite_score(frame: pd.DataFrame, factors: list[RankingFactor]) -> pd.Series:
    if not factors:
        return pd.Series(np.nan, index=frame.index, name="strategy_score")
    score = pd.Series(0.0, index=frame.index)
    total_weight = 0.0
    for factor in factors:
        percentile = frame[factor.field].rank(pct=True, method="average")
        if factor.direction == "low":
            percentile = 1 - percentile
        weight = float(factor.weight)
        score += weight * percentile.fillna(0.0)
        total_weight += weight
    score = 100 * score / max(total_weight, 1e-12)
    score.name = "strategy_score"
    return score


def score_cross_section(frame: pd.DataFrame, strategy: StrategyDefinition) -> pd.DataFrame:
    screened = apply_screen(frame, strategy.screening_rules)
    if screened.empty:
        return screened.assign(strategy_score=pd.Series(dtype=float))
    screened = screened.copy()
    screened["strategy_score"] = composite_score(screened, strategy.ranking_factors)
    return screened.sort_values("strategy_score", ascending=False)
