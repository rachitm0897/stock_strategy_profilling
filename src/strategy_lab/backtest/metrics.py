from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


TRADING_DAYS = 252


def _cagr(returns: pd.Series, periods_per_year: float = TRADING_DAYS) -> float:
    returns = returns.dropna()
    if returns.empty:
        return np.nan
    years = len(returns) / periods_per_year
    terminal = float((1 + returns).prod())
    if years <= 0 or terminal <= 0:
        return -1.0 if terminal <= 0 else np.nan
    return terminal ** (1 / years) - 1


def _drawdown_details(returns: pd.Series) -> tuple[pd.Series, int, float]:
    equity = (1 + returns.fillna(0)).cumprod()
    peak = equity.cummax()
    drawdown = equity / peak - 1
    underwater = drawdown < 0
    durations: list[int] = []
    current = 0
    for flag in underwater:
        if flag:
            current += 1
        elif current:
            durations.append(current)
            current = 0
    if current:
        durations.append(current)
    return drawdown, max(durations, default=0), float(np.mean(durations)) if durations else 0.0


def _rolling_horizon_returns(returns: pd.Series, horizon_days: int) -> pd.Series:
    if horizon_days <= 1:
        return returns.copy()
    return (1 + returns).rolling(horizon_days).apply(np.prod, raw=True) - 1


def calculate_metrics(
    returns_frame: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    horizon_days: int,
    annual_risk_free_rate: float,
    periods_per_year: float = TRADING_DAYS,
) -> dict[str, float | int | None]:
    r = returns_frame.set_index("date")["net_return"].astype(float).fillna(0.0)
    gross = returns_frame.set_index("date")["gross_return"].astype(float).fillna(0.0)
    benchmark = returns_frame.set_index("date")["equal_weight_benchmark"].astype(float).fillna(0.0)
    spy = returns_frame.set_index("date")["spy_return"].astype(float).fillna(0.0)
    rf_daily = (1 + annual_risk_free_rate) ** (1 / periods_per_year) - 1
    excess_daily = r - rf_daily
    volatility = r.std(ddof=1) * math.sqrt(periods_per_year)
    downside = r.where(r < 0, 0).std(ddof=1) * math.sqrt(periods_per_year)
    drawdown, max_recovery_days, avg_recovery_days = _drawdown_details(r)
    expected_shortfall = r[r <= r.quantile(0.05)].mean() if len(r) else np.nan
    rolling_horizon = _rolling_horizon_returns(r, max(1, int(horizon_days))).dropna()
    annual_return = _cagr(r, periods_per_year)
    gross_annual_return = _cagr(gross, periods_per_year)
    benchmark_return = _cagr(benchmark, periods_per_year)
    spy_return = _cagr(spy, periods_per_year)
    total_return = float((1 + r).prod() - 1) if len(r) else np.nan
    sharpe = (excess_daily.mean() / r.std(ddof=1) * math.sqrt(periods_per_year)) if r.std(ddof=1) > 0 else np.nan
    sortino = (excess_daily.mean() * periods_per_year / downside) if downside and downside > 0 else np.nan
    max_drawdown = float(drawdown.min()) if not drawdown.empty else np.nan
    calmar = annual_return / abs(max_drawdown) if max_drawdown and max_drawdown < 0 else np.nan

    trade_returns = trades.get("trade_return", pd.Series(dtype=float)).dropna()
    gains = trade_returns[trade_returns > 0]
    losses = trade_returns[trade_returns < 0]
    profit_factor = gains.sum() / abs(losses.sum()) if not losses.empty and losses.sum() != 0 else np.nan
    payoff = gains.mean() / abs(losses.mean()) if not gains.empty and not losses.empty and losses.mean() != 0 else np.nan
    annual_turnover = returns_frame["turnover"].mean() * periods_per_year
    years = r.groupby(r.index.year).apply(lambda values: (1 + values).prod() - 1)

    return {
        "observation_days": int(len(r)),
        "trade_count": int(len(trade_returns)),
        "total_return": total_return,
        "gross_annualized_return": float(gross_annual_return),
        "net_annualized_return": float(annual_return),
        "annualized_return": float(annual_return),
        "equal_weight_benchmark_return": float(benchmark_return),
        "spy_benchmark_return": float(spy_return),
        "excess_annualized_return": float(annual_return - benchmark_return),
        "benchmark_excess_return": float(annual_return - benchmark_return),
        "median_horizon_return": float(rolling_horizon.median()) if not rolling_horizon.empty else np.nan,
        "probability_of_loss_at_horizon": float((rolling_horizon < 0).mean()) if not rolling_horizon.empty else np.nan,
        "annualized_volatility": float(volatility),
        "downside_deviation": float(downside),
        "max_drawdown": max_drawdown,
        "average_drawdown": float(drawdown[drawdown < 0].mean()) if (drawdown < 0).any() else 0.0,
        "expected_shortfall_95": float(expected_shortfall) if pd.notna(expected_shortfall) else np.nan,
        "max_recovery_days": int(max_recovery_days),
        "average_recovery_days": float(avg_recovery_days),
        "sharpe_ratio": float(sharpe) if pd.notna(sharpe) else np.nan,
        "sortino_ratio": float(sortino) if pd.notna(sortino) else np.nan,
        "calmar_ratio": float(calmar) if pd.notna(calmar) else np.nan,
        "win_rate": float((trade_returns > 0).mean()) if not trade_returns.empty else np.nan,
        "average_gain": float(gains.mean()) if not gains.empty else np.nan,
        "average_loss": float(losses.mean()) if not losses.empty else np.nan,
        "payoff_ratio": float(payoff) if pd.notna(payoff) else np.nan,
        "profit_factor": float(profit_factor) if pd.notna(profit_factor) else np.nan,
        "turnover": float(returns_frame["turnover"].mean()),
        "annual_turnover": float(annual_turnover),
        "positive_year_ratio": float((years > 0).mean()) if not years.empty else np.nan,
        "total_transaction_cost": float(returns_frame["transaction_cost"].sum()),
    }


def split_period_metrics(returns_frame: pd.DataFrame, train_fraction: float, validation_fraction: float, periods_per_year: float = TRADING_DAYS) -> dict[str, Any]:
    ordered = returns_frame.sort_values("date").reset_index(drop=True)
    n = len(ordered)
    train_end = int(n * train_fraction)
    validation_end = int(n * (train_fraction + validation_fraction))
    partitions = {
        "train": ordered.iloc[:train_end],
        "validation": ordered.iloc[train_end:validation_end],
        "test": ordered.iloc[validation_end:],
    }
    output: dict[str, Any] = {}
    for name, frame in partitions.items():
        series = frame["net_return"] if not frame.empty else pd.Series(dtype=float)
        output[f"{name}_annualized_return"] = _cagr(series, periods_per_year) if not series.empty else np.nan
        output[f"{name}_sharpe"] = (
            series.mean() / series.std(ddof=1) * math.sqrt(periods_per_year)
            if len(series) > 1 and series.std(ddof=1) > 0
            else np.nan
        )
    train_return = output["train_annualized_return"]
    test_return = output["test_annualized_return"]
    if pd.notna(train_return) and train_return > 0 and pd.notna(test_return):
        output["oos_return_retention"] = float(np.clip(test_return / train_return, -1, 2))
    else:
        output["oos_return_retention"] = 0.0
    return output
