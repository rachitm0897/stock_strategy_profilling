from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from strategy_lab.models import StrategyDefinition
from strategy_lab.strategies.rules import composite_score, score_cross_section


FREQUENCY_TO_DAYS = {
    "intraday": 1,
    "daily": 1,
    "weekly": 5,
    "monthly": 21,
    "quarterly": 63,
    "semiannual": 126,
    "annual": 252,
    "yearly": 252,
    "event-driven": 21,
}


def infer_rebalance_days(text: str | None, bucket: str | None = None) -> int:
    normalized = (text or "").lower()
    matches = [days for key, days in FREQUENCY_TO_DAYS.items() if key in normalized]
    if matches:
        return min(matches)
    return {"Now": 5, "Hurry": 21, "Fast": 21, "Build": 63, "Grow": 126, "Compound": 252}.get(bucket or "", 21)


def select_rebalance_dates(dates: pd.DatetimeIndex, interval_periods: int, frequency_text: str | None) -> pd.DatetimeIndex:
    normalized = (frequency_text or "").lower()
    series = pd.Series(dates, index=dates)
    if "monthly" in normalized:
        return pd.DatetimeIndex(series.groupby(dates.to_period("M")).max().values)
    if "quarter" in normalized:
        return pd.DatetimeIndex(series.groupby(dates.to_period("Q")).max().values)
    if "semi" in normalized:
        half = dates.year.astype(str) + "-" + np.where(dates.month <= 6, "H1", "H2")
        return pd.DatetimeIndex(series.groupby(half).max().values)
    if "annual" in normalized or "yearly" in normalized:
        return pd.DatetimeIndex(series.groupby(dates.year).max().values)
    return dates[:: max(1, interval_periods)]


@dataclass
class EngineOutput:
    returns: pd.DataFrame
    weights: pd.DataFrame
    trades: pd.DataFrame
    signal_scores: pd.DataFrame
    rebalance_dates: list[pd.Timestamp]
    diagnostics: dict[str, Any]


class CrossSectionalBacktester:
    def __init__(
        self,
        panel: pd.DataFrame,
        *,
        top_n: int = 10,
        short_n: int = 10,
        transaction_cost_bps_per_side: float = 10.0,
        minimum_cross_section_size: int = 10,
        long_short_gross_exposure: float = 1.0,
        periods_per_day: float = 1.0,
    ) -> None:
        required = {"date", "symbol", "close", "return_1d"}
        missing = required - set(panel.columns)
        if missing:
            raise ValueError(f"Feature panel is missing required columns: {sorted(missing)}")
        self.panel = panel.copy()
        self.panel["date"] = pd.to_datetime(self.panel["date"])
        self.panel = self.panel.sort_values(["date", "symbol"])
        self.top_n = top_n
        self.short_n = short_n
        self.cost_rate = transaction_cost_bps_per_side / 10_000.0
        self.minimum_cross_section_size = minimum_cross_section_size
        self.long_short_gross_exposure = long_short_gross_exposure
        self.periods_per_day = max(float(periods_per_day), 1.0)

    def _target_weights(
        self,
        date_frame: pd.DataFrame,
        strategy: StrategyDefinition,
        variant: str,
    ) -> tuple[dict[str, float], pd.DataFrame]:
        full = date_frame.dropna(subset=[factor.field for factor in strategy.ranking_factors]).copy()
        if len(full) < self.minimum_cross_section_size:
            return {}, pd.DataFrame()
        full["strategy_score"] = composite_score(full, strategy.ranking_factors)
        ranked_long = score_cross_section(full, strategy)
        if ranked_long.empty:
            return {}, full[["date", "symbol", "strategy_score"]]

        long_symbols = ranked_long.head(min(self.top_n, len(ranked_long)))["symbol"].tolist()
        weights: dict[str, float] = {}
        if variant == "long_only":
            allocation = 1.0 / len(long_symbols)
            weights.update({symbol: allocation for symbol in long_symbols})
        elif variant == "long_short":
            short_candidates = full.loc[~full["symbol"].isin(long_symbols)].sort_values("strategy_score")
            short_symbols = short_candidates.head(min(self.short_n, len(short_candidates)))["symbol"].tolist()
            if not short_symbols:
                return {}, full[["date", "symbol", "strategy_score"]]
            half_gross = self.long_short_gross_exposure / 2.0
            weights.update({symbol: half_gross / len(long_symbols) for symbol in long_symbols})
            weights.update({symbol: -half_gross / len(short_symbols) for symbol in short_symbols})
        else:
            raise ValueError(f"Unknown portfolio variant: {variant}")
        return weights, full[["date", "symbol", "strategy_score"]]

    def run(self, strategy: StrategyDefinition, variant: str) -> EngineOutput:
        feature_fields = {rule.field for rule in strategy.screening_rules} | {factor.field for factor in strategy.ranking_factors}
        missing = sorted(feature_fields - set(self.panel.columns))
        if missing:
            raise KeyError(f"Missing strategy fields: {missing}")
        universe_panel = self.panel[self.panel["symbol"] != "SPY"].copy()
        dates = pd.DatetimeIndex(sorted(universe_panel["date"].dropna().unique()))
        rebalance_days = infer_rebalance_days(strategy.rebalance_frequency or strategy.trading_frequency, strategy.horizon_bucket)
        rebalance_dates = select_rebalance_dates(dates, int(max(1, round(rebalance_days * self.periods_per_day))), strategy.rebalance_frequency or strategy.trading_frequency)
        symbols = sorted(universe_panel["symbol"].unique())
        target = pd.DataFrame(index=rebalance_dates, columns=symbols, data=np.nan, dtype=float)
        signal_frames: list[pd.DataFrame] = []
        skipped = 0

        for rebalance_date in rebalance_dates:
            cross_section = universe_panel[universe_panel["date"] == rebalance_date]
            weights, scores = self._target_weights(cross_section, strategy, variant)
            if scores.empty:
                skipped += 1
            else:
                signal_frames.append(scores)
            target.loc[rebalance_date, :] = 0.0
            for symbol, weight in weights.items():
                target.loc[rebalance_date, symbol] = weight

        daily_weights = target.reindex(dates).ffill().shift(1).fillna(0.0)
        return_matrix = universe_panel.pivot(index="date", columns="symbol", values="return_1d").reindex(dates).fillna(0.0)
        gross_return = (daily_weights * return_matrix).sum(axis=1)
        turnover = daily_weights.diff().abs().sum(axis=1).fillna(daily_weights.abs().sum(axis=1))
        costs = turnover * self.cost_rate
        net_return = gross_return - costs

        benchmark_equal = return_matrix.mean(axis=1)
        spy = self.panel[self.panel["symbol"] == "SPY"].set_index("date")["return_1d"].reindex(dates).fillna(0.0)
        returns = pd.DataFrame(
            {
                "date": dates,
                "gross_return": gross_return.values,
                "transaction_cost": costs.values,
                "net_return": net_return.values,
                "turnover": turnover.values,
                "equal_weight_benchmark": benchmark_equal.values,
                "spy_return": spy.values,
            }
        )
        returns["equity"] = (1 + returns["net_return"]).cumprod()
        returns["gross_equity"] = (1 + returns["gross_return"]).cumprod()
        returns["equal_weight_equity"] = (1 + returns["equal_weight_benchmark"]).cumprod()
        returns["spy_equity"] = (1 + returns["spy_return"]).cumprod()
        trades = self._extract_trades(daily_weights, universe_panel, self.periods_per_day)
        signal_scores = pd.concat(signal_frames, ignore_index=True) if signal_frames else pd.DataFrame(columns=["date", "symbol", "strategy_score"])
        return EngineOutput(
            returns=returns,
            weights=daily_weights.reset_index(names="date"),
            trades=trades,
            signal_scores=signal_scores,
            rebalance_dates=[pd.Timestamp(d) for d in rebalance_dates],
            diagnostics={
                "rebalance_interval_days_requested": rebalance_days,
                "rebalance_count": len(rebalance_dates),
                "skipped_rebalances": skipped,
                "minimum_cross_section_size": self.minimum_cross_section_size,
            },
        )

    @staticmethod
    def _extract_trades(weights: pd.DataFrame, panel: pd.DataFrame, periods_per_day: float = 1.0) -> pd.DataFrame:
        prices = panel.pivot(index="date", columns="symbol", values="close").reindex(weights.index)
        rows: list[dict[str, Any]] = []
        for symbol in weights.columns:
            series = weights[symbol].fillna(0.0)
            active = series.ne(0)
            sign = np.sign(series)
            start_mask = active & (~active.shift(1, fill_value=False) | sign.ne(sign.shift(1)))
            start_dates = list(series.index[start_mask])
            for entry_date in start_dates:
                entry_loc = series.index.get_loc(entry_date)
                entry_sign = np.sign(series.iloc[entry_loc])
                exit_loc = entry_loc + 1
                while exit_loc < len(series):
                    if series.iloc[exit_loc] == 0 or np.sign(series.iloc[exit_loc]) != entry_sign:
                        break
                    exit_loc += 1
                exit_loc = min(exit_loc, len(series) - 1)
                exit_date = series.index[exit_loc]
                entry_price = prices.at[entry_date, symbol] if symbol in prices.columns else np.nan
                exit_price = prices.at[exit_date, symbol] if symbol in prices.columns else np.nan
                trade_return = entry_sign * (exit_price / entry_price - 1) if entry_price and np.isfinite(entry_price) and np.isfinite(exit_price) else np.nan
                rows.append(
                    {
                        "symbol": symbol,
                        "side": "LONG" if entry_sign > 0 else "SHORT",
                        "entry_date": entry_date,
                        "exit_date": exit_date,
                        "holding_periods": max(1, exit_loc - entry_loc),
                        "holding_days": max(0.25, (exit_loc - entry_loc) / periods_per_day),
                        "entry_price": entry_price,
                        "exit_price": exit_price,
                        "trade_return": trade_return,
                    }
                )
        return pd.DataFrame(rows)
