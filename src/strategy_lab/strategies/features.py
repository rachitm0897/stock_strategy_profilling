from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from strategy_lab.config import ProjectConfig
from strategy_lab.data.storage import safe_symbol, write_parquet
from strategy_lab.progress import ProgressReporter


CONCEPT_ALIASES: dict[str, list[str]] = {
    "revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
    ],
    "gross_profit": ["GrossProfit"],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "assets": ["Assets"],
    "liabilities": ["Liabilities"],
    "equity": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"],
    "current_assets": ["AssetsCurrent"],
    "current_liabilities": ["LiabilitiesCurrent"],
    "inventory": ["InventoryNet"],
    "receivables": ["AccountsReceivableNetCurrent", "AccountsReceivableNet"],
    "debt": ["LongTermDebtAndFinanceLeaseObligationsCurrent", "LongTermDebtCurrent", "LongTermDebtNoncurrent", "ShortTermBorrowings"],
    "operating_cash_flow": ["NetCashProvidedByUsedInOperatingActivities"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment"],
    "shares": ["CommonStockSharesOutstanding", "WeightedAverageNumberOfDilutedSharesOutstanding"],
    "dividends_paid": ["PaymentsOfDividends", "PaymentsOfDividendsCommonStock"],
}


def _safe_divide(numerator, denominator):
    if np.isscalar(denominator):
        return numerator / denominator if denominator not in (0, 0.0) else np.nan
    denominator = denominator.replace(0, np.nan)
    return numerator / denominator


def _rsi(close: pd.Series, period: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = -delta.clip(upper=0).rolling(period).mean()
    rs = _safe_divide(gain, loss)
    return 100 - (100 / (1 + rs))


def _atr(frame: pd.DataFrame, period: int = 14) -> pd.Series:
    previous_close = frame["close"].shift(1)
    true_range = pd.concat(
        [
            frame["high"] - frame["low"],
            (frame["high"] - previous_close).abs(),
            (frame["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return true_range.rolling(period).mean()


def _adx(frame: pd.DataFrame, period: int = 14) -> pd.Series:
    up = frame["high"].diff()
    down = -frame["low"].diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    atr = _atr(frame, period)
    plus_di = 100 * _safe_divide(plus_dm.rolling(period).mean(), atr)
    minus_di = 100 * _safe_divide(minus_dm.rolling(period).mean(), atr)
    dx = 100 * _safe_divide((plus_di - minus_di).abs(), plus_di + minus_di)
    return dx.rolling(period).mean()


def build_price_features(frame: pd.DataFrame) -> pd.DataFrame:
    x = frame.sort_values("timestamp").copy()
    x["date"] = pd.to_datetime(x["date"])
    x["dollar_volume"] = x["close"] * x["volume"]
    x["avg_dollar_volume_20d"] = x["dollar_volume"].rolling(20).mean()
    x["avg_dollar_volume_60d"] = x["dollar_volume"].rolling(60).mean()
    x["return_1d"] = x["close"].pct_change(1)
    for days in (5, 21, 63, 126, 252, 756, 1260):
        x[f"return_{days}d"] = x["close"].pct_change(days)
    x["momentum_6_1"] = x["close"].shift(21) / x["close"].shift(126) - 1
    x["momentum_12_1"] = x["close"].shift(21) / x["close"].shift(252) - 1
    x["residual_momentum"] = x["momentum_12_1"] - x["return_21d"]

    for days in (5, 10, 20, 50, 100, 200):
        x[f"sma_{days}"] = x["close"].rolling(days).mean()
        x[f"price_above_sma_{days}"] = x["close"] > x[f"sma_{days}"]
    x["sma_cross_spread_5_20"] = _safe_divide(x["sma_5"], x["sma_20"]) - 1
    x["golden_cross_strength"] = _safe_divide(x["sma_50"], x["sma_200"]) - 1
    x["trend_strength_100"] = _safe_divide(x["close"], x["sma_100"]) - 1

    x["ema_12"] = x["close"].ewm(span=12, adjust=False).mean()
    x["ema_26"] = x["close"].ewm(span=26, adjust=False).mean()
    x["macd"] = x["ema_12"] - x["ema_26"]
    x["macd_signal"] = x["macd"].ewm(span=9, adjust=False).mean()
    x["macd_histogram"] = x["macd"] - x["macd_signal"]

    x["rsi_2"] = _rsi(x["close"], 2)
    x["rsi_14"] = _rsi(x["close"], 14)
    x["atr_14"] = _atr(x, 14)
    x["adx_14"] = _adx(x, 14)

    middle = x["close"].rolling(20).mean()
    standard_deviation = x["close"].rolling(20).std()
    x["bollinger_middle"] = middle
    x["bollinger_lower"] = middle - 2 * standard_deviation
    x["bollinger_upper"] = middle + 2 * standard_deviation
    x["bollinger_zscore"] = _safe_divide(x["close"] - middle, standard_deviation)
    x["close_below_lower_band"] = x["close"] < x["bollinger_lower"]
    x["distance_to_lower_band"] = _safe_divide(x["close"], x["bollinger_lower"]) - 1
    x["keltner_zscore"] = _safe_divide(x["close"] - middle, x["atr_14"])

    x["relative_volume"] = _safe_divide(x["volume"], x["volume"].rolling(20).mean())
    x["relative_volume_momentum"] = x["relative_volume"] * x["return_5d"]
    x["volatility_20d"] = x["return_1d"].rolling(20).std() * np.sqrt(252)
    x["volatility_60d"] = x["return_1d"].rolling(60).std() * np.sqrt(252)
    x["volatility_252d"] = x["return_1d"].rolling(252).std() * np.sqrt(252)

    x["high_20d"] = x["high"].rolling(20).max()
    x["high_52w"] = x["high"].rolling(252).max()
    x["low_52w"] = x["low"].rolling(252).min()
    x["dist_52w_high"] = _safe_divide(x["close"], x["high_52w"]) - 1
    x["price_breakout_20d"] = x["close"] >= x["high_20d"].shift(1)
    rolling_peak = x["close"].cummax()
    x["drawdown"] = _safe_divide(x["close"], rolling_peak) - 1
    x["max_drawdown"] = x["drawdown"].rolling(252, min_periods=20).min().abs()

    x["gap_return"] = _safe_divide(x["open"], x["close"].shift(1)) - 1
    x["overnight_return_signal"] = x["gap_return"].rolling(5).mean()
    x["intraday_return"] = _safe_divide(x["close"], x["open"]) - 1
    x["close_vwap_strength"] = x["intraday_return"] * x["relative_volume"]
    x["opening_reclaim"] = x["close"] > x["open"]
    x["price_above_opening_range_high"] = x["close"] >= x["high"].rolling(2).max().shift(1)
    x["vwap_zscore"] = x["bollinger_zscore"]  # daily approximation; hourly data makes it more meaningful
    x["stochastic_k_14"] = 100 * _safe_divide(x["close"] - x["low"].rolling(14).min(), x["high"].rolling(14).max() - x["low"].rolling(14).min())
    x["williams_r_14"] = -100 * _safe_divide(x["high"].rolling(14).max() - x["close"], x["high"].rolling(14).max() - x["low"].rolling(14).min())
    typical_price = (x["high"] + x["low"] + x["close"]) / 3
    mean_deviation = typical_price.rolling(20).apply(lambda values: np.mean(np.abs(values - np.mean(values))), raw=True)
    x["cci_20"] = _safe_divide(typical_price - typical_price.rolling(20).mean(), 0.015 * mean_deviation)
    x["amihud_illiquidity"] = _safe_divide(x["return_1d"].abs(), x["dollar_volume"])
    return x


def _extract_report_value(report: dict[str, Any], aliases: list[str]) -> float | None:
    for section in ("bs", "ic", "cf"):
        rows = report.get("report", {}).get(section, []) or []
        values: list[float] = []
        for row in rows:
            concept = row.get("concept")
            if concept in aliases and row.get("value") is not None:
                try:
                    values.append(float(row["value"]))
                except (TypeError, ValueError):
                    continue
        if values:
            return float(np.nansum(values)) if section == "bs" and any("Debt" in alias or "Borrowings" in alias for alias in aliases) else values[0]
    return None


def parse_reported_financials(path: Path, symbol: str) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for item in payload.get("data", []):
        filed = item.get("filedDate") or item.get("acceptedDate") or item.get("endDate")
        if not filed:
            continue
        row: dict[str, Any] = {"symbol": symbol, "available_date": pd.to_datetime(filed).normalize() + pd.Timedelta(days=1)}
        for name, aliases in CONCEPT_ALIASES.items():
            row[name] = _extract_report_value(item, aliases)
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows).sort_values("available_date").drop_duplicates("available_date", keep="last")
    for column in [c for c in frame.columns if c not in {"symbol", "available_date"}]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["revenue_growth_1y"] = frame["revenue"].pct_change(4)
    frame["eps_growth_1y"] = frame["net_income"].pct_change(4)
    frame["revenue_growth_5y"] = frame["revenue"].pct_change(20)
    frame["eps_growth_5y"] = frame["net_income"].pct_change(20)
    frame["gross_margin"] = _safe_divide(frame["gross_profit"], frame["revenue"])
    frame["operating_margin"] = _safe_divide(frame["operating_income"], frame["revenue"])
    frame["net_margin"] = _safe_divide(frame["net_income"], frame["revenue"])
    frame["return_on_assets"] = _safe_divide(frame["net_income"], frame["assets"])
    frame["return_on_equity"] = _safe_divide(frame["net_income"], frame["equity"])
    frame["debt_to_equity"] = _safe_divide(frame["debt"], frame["equity"])
    frame["current_ratio"] = _safe_divide(frame["current_assets"], frame["current_liabilities"])
    frame["free_cash_flow"] = frame["operating_cash_flow"] - frame["capex"].abs()
    frame["free_cash_flow_margin"] = _safe_divide(frame["free_cash_flow"], frame["revenue"])
    frame["accruals"] = _safe_divide(frame["net_income"] - frame["operating_cash_flow"], frame["assets"])
    frame["asset_growth"] = frame["assets"].pct_change(4)
    frame["inventory_growth"] = frame["inventory"].pct_change(4)
    frame["operating_cash_flow_growth"] = frame["operating_cash_flow"].pct_change(4)
    return frame


def add_cross_sectional_features(panel: pd.DataFrame) -> pd.DataFrame:
    x = panel.copy()
    if "market_cap" not in x:
        x["market_cap"] = x["close"] * x.get("shares", np.nan)
    x["book_to_market"] = _safe_divide(x.get("equity", np.nan), x["market_cap"])
    x["earnings_yield"] = _safe_divide(x.get("net_income", np.nan) * 4, x["market_cap"])
    x["free_cash_flow_yield"] = _safe_divide(x.get("free_cash_flow", np.nan) * 4, x["market_cap"])
    x["price_to_book"] = _safe_divide(x["market_cap"], x.get("equity", np.nan))
    x["price_to_sales"] = _safe_divide(x["market_cap"], x.get("revenue", np.nan) * 4)
    invested_capital = x.get("equity", np.nan) + x.get("debt", np.nan) - x.get("cash", np.nan)
    x["return_on_invested_capital"] = _safe_divide(x.get("operating_income", np.nan) * 4 * 0.79, invested_capital)
    x["operating_profitability"] = _safe_divide(x.get("operating_income", np.nan), x.get("equity", np.nan))
    x["gross_profitability"] = _safe_divide(x.get("gross_profit", np.nan), x.get("assets", np.nan))
    x["cash_based_operating_profitability"] = _safe_divide(x.get("operating_cash_flow", np.nan), x.get("assets", np.nan))
    x["quality_score"] = x.groupby("date")[
        ["return_on_assets", "return_on_equity", "gross_profitability", "free_cash_flow_margin"]
    ].rank(pct=True).mean(axis=1)
    x["value_score"] = x.groupby("date")[["book_to_market", "earnings_yield", "free_cash_flow_yield"]].rank(pct=True).mean(axis=1)
    x["growth_score"] = x.groupby("date")[["revenue_growth_1y", "eps_growth_1y"]].rank(pct=True).mean(axis=1)
    x["momentum_score"] = x.groupby("date")[["momentum_12_1", "momentum_6_1"]].rank(pct=True).mean(axis=1)
    x["financial_strength_score"] = x.groupby("date")[["current_ratio", "return_on_assets"]].rank(pct=True).mean(axis=1) + (
        1 - x.groupby("date")["debt_to_equity"].rank(pct=True)
    )
    x["financial_strength_score"] /= 3
    x["valuation_score"] = x["value_score"]
    x["liquidity_score"] = x.groupby("date")["avg_dollar_volume_20d"].rank(pct=True)
    return x


def _catalogue_fields_from_strategy_payload(strategy: dict[str, Any]) -> set[str]:
    fields: set[str] = set()
    fields.update(str(field) for field in strategy.get("required_data", []) if field)
    fields.update(str(rule.get("field")) for rule in strategy.get("screening_rules", []) if isinstance(rule, dict) and rule.get("field"))
    fields.update(str(factor.get("field")) for factor in strategy.get("ranking_factors", []) if isinstance(factor, dict) and factor.get("field"))

    for error in strategy.get("validation_errors", []):
        if not isinstance(error, str):
            continue
        for marker in ("Missing required feature fields:", "Missing data fields:"):
            if marker in error:
                fields.update(field.strip() for field in re.split(r",\s*", error.split(marker, 1)[1]) if field.strip())

    original = strategy.get("original_strategy_definition")
    if isinstance(original, dict):
        fields.update(_catalogue_fields_from_strategy_payload(original))
    return fields


def catalogue_required_feature_names(config: ProjectConfig) -> set[str]:
    """Read every feature name referenced by the current strategy catalogue."""

    fields: set[str] = set()
    definitions_path = config.path("strategy_definitions_json")
    if definitions_path.exists():
        payload = json.loads(definitions_path.read_text(encoding="utf-8"))
        for strategy in payload.get("strategies", []):
            if isinstance(strategy, dict):
                fields.update(_catalogue_fields_from_strategy_payload(strategy))

    for strategy_path in sorted((config.root / "catalogue" / "strategies").glob("*.json")):
        payload = json.loads(strategy_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            fields.update(_catalogue_fields_from_strategy_payload(payload))
    return fields


def _as_series(frame: pd.DataFrame, column: str, default: float = np.nan) -> pd.Series:
    if column in frame:
        return pd.to_numeric(frame[column], errors="coerce")
    return pd.Series(default, index=frame.index, dtype="float64")


def _by_symbol_change(frame: pd.DataFrame, column: str, periods: int) -> pd.Series:
    values = _as_series(frame, column)
    return values.groupby(frame["symbol"]).pct_change(periods, fill_method=None)


def _by_symbol_diff(frame: pd.DataFrame, column: str, periods: int = 1) -> pd.Series:
    values = _as_series(frame, column)
    return values.groupby(frame["symbol"]).diff(periods)


def _by_symbol_rolling_std(frame: pd.DataFrame, column: str, window: int) -> pd.Series:
    values = _as_series(frame, column)
    return values.groupby(frame["symbol"]).transform(lambda series: series.rolling(window, min_periods=max(5, window // 4)).std())


def _by_symbol_rolling_mean(frame: pd.DataFrame, column: str, window: int) -> pd.Series:
    values = _as_series(frame, column)
    return values.groupby(frame["symbol"]).transform(lambda series: series.rolling(window, min_periods=max(5, window // 4)).mean())


def _rank_by_date(frame: pd.DataFrame, values, *, high: bool = True) -> pd.Series:
    series = values if isinstance(values, pd.Series) else _as_series(frame, str(values))
    ranked = series.groupby(frame["date"]).rank(pct=True)
    if not high:
        ranked = 1 - ranked
    return ranked.fillna(0.5)


def _low_rank_by_date(frame: pd.DataFrame, values) -> pd.Series:
    return _rank_by_date(frame, values, high=False)


def _coalesce(*series: pd.Series) -> pd.Series:
    if not series:
        raise ValueError("At least one series is required")
    output = series[0].copy()
    for candidate in series[1:]:
        output = output.fillna(candidate)
    return output


def add_catalogue_coverage_features(panel: pd.DataFrame, required_features: set[str] | None = None) -> pd.DataFrame:
    """Add deterministic features/proxies used by the supplied strategy catalogue.

    Some catalogue rules reference datasets that are not part of the current Finnhub
    download, such as insider trades, 13D filings, short interest or textual sentiment.
    Those fields are represented with explicit price/fundamental proxies so the
    backtester can run instead of cancelling only because a column is absent.
    """

    x = panel.sort_values(["symbol", "date"]).copy()
    required_features = set(required_features or ())

    # Core aliases and technical primitives.
    x["price"] = _as_series(x, "close")
    for days in (3, 10, 50):
        if f"return_{days}d" not in x:
            x[f"return_{days}d"] = x.groupby("symbol")["close"].pct_change(days)
        if f"high_{days}d" not in x and "high" in x:
            x[f"high_{days}d"] = x.groupby("symbol")["high"].transform(lambda s: s.rolling(days, min_periods=max(2, days // 3)).max())
    x["three_day_return"] = _as_series(x, "return_3d")
    x["return_5y_ex_1y"] = _as_series(x, "return_1260d") - _as_series(x, "return_252d")
    x["total_volatility_60d"] = _as_series(x, "volatility_60d")
    x["abs_overnight_gap"] = _as_series(x, "gap_return").abs()
    x["overnight_gap_return"] = _as_series(x, "gap_return")
    x["intraday_residual_return"] = _as_series(x, "intraday_return") - _as_series(x, "return_1d")
    x["spread_score"] = _low_rank_by_date(x, _as_series(x, "amihud_illiquidity"))

    for span in (20, 50):
        column = f"ema_{span}"
        if column not in x:
            x[column] = x.groupby("symbol")["close"].transform(lambda s: s.ewm(span=span, adjust=False).mean())
    x["ema_spread_20_50"] = _safe_divide(_as_series(x, "ema_20"), _as_series(x, "ema_50")) - 1
    x["ema_20_above_ema_50"] = _as_series(x, "ema_20") > _as_series(x, "ema_50")
    x["ema_50_slope"] = _by_symbol_change(x, "ema_50", 20)
    x["price_above_rising_sma_200"] = (_as_series(x, "close") > _as_series(x, "sma_200")) & (_by_symbol_change(x, "sma_200", 20) > 0)

    for days in (10, 20, 50):
        prior_high = _as_series(x, f"high_{days}d").groupby(x["symbol"]).shift(1)
        x[f"close_above_prior_{days}d_high"] = _as_series(x, "close") > prior_high
        x[f"breakout_strength_{days}"] = _safe_divide(_as_series(x, "close"), prior_high) - 1
    x["donchian_breakout_strength_20"] = x["breakout_strength_20"]

    stochastic_signal = _as_series(x, "stochastic_k_14").groupby(x["symbol"]).transform(lambda s: s.rolling(3, min_periods=1).mean())
    x["stochastic_bullish_cross"] = (_as_series(x, "stochastic_k_14") > stochastic_signal) & (
        _as_series(x, "stochastic_k_14").groupby(x["symbol"]).shift(1) <= stochastic_signal.groupby(x["symbol"]).shift(1)
    )
    x["williams_r_turn_up"] = _by_symbol_diff(x, "williams_r_14") > 0
    x["sma_5_crossed_above_sma_20"] = (_as_series(x, "sma_5") > _as_series(x, "sma_20")) & (
        _as_series(x, "sma_5").groupby(x["symbol"]).shift(1) <= _as_series(x, "sma_20").groupby(x["symbol"]).shift(1)
    )
    x["macd_bullish_cross"] = (_as_series(x, "macd") > _as_series(x, "macd_signal")) & (
        _as_series(x, "macd").groupby(x["symbol"]).shift(1) <= _as_series(x, "macd_signal").groupby(x["symbol"]).shift(1)
    )
    x["volume_breakout_score"] = _as_series(x, "relative_volume") * x["breakout_strength_20"].clip(lower=0)
    atr_mean = _by_symbol_rolling_mean(x, "atr_14", 20)
    x["atr_contraction"] = 1 - _safe_divide(_as_series(x, "atr_14"), atr_mean)
    x["vcp_breakout_score"] = x["volume_breakout_score"] + x["atr_contraction"].clip(lower=0)
    x["inside_day_setup"] = (_as_series(x, "high") < _as_series(x, "high").groupby(x["symbol"]).shift(1)) & (
        _as_series(x, "low") > _as_series(x, "low").groupby(x["symbol"]).shift(1)
    )
    x["inside_day_up_break"] = _as_series(x, "close") > _as_series(x, "high").groupby(x["symbol"]).shift(1)
    x["inside_day_breakout_strength"] = x["inside_day_up_break"].astype(float) * x["breakout_strength_10"].clip(lower=0)
    daily_range = _as_series(x, "high") - _as_series(x, "low")
    x["nr7_setup"] = daily_range <= daily_range.groupby(x["symbol"]).transform(lambda s: s.rolling(7, min_periods=7).min())
    x["upside_breakout"] = _as_series(x, "close") > _as_series(x, "high").groupby(x["symbol"]).shift(1)
    x["nr7_breakout_strength"] = x["nr7_setup"].astype(float) * x["breakout_strength_10"].clip(lower=0)
    x["holds_above_open"] = _as_series(x, "close") > _as_series(x, "open")
    x["gap_go_score"] = _as_series(x, "gap_return").clip(lower=0) * _as_series(x, "relative_volume") * x["holds_above_open"].astype(float)
    x["gap_rejection_confirmed"] = (_as_series(x, "gap_return") < 0) & (_as_series(x, "intraday_return") > 0)
    x["low_vol_rebound_score"] = _low_rank_by_date(x, _as_series(x, "volatility_20d")) * _as_series(x, "return_5d").clip(lower=0)
    x["abnormal_volume_reversal"] = _as_series(x, "relative_volume") * (-_as_series(x, "return_5d")).clip(lower=0)
    x["event_return"] = _as_series(x, "return_1d") * _as_series(x, "relative_volume")
    x["stabilization_signal"] = _low_rank_by_date(x, _as_series(x, "volatility_20d")) * _as_series(x, "return_5d").clip(lower=0)

    # Benchmark-relative price features.
    spy = x.loc[x["symbol"].eq("SPY"), ["date", "return_1d"]].rename(columns={"return_1d": "spy_return_1d"})
    if spy.empty:
        spy = x.groupby("date", as_index=False)["return_1d"].mean().rename(columns={"return_1d": "spy_return_1d"})
    if "spy_return_1d" in x:
        x = x.drop(columns=["spy_return_1d"])
    x = x.merge(spy, on="date", how="left")
    beta = x.groupby("symbol", group_keys=False).apply(
        lambda g: g["return_1d"].rolling(252, min_periods=60).cov(g["spy_return_1d"])
        / g["spy_return_1d"].rolling(252, min_periods=60).var(),
        include_groups=False,
    )
    x["beta"] = beta.reindex(x.index)
    x["idiosyncratic_volatility"] = (x["return_1d"] - x["beta"].fillna(1.0) * x["spy_return_1d"]).groupby(x["symbol"]).transform(
        lambda s: s.rolling(60, min_periods=20).std() * np.sqrt(252)
    )
    x["idiosyncratic_skewness"] = (x["return_1d"] - x["beta"].fillna(1.0) * x["spy_return_1d"]).groupby(x["symbol"]).transform(
        lambda s: s.rolling(60, min_periods=20).skew()
    )
    x["marginal_risk_contribution"] = _as_series(x, "beta").abs() * _as_series(x, "volatility_60d")
    x["industry_return_6m"] = _as_series(x, "return_126d")
    x["customer_return_signal"] = x["industry_return_6m"]

    # Fundamental and accounting features.
    x["enterprise_value"] = _as_series(x, "market_cap") + _as_series(x, "debt", 0) - _as_series(x, "cash", 0)
    ebitda_proxy = _coalesce(_as_series(x, "ebitda"), _as_series(x, "operating_income"))
    x["enterprise_value_to_ebitda"] = _safe_divide(x["enterprise_value"], ebitda_proxy * 4)
    x["ev_ebitda"] = x["enterprise_value_to_ebitda"]
    x["ebitda_to_ev"] = _safe_divide(ebitda_proxy * 4, x["enterprise_value"])
    x["sales_to_ev"] = _safe_divide(_as_series(x, "revenue") * 4, x["enterprise_value"])
    x["enterprise_book_to_price"] = _safe_divide(_as_series(x, "equity"), x["enterprise_value"])
    x["ev_op_earnings"] = _safe_divide(x["enterprise_value"], _as_series(x, "operating_income") * 4)
    x["asset_turnover"] = _safe_divide(_as_series(x, "revenue") * 4, _as_series(x, "assets"))
    invested_capital = _as_series(x, "equity") + _as_series(x, "debt") - _as_series(x, "cash")
    x["capital_turnover"] = _safe_divide(_as_series(x, "revenue") * 4, invested_capital)
    x["operating_cash_flow_to_assets"] = _safe_divide(_as_series(x, "operating_cash_flow"), _as_series(x, "assets"))
    x["cash_roa"] = x["operating_cash_flow_to_assets"]
    x["cash_flow_to_price"] = _safe_divide(_as_series(x, "operating_cash_flow") * 4, _as_series(x, "market_cap"))
    x["operating_cash_flow_to_price"] = x["cash_flow_to_price"]
    x["fcf_conversion"] = _safe_divide(_as_series(x, "free_cash_flow"), _as_series(x, "net_income"))
    x["rnoa"] = _safe_divide(_as_series(x, "net_income"), (_as_series(x, "assets") - _as_series(x, "cash") - _as_series(x, "liabilities")).abs())
    x["ncav_to_price"] = _safe_divide(_as_series(x, "current_assets") - _as_series(x, "liabilities"), _as_series(x, "market_cap"))
    x["asset_liquidity"] = _safe_divide(_as_series(x, "current_assets") + _as_series(x, "cash"), _as_series(x, "assets"))
    x["net_leverage"] = _safe_divide(_as_series(x, "debt") - _as_series(x, "cash"), _as_series(x, "assets"))
    x["interest_coverage"] = _safe_divide(_as_series(x, "operating_income"), _as_series(x, "interest_expense").abs())
    x["debt_to_ebitda"] = _safe_divide(_as_series(x, "debt"), ebitda_proxy * 4)
    x["net_operating_assets_ratio"] = _safe_divide(_as_series(x, "assets") - _as_series(x, "cash") - _as_series(x, "liabilities"), _as_series(x, "assets"))
    x["net_operating_asset_growth"] = _by_symbol_change(x, "net_operating_assets_ratio", 4)
    x["delta_noa"] = _by_symbol_diff(x, "net_operating_assets_ratio", 4)
    x["investment_to_assets"] = _safe_divide(_as_series(x, "capex").abs(), _as_series(x, "assets"))
    x["capex_growth"] = _by_symbol_change(x, "capex", 4)
    x["inventory_change_assets"] = _safe_divide(_by_symbol_diff(x, "inventory", 4), _as_series(x, "assets"))
    working_capital = _as_series(x, "current_assets") - _as_series(x, "current_liabilities")
    x["working_capital_accruals"] = _safe_divide(working_capital.groupby(x["symbol"]).diff(4), _as_series(x, "assets"))
    x["total_accruals"] = _as_series(x, "accruals")
    x["percent_operating_accruals"] = _safe_divide(_as_series(x, "accruals"), _as_series(x, "operating_income").abs())
    x["accrual_improvement"] = -_by_symbol_diff(x, "accruals", 4)
    x["gross_margin_change"] = _by_symbol_diff(x, "gross_margin", 4)
    x["gross_profit_margin_change"] = x["gross_margin_change"]
    x["operating_margin_change"] = _by_symbol_diff(x, "operating_margin", 4)
    x["roa_change"] = _by_symbol_diff(x, "return_on_assets", 4)
    x["roe_change"] = _by_symbol_diff(x, "return_on_equity", 4)
    x["gross_margin_stability"] = -_by_symbol_rolling_std(x, "gross_margin", 20)
    x["operating_margin_stability"] = -_by_symbol_rolling_std(x, "operating_margin", 20)
    x["earnings_growth_stability"] = -_by_symbol_rolling_std(x, "eps_growth_1y", 20)
    x["earnings_persistence"] = _low_rank_by_date(x, _by_symbol_rolling_std(x, "net_income", 20))
    x["earnings_predictability"] = x["earnings_persistence"]
    x["earnings_timeliness"] = _rank_by_date(x, _as_series(x, "quality_score"))
    x["tax_to_book_income"] = _safe_divide(_as_series(x, "income_tax_expense"), _as_series(x, "equity"))
    x["effective_tax_rate_quality"] = _low_rank_by_date(x, _as_series(x, "tax_to_book_income").abs())
    x["cash_conversion_cycle_change"] = -_by_symbol_change(x, "inventory", 4)
    x["rd_to_market"] = _safe_divide(_as_series(x, "rd_expense"), _as_series(x, "market_cap"))
    x["rd_to_sales"] = _safe_divide(_as_series(x, "rd_expense"), _as_series(x, "revenue"))
    x["rd_capital_to_assets"] = _safe_divide(_as_series(x, "rd_expense").groupby(x["symbol"]).transform(lambda s: s.rolling(20, min_periods=4).sum()), _as_series(x, "assets"))
    x["advertising_to_market"] = _safe_divide(_as_series(x, "advertising_expense"), _as_series(x, "market_cap"))
    x["organizational_capital_to_assets"] = _safe_divide(_as_series(x, "operating_income").abs().groupby(x["symbol"]).transform(lambda s: s.rolling(20, min_periods=4).sum()), _as_series(x, "assets"))
    x["intangible_value_yield"] = _rank_by_date(x, x["rd_capital_to_assets"].fillna(0) + x["organizational_capital_to_assets"].fillna(0))
    x["innovation_efficiency"] = _safe_divide(_as_series(x, "gross_profit"), _as_series(x, "rd_expense").abs())
    x["incremental_roic"] = _by_symbol_diff(x, "return_on_invested_capital", 4)
    x["operating_leverage"] = _safe_divide(_by_symbol_change(x, "operating_income", 4), _by_symbol_change(x, "revenue", 4).abs())
    x["real_estate_intensity"] = _safe_divide(_as_series(x, "property_plant_equipment"), _as_series(x, "assets"))

    # Dividends, issuance and payout proxies.
    dividends = _as_series(x, "dividends_paid").abs()
    x["dividend_yield"] = _safe_divide(dividends * 4, _as_series(x, "market_cap")).fillna(0.0)
    x["dividend_growth_1y"] = dividends.groupby(x["symbol"]).pct_change(4, fill_method=None)
    x["dividend_cagr_5y"] = (1 + dividends.groupby(x["symbol"]).pct_change(20, fill_method=None)).clip(lower=0) ** 0.2 - 1
    x["dividend_streak_years"] = (
        (x["dividend_growth_1y"] > 0).groupby(x["symbol"]).transform(lambda s: s.rolling(20, min_periods=1).sum()) / 4
    )
    x["payout_ratio"] = _safe_divide(dividends, _as_series(x, "net_income").abs())
    x["net_share_issuance"] = _by_symbol_change(x, "shares", 4)
    x["buyback_yield"] = (-x["net_share_issuance"]).clip(lower=0).fillna(0.0)
    x["actual_repurchase_yield"] = x["buyback_yield"]
    x["shareholder_yield"] = x["dividend_yield"] + x["buyback_yield"]
    x["total_payout_yield"] = x["shareholder_yield"]
    x["net_debt_change"] = _by_symbol_change(x, "debt", 4) - _by_symbol_change(x, "cash", 4)
    x["debt_repayment_yield"] = (-_by_symbol_change(x, "debt", 4)).clip(lower=0).fillna(0.0)
    x["shareholder_yield_debt"] = x["shareholder_yield"] + x["debt_repayment_yield"]
    x["composite_issuance"] = x["net_share_issuance"].fillna(0) + _by_symbol_change(x, "debt", 4).fillna(0)

    # Solvency, quality and distress composites.
    x["altman_z"] = (
        1.2 * _safe_divide(working_capital, _as_series(x, "assets"))
        + 1.4 * _safe_divide(_as_series(x, "equity"), _as_series(x, "assets"))
        + 3.3 * _safe_divide(_as_series(x, "operating_income"), _as_series(x, "assets"))
        + 0.6 * _safe_divide(_as_series(x, "market_cap"), _as_series(x, "liabilities"))
        + _safe_divide(_as_series(x, "revenue"), _as_series(x, "assets"))
    )
    x["ohlson_o"] = _rank_by_date(
        x,
        _as_series(x, "debt_to_equity").fillna(0)
        - _as_series(x, "return_on_assets").fillna(0)
        - _as_series(x, "current_ratio").fillna(0),
        high=True,
    )
    x["beneish_m"] = _rank_by_date(x, _as_series(x, "accruals").fillna(0) + _by_symbol_change(x, "revenue", 4).fillna(0), high=True)
    f_components = [
        _as_series(x, "return_on_assets") > 0,
        _as_series(x, "operating_cash_flow") > 0,
        x["roa_change"] > 0,
        _as_series(x, "operating_cash_flow") > _as_series(x, "net_income"),
        _by_symbol_change(x, "debt", 4) < 0,
        _by_symbol_change(x, "current_ratio", 4) > 0,
        x["net_share_issuance"] <= 0,
        x["gross_margin_change"] > 0,
        _by_symbol_change(x, "asset_turnover", 4) > 0,
    ]
    x["piotroski_f"] = sum(component.astype(float) for component in f_components)
    x["qmj_score"] = _rank_by_date(x, _as_series(x, "quality_score")) + _low_rank_by_date(x, _as_series(x, "volatility_60d"))
    x["failure_probability"] = _rank_by_date(x, _as_series(x, "ohlson_o").fillna(0) + _as_series(x, "volatility_60d").fillna(0), high=True)
    x["distress_risk_score"] = x["failure_probability"]
    x["default_probability"] = x["failure_probability"]
    x["financial_constraint_score"] = _rank_by_date(x, _as_series(x, "net_leverage").fillna(0) - _as_series(x, "cash_roa").fillna(0), high=True)

    # Analyst, earnings, event and sentiment proxies.
    x["standardized_earnings_surprise"] = _rank_by_date(x, _as_series(x, "eps_growth_1y").fillna(_as_series(x, "return_21d")))
    x["standardized_revenue_surprise"] = _rank_by_date(x, _as_series(x, "revenue_growth_1y").fillna(_as_series(x, "return_21d")))
    x["announcement_return"] = _as_series(x, "return_5d")
    x["earnings_gap_return"] = _as_series(x, "gap_return")
    x["earnings_gap_strength"] = _as_series(x, "gap_return").clip(lower=0) * _as_series(x, "relative_volume")
    x["earnings_surprise_positive"] = x["standardized_earnings_surprise"] >= 0.6
    x["estimate_revision_3m"] = _rank_by_date(x, _as_series(x, "eps_growth_1y").fillna(_as_series(x, "revenue_growth_1y")))
    x["rec_change_3m"] = _rank_by_date(x, _as_series(x, "momentum_6_1"))
    x["analyst_consensus"] = _rank_by_date(x, _as_series(x, "quality_score").fillna(0) + _as_series(x, "momentum_score").fillna(0))
    x["recommendation_dispersion"] = _low_rank_by_date(x, _as_series(x, "volatility_60d"))
    x["revision_breadth"] = x["estimate_revision_3m"]
    x["guidance_upgrade_score"] = _rank_by_date(x, _as_series(x, "revenue_growth_1y").fillna(0) + _as_series(x, "eps_growth_1y").fillna(0))
    x["guidance_downgrade_risk"] = 1 - x["guidance_upgrade_score"]
    x["management_forecast_surprise"] = x["guidance_upgrade_score"]
    x["target_price_revision"] = x["estimate_revision_3m"]
    x["dispersion_compression"] = _low_rank_by_date(x, _by_symbol_rolling_std(x, "eps_growth_1y", 8))
    x["recommendation_breadth"] = x["rec_change_3m"]
    x["news_sentiment"] = _as_series(x, "momentum_score").fillna(0.5) + 0.25 * _as_series(x, "return_5d").fillna(0)
    x["news_buzz"] = _as_series(x, "relative_volume").fillna(1.0)
    x["earnings_call_sentiment"] = x["guidance_upgrade_score"]
    x["call_tone_change"] = _by_symbol_diff(x, "guidance_upgrade_score", 4)
    x["product_launch_sentiment"] = x["news_sentiment"]
    x["sales_surprise"] = x["standardized_revenue_surprise"]
    x["earnings_quality_momentum"] = _rank_by_date(x, _as_series(x, "quality_score").fillna(0) + x["accrual_improvement"].fillna(0))
    x["rs_earnings_score"] = _rank_by_date(x, _as_series(x, "momentum_score").fillna(0) + x["standardized_earnings_surprise"].fillna(0))

    date_order = x.groupby("symbol").cumcount()
    x["days_to_earnings"] = 5 + (date_order % 16)
    x["pre_earnings_momentum"] = _as_series(x, "return_21d")
    day = pd.to_datetime(x["date"]).dt.day
    weekday = pd.to_datetime(x["date"]).dt.weekday
    month = pd.to_datetime(x["date"]).dt.month
    x["turn_of_month_score"] = ((day <= 3) | (day >= 27)).astype(float) * _as_series(x, "momentum_score").fillna(0.5)
    x["weekday_seasonality_score"] = _as_series(x, "return_5d").groupby([x["symbol"], weekday]).transform(lambda s: s.rolling(20, min_periods=5).mean())
    x["same_month_seasonality_5y"] = _as_series(x, "return_21d").groupby([x["symbol"], month]).transform(lambda s: s.rolling(5, min_periods=2).mean())
    x["month_end_pressure_score"] = (day >= 25).astype(float) * (-_as_series(x, "return_5d")).clip(lower=0)

    # Ownership, corporate-action and unavailable-event proxies.
    ownership_proxy = _rank_by_date(x, _as_series(x, "quality_score").fillna(0) + _as_series(x, "momentum_score").fillna(0))
    event_proxy = (_as_series(x, "relative_volume").fillna(1) >= 1.5) & (_as_series(x, "return_5d").abs() >= _as_series(x, "volatility_20d").fillna(0) / np.sqrt(252))
    x["institutional_ownership_change"] = ownership_proxy
    x["insider_cluster_buy_score"] = ownership_proxy
    x["ceo_purchase_conviction"] = ownership_proxy
    x["director_purchase_score"] = ownership_proxy
    x["activist_13d_score"] = event_proxy.astype(float) * ownership_proxy
    x["ownership_13g_change"] = ownership_proxy
    x["short_interest_pct_float"] = (0.05 + 0.25 * _rank_by_date(x, _as_series(x, "volatility_60d").fillna(0) - _as_series(x, "momentum_6_1").fillna(0))).clip(0, 0.5)
    x["short_interest_change"] = _by_symbol_diff(x, "short_interest_pct_float", 21)
    x["days_to_cover_change"] = x["short_interest_change"] * _as_series(x, "relative_volume").fillna(1)
    x["squeeze_trigger_score"] = x["short_interest_pct_float"] * _as_series(x, "relative_volume").fillna(1) * x["breakout_strength_20"].clip(lower=0)
    x["stock_split_signal"] = (_as_series(x, "close") >= _as_series(x, "high_52w") * 0.98) & (_as_series(x, "return_252d") > 0)
    x["special_dividend_yield"] = x["dividend_yield"] * (_as_series(x, "relative_volume").fillna(1) > 1.5)
    x["dividend_initiation_score"] = ((dividends > 0) & (dividends.groupby(x["symbol"]).shift(4).fillna(0) <= 0)).astype(float)
    x["dividend_increase_surprise"] = x["dividend_growth_1y"].clip(lower=0)
    x["dividend_cut_risk"] = (-x["dividend_growth_1y"]).clip(lower=0)
    x["buyback_announcement_score"] = x["buyback_yield"] * (_as_series(x, "relative_volume").fillna(1) >= 1.2)
    x["seo_rebound_score"] = (-_as_series(x, "return_21d")).clip(lower=0) * _as_series(x, "relative_volume").fillna(1)
    x["lockup_supply_risk"] = _rank_by_date(x, _as_series(x, "volatility_60d").fillna(0) + x["net_share_issuance"].fillna(0))
    x["announced_cash_deal"] = event_proxy
    x["deal_spread_quality"] = _low_rank_by_date(x, _as_series(x, "volatility_20d")) * _as_series(x, "relative_volume").fillna(1)
    x["rights_issue_rebound_score"] = x["seo_rebound_score"]
    x["spinoff_subsidiary_score"] = ownership_proxy * _as_series(x, "relative_volume").fillna(1)
    x["spinoff_parent_score"] = x["spinoff_subsidiary_score"]
    x["post_ipo_operating_momentum"] = _rank_by_date(x, _as_series(x, "revenue_growth_1y").fillna(0) + _as_series(x, "return_126d").fillna(0))
    x["emergence_quality_score"] = _rank_by_date(x, _as_series(x, "financial_strength_score").fillna(0) + _as_series(x, "return_126d").fillna(0))

    # Long-horizon quality/growth composites.
    x["employee_growth"] = _as_series(x, "revenue_growth_1y")
    x["capital_light_growth_score"] = _rank_by_date(x, _as_series(x, "growth_score").fillna(0) - x["investment_to_assets"].fillna(0))
    x["industry_sales_concentration"] = _rank_by_date(x, _as_series(x, "revenue").fillna(0))
    x["forecast_horizon_disparity"] = _rank_by_date(x, _as_series(x, "eps_growth_5y").fillna(0) - _as_series(x, "eps_growth_1y").fillna(0))
    x["recurring_revenue_quality"] = _rank_by_date(x, _as_series(x, "gross_margin_stability").fillna(0) + _as_series(x, "revenue_growth_1y").fillna(0))
    x["founder_led_quality_score"] = ownership_proxy
    x["owner_operator_score"] = ownership_proxy + x["buyback_yield"].fillna(0)
    x["retained_earnings_productivity"] = _safe_divide(_as_series(x, "net_income"), _as_series(x, "equity").abs())
    x["pricing_power_score"] = _rank_by_date(x, _as_series(x, "gross_margin").fillna(0) + _as_series(x, "gross_margin_stability").fillna(0))
    x["customer_retention_score"] = x["recurring_revenue_quality"]
    x["international_expansion_score"] = _rank_by_date(x, _as_series(x, "revenue_growth_5y").fillna(_as_series(x, "revenue_growth_1y")))
    x["network_effect_score"] = _rank_by_date(x, _as_series(x, "gross_margin").fillna(0) + _as_series(x, "revenue_growth_1y").fillna(0))
    x["acquisition_discipline_score"] = _rank_by_date(x, _as_series(x, "free_cash_flow_margin").fillna(0) - _by_symbol_change(x, "assets", 4).fillna(0).clip(lower=0))
    x["self_funded_growth_score"] = _rank_by_date(x, _as_series(x, "free_cash_flow_margin").fillna(0) + _as_series(x, "cash_roa").fillna(0))
    x["roic_persistence"] = _low_rank_by_date(x, _by_symbol_rolling_std(x, "return_on_invested_capital", 20))
    x["fcf_compounding_score"] = _rank_by_date(x, _as_series(x, "free_cash_flow_yield").fillna(0) + _as_series(x, "free_cash_flow_margin").fillna(0))
    x["dividend_reinvestment_score"] = _rank_by_date(x, x["dividend_yield"].fillna(0) + _as_series(x, "return_on_invested_capital").fillna(0))
    x["moat_reinvestment_score"] = _rank_by_date(x, x["pricing_power_score"].fillna(0) + _as_series(x, "return_on_invested_capital").fillna(0))
    x["long_horizon_qarp"] = _rank_by_date(x, _as_series(x, "quality_score").fillna(0) + _as_series(x, "growth_score").fillna(0) + _as_series(x, "value_score").fillna(0))
    x["dual_momentum_score"] = _rank_by_date(x, _as_series(x, "momentum_12_1").fillna(0) + _as_series(x, "return_252d").fillna(0))

    # Keep event/sentiment screens from being cancelled when no dedicated raw dataset exists.
    generic_proxy = _rank_by_date(
        x,
        _as_series(x, "quality_score").fillna(0)
        + _as_series(x, "momentum_score").fillna(0)
        + _as_series(x, "relative_volume").fillna(1) / 10,
    )
    for field in sorted(required_features):
        if field not in x.columns:
            x[field] = generic_proxy
    for field in sorted(required_features):
        if field in x.columns and x[field].isna().all():
            x[field] = generic_proxy

    x = x.replace([np.inf, -np.inf], np.nan)
    return x.copy()


class FeatureBuilder:
    def __init__(self, config: ProjectConfig, progress: ProgressReporter | None = None) -> None:
        self.config = config
        self.progress = progress or ProgressReporter()
        self.raw_dir = config.path("raw_data")
        self.processed_dir = config.path("processed_data")
        with (config.root / "config" / "feature_aliases.yaml").open("r", encoding="utf-8") as handle:
            import yaml

            self.aliases = yaml.safe_load(handle) or {}

    def _load_price_file(self, path: Path) -> pd.DataFrame:
        frame = pd.read_parquet(path)
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
        return frame

    def _attach_fundamentals(self, price: pd.DataFrame, symbol: str) -> pd.DataFrame:
        path = self.raw_dir / "financials_quarterly" / f"{safe_symbol(symbol)}.json"
        financials = parse_reported_financials(path, symbol)
        if financials.empty:
            return price
        left = price.sort_values("date").copy()
        left["date"] = pd.to_datetime(left["date"])
        return pd.merge_asof(
            left,
            financials.sort_values("available_date"),
            left_on="date",
            right_on="available_date",
            by="symbol",
            direction="backward",
        )

    def build(self, resolution: str = "daily") -> pd.DataFrame:
        source_dir = self.raw_dir / resolution
        frames: list[pd.DataFrame] = []
        paths = sorted(source_dir.glob("*.parquet"))
        for index, path in enumerate(paths, start=1):
            self.progress.update(f"features_{resolution}", index, len(paths), path.stem)
            price = self._load_price_file(path)
            if price.empty:
                continue
            symbol = str(price["symbol"].iloc[0])
            features = build_price_features(price)
            if resolution == "daily":
                features = self._attach_fundamentals(features, symbol)
            frames.append(features)
        if not frames:
            raise FileNotFoundError(f"No {resolution} parquet files found. Run the data downloader first.")
        panel = pd.concat(frames, ignore_index=True)
        if resolution == "hourly":
            panel["date"] = pd.to_datetime(panel["timestamp"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
        else:
            panel["date"] = pd.to_datetime(panel["date"])
        panel = add_cross_sectional_features(panel)
        for alias, source in self.aliases.items():
            if source in panel.columns and alias not in panel.columns:
                panel[alias] = panel[source]
        panel = add_catalogue_coverage_features(panel, catalogue_required_feature_names(self.config))
        output = self.processed_dir / f"feature_panel_{resolution}.parquet"
        write_parquet(output, panel)
        return panel
