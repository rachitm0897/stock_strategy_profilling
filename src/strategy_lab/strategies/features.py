from __future__ import annotations

import json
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
        output = self.processed_dir / f"feature_panel_{resolution}.parquet"
        write_parquet(output, panel)
        return panel
