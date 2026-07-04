from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from strategy_lab.config import ProjectConfig, ensure_project_directories
from strategy_lab.data.finnhub import FinnhubClient, FinnhubError
from strategy_lab.data.storage import append_deduplicated_parquet, safe_symbol, write_json
from strategy_lab.progress import ProgressReporter


def _parse_date(value: str | None, fallback: date) -> date:
    return date.fromisoformat(value) if value else fallback


def _chunks(start: date, end: date, days: int):
    cursor = start
    while cursor <= end:
        chunk_end = min(end, cursor + timedelta(days=days - 1))
        yield cursor, chunk_end
        cursor = chunk_end + timedelta(days=1)


def _candles_to_frame(payload: dict[str, Any], symbol: str, resolution: str) -> pd.DataFrame:
    if not payload or payload.get("s") != "ok" or not payload.get("t"):
        return pd.DataFrame(columns=["timestamp", "date", "symbol", "open", "high", "low", "close", "volume", "resolution"])
    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(payload["t"], unit="s", utc=True),
            "open": payload["o"],
            "high": payload["h"],
            "low": payload["l"],
            "close": payload["c"],
            "volume": payload["v"],
        }
    )
    frame["date"] = frame["timestamp"].dt.tz_convert("America/New_York").dt.date
    frame["symbol"] = symbol
    frame["resolution"] = resolution
    return frame[["timestamp", "date", "symbol", "open", "high", "low", "close", "volume", "resolution"]]


class DataDownloader:
    def __init__(self, config: ProjectConfig, progress: ProgressReporter | None = None) -> None:
        self.config = config
        ensure_project_directories(config)
        md = config.get("market_data")
        self.client = FinnhubClient(
            min_interval_seconds=float(md["min_request_interval_seconds"]),
            timeout_seconds=int(md["request_timeout_seconds"]),
            max_retries=int(md["max_retries"]),
        )
        self.progress = progress or ProgressReporter()
        self.raw_dir = config.path("raw_data")
        self.report_rows: list[dict[str, Any]] = []

    def load_universe(self) -> list[dict[str, Any]]:
        payload = json.loads(self.config.path("universe").read_text(encoding="utf-8"))
        return payload["tickers"]

    def _record(self, symbol: str, dataset: str, status: str, rows: int = 0, message: str = "") -> None:
        self.report_rows.append(
            {
                "symbol": symbol,
                "dataset": dataset,
                "status": status,
                "rows": rows,
                "message": message,
                "updated_at": datetime.now(UTC).isoformat(),
            }
        )

    def _download_candles(self, symbol: str, resolution: str, start: date, end: date, chunk_days: int) -> None:
        frames: list[pd.DataFrame] = []
        for chunk_start, chunk_end in _chunks(start, end, chunk_days):
            payload = self.client.candles(
                symbol,
                resolution,
                int(datetime.combine(chunk_start, datetime.min.time(), tzinfo=UTC).timestamp()),
                int(datetime.combine(chunk_end + timedelta(days=1), datetime.min.time(), tzinfo=UTC).timestamp()) - 1,
            )
            frame = _candles_to_frame(payload, symbol, resolution)
            if not frame.empty:
                frames.append(frame)
        dataset = "daily" if resolution == "D" else "hourly"
        if not frames:
            self._record(symbol, dataset, "NO_DATA", 0, "Finnhub returned no candles")
            return
        combined = pd.concat(frames, ignore_index=True)
        path = self.raw_dir / dataset / f"{safe_symbol(symbol)}.parquet"
        stored = append_deduplicated_parquet(path, combined, ["timestamp", "symbol"])
        self._record(symbol, dataset, "OK", len(stored))

    def _download_json_dataset(self, symbol: str, name: str, callback: Callable[[], Any]) -> None:
        payload = callback()
        path = self.raw_dir / name / f"{safe_symbol(symbol)}.json"
        write_json(path, payload)
        rows = len(payload) if isinstance(payload, list) else len(payload.get("data", [])) if isinstance(payload, dict) else 1
        self._record(symbol, name, "OK", rows)

    def _download_symbol(self, item: dict[str, Any], now: date) -> None:
        symbol = item.get("ticker") or item.get("symbol")
        md = self.config.get("market_data")
        daily_start = _parse_date(md.get("daily_start"), date(2000, 1, 1))
        hourly_start = _parse_date(md.get("hourly_start"), date(2000, 1, 1))
        end = _parse_date(md.get("end"), now)
        tasks: list[tuple[str, Callable[[], None]]] = []

        if md.get("download_daily", True):
            tasks.append(("daily", lambda: self._download_candles(symbol, "D", daily_start, end, int(md["daily_chunk_days"]))))
        if md.get("download_hourly_for_now", True):
            tasks.append(("hourly", lambda: self._download_candles(symbol, "60", hourly_start, end, int(md["hourly_chunk_days"]))))
        if md.get("download_profiles", True):
            tasks.append(("profiles", lambda: self._download_json_dataset(symbol, "profiles", lambda: self.client.profile(symbol))))
        if md.get("download_basic_financials", True):
            tasks.append(("basic_financials", lambda: self._download_json_dataset(symbol, "basic_financials", lambda: self.client.basic_financials(symbol))))
        if md.get("download_reported_financials", True):
            tasks.extend(
                [
                    ("financials_quarterly", lambda: self._download_json_dataset(symbol, "financials_quarterly", lambda: self.client.reported_financials(symbol, "quarterly"))),
                    ("financials_annual", lambda: self._download_json_dataset(symbol, "financials_annual", lambda: self.client.reported_financials(symbol, "annual"))),
                ]
            )
        if md.get("download_earnings", True):
            tasks.append(("earnings", lambda: self._download_json_dataset(symbol, "earnings", lambda: self.client.earnings(symbol))))
        if md.get("download_recommendations", True):
            tasks.append(("recommendations", lambda: self._download_json_dataset(symbol, "recommendations", lambda: self.client.recommendations(symbol))))
        if md.get("download_estimates", True):
            tasks.extend(
                [
                    ("eps_estimates", lambda: self._download_json_dataset(symbol, "eps_estimates", lambda: self.client.eps_estimates(symbol))),
                    ("revenue_estimates", lambda: self._download_json_dataset(symbol, "revenue_estimates", lambda: self.client.revenue_estimates(symbol))),
                ]
            )
        if md.get("download_dividends", True):
            tasks.append(("dividends", lambda: self._download_json_dataset(symbol, "dividends", lambda: self.client.dividends(symbol, daily_start.isoformat(), end.isoformat()))))
        if md.get("download_splits", True):
            tasks.append(("splits", lambda: self._download_json_dataset(symbol, "splits", lambda: self.client.splits(symbol, daily_start.isoformat(), end.isoformat()))))
        if md.get("download_company_news", False):
            news_start = max(daily_start, end - timedelta(days=int(md.get("news_lookback_days", 365))))
            tasks.append(("company_news", lambda: self._download_json_dataset(symbol, "company_news", lambda: self.client.company_news(symbol, news_start.isoformat(), end.isoformat()))))

        for name, task in tasks:
            try:
                task()
            except Exception as exc:  # keep the remaining datasets moving
                self._record(symbol, name, "ERROR", 0, str(exc))

    def run(self) -> pd.DataFrame:
        items = self.load_universe()
        benchmark_symbols = self.config.get("market_data", "benchmark_symbols", default=[])
        for symbol in benchmark_symbols:
            if symbol not in {item.get("ticker") for item in items}:
                items.append({"ticker": symbol, "name": f"Benchmark {symbol}", "benchmark_only": True})

        total = len(items)
        max_workers = int(self.config.get("market_data", "max_workers", default=4))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(self._download_symbol, item, date.today()): item for item in items}
            for index, future in enumerate(as_completed(futures), start=1):
                symbol = futures[future].get("ticker")
                try:
                    future.result()
                except (FinnhubError, Exception) as exc:
                    self._record(symbol, "symbol", "ERROR", 0, str(exc))
                self.progress.update("download", index, total, f"Completed {symbol}")

        report = pd.DataFrame(self.report_rows).sort_values(["symbol", "dataset"]).reset_index(drop=True)
        report_path = self.config.path("outputs") / "data_availability.csv"
        report.to_csv(report_path, index=False)
        return report
