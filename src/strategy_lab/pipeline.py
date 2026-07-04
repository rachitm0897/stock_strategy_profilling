from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from strategy_lab.backtest.runner import BacktestPipeline
from strategy_lab.config import ProjectConfig, ensure_project_directories
from strategy_lab.data.downloader import DataDownloader
from strategy_lab.discovery.orchestrator import DiscoveryPipeline
from strategy_lab.discovery.processing import process_approved_candidates
from strategy_lab.outputs.exporter import ResultExporter
from strategy_lab.progress import ProgressReporter
from strategy_lab.strategies.features import FeatureBuilder


@dataclass
class PipelineSummary:
    downloaded_rows: int = 0
    discovered_candidates: int = 0
    processed_candidates: int = 0
    promoted_candidates: int = 0
    backtested_variants: int = 0
    failed_or_unsupported_variants: int = 0
    excel_path: str | None = None
    json_path: str | None = None


class FullPipeline:
    def __init__(self, config: ProjectConfig, progress: ProgressReporter | None = None) -> None:
        self.config = config
        ensure_project_directories(config)
        self.progress = progress or ProgressReporter()

    def run(
        self,
        *,
        download_data: bool = True,
        discover_strategies: bool = True,
        build_features: bool = True,
        backtest: bool = True,
        strategy_limit: int | None = None,
    ) -> PipelineSummary:
        summary = PipelineSummary()

        if download_data:
            self.progress.update("pipeline", 1, 5, "Downloading Finnhub datasets")
            report = DataDownloader(self.config, self.progress).run()
            summary.downloaded_rows = int(report.get("rows", []).sum()) if not report.empty else 0

        if discover_strategies and self.config.get("strategy_discovery", "enabled", default=True):
            self.progress.update("pipeline", 2, 5, "Searching and extracting strategy candidates")
            candidates = DiscoveryPipeline(self.config, self.progress).run()
            summary.discovered_candidates = len(candidates)

        if build_features:
            self.progress.update("pipeline", 3, 5, "Building daily and hourly features")
            builder = FeatureBuilder(self.config, self.progress)
            builder.build("daily")
            hourly_raw = self.config.path("raw_data") / "hourly"
            if hourly_raw.exists() and any(hourly_raw.glob("*.parquet")):
                builder.build("hourly")

        self.progress.update("pipeline", 4, 5, "Processing already approved new candidates")
        processed = process_approved_candidates(self.config, progress=self.progress)
        summary.processed_candidates = processed.completed
        summary.promoted_candidates = processed.completed

        if backtest:
            self.progress.update("pipeline", 5, 5, "Backtesting and scoring catalogue")
            results, statuses = BacktestPipeline(self.config, self.progress).run(strategy_limit=strategy_limit)
            summary.backtested_variants = len(results)
            summary.failed_or_unsupported_variants = len(statuses)
            excel_path, json_path = ResultExporter(self.config).run()
            summary.excel_path = str(excel_path)
            summary.json_path = str(json_path)

        return summary
