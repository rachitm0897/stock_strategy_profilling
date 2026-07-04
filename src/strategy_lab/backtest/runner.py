from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from strategy_lab.backtest.classification import classify_strategy
from strategy_lab.backtest.engine import CrossSectionalBacktester
from strategy_lab.backtest.metrics import calculate_metrics, split_period_metrics
from strategy_lab.backtest.scoring import score_results
from strategy_lab.config import ProjectConfig, ensure_project_directories
from strategy_lab.data.storage import safe_symbol, write_csv, write_json, write_parquet
from strategy_lab.models import BacktestResult, StrategyDefinition
from strategy_lab.progress import ProgressReporter
from strategy_lab.strategies.catalog import StrategyCatalog
from strategy_lab.strategies.features import FeatureBuilder


class BacktestPipeline:
    def __init__(self, config: ProjectConfig, progress: ProgressReporter | None = None) -> None:
        self.config = config
        ensure_project_directories(config)
        self.progress = progress or ProgressReporter()
        self.outputs = config.path("outputs")
        self.catalog = StrategyCatalog(config)

    def _load_or_build_panels(self) -> dict[str, pd.DataFrame]:
        panels: dict[str, pd.DataFrame] = {}
        builder = FeatureBuilder(self.config, self.progress)
        for resolution in ("daily", "hourly"):
            path = self.config.path("processed_data") / f"feature_panel_{resolution}.parquet"
            if path.exists():
                panels[resolution] = pd.read_parquet(path)
                continue
            raw_dir = self.config.path("raw_data") / resolution
            if raw_dir.exists() and any(raw_dir.glob("*.parquet")):
                panels[resolution] = builder.build(resolution)
        if "daily" not in panels:
            raise FileNotFoundError("Daily feature panel is unavailable. Run the data downloader first.")
        return panels

    @staticmethod
    def _select_resolution(strategy: StrategyDefinition, panels: dict[str, pd.DataFrame]) -> tuple[str, float]:
        intraday_fields = {
            "vwap_zscore", "close_vwap_strength", "opening_reclaim",
            "price_above_opening_range_high", "intraday_residual_return",
            "overnight_return_signal", "gap_return",
        }
        strategy_fields = (
            set(strategy.required_data)
            | {rule.field for rule in strategy.screening_rules}
            | {factor.field for factor in strategy.ranking_factors}
        )
        frequency_text = f"{strategy.trading_frequency or ''} {strategy.rebalance_frequency or ''}".lower()
        needs_hourly = bool(strategy_fields & intraday_fields) or "intraday" in frequency_text or "hourly" in frequency_text
        if strategy.horizon_bucket == "Now" and needs_hourly and "hourly" in panels:
            return "hourly", 6.5
        return "daily", 1.0

    def _strategy_variants(self, strategy: StrategyDefinition) -> list[str]:
        backtest = self.config.get("backtest")
        variants: list[str] = []
        if backtest.get("run_long_only", True) and strategy.portfolio_direction in {"long_only", "both"}:
            variants.append("long_only")
        if backtest.get("run_long_short", True) and strategy.portfolio_direction in {"long_short", "both"}:
            variants.append("long_short")
        return variants or ["long_only"]

    def _parameter_stability(
        self,
        panel: pd.DataFrame,
        strategy: StrategyDefinition,
        variant: str,
        base_return: float,
        periods_per_day: float,
    ) -> float:
        values: list[float] = []
        for top_n in self.config.get("backtest", "parameter_top_n_grid", default=[5, 10, 15]):
            engine = CrossSectionalBacktester(
                panel,
                top_n=int(top_n),
                short_n=int(top_n),
                transaction_cost_bps_per_side=float(self.config.get("backtest", "transaction_cost_bps_per_side")),
                minimum_cross_section_size=int(self.config.get("backtest", "minimum_cross_section_size")),
                long_short_gross_exposure=float(self.config.get("backtest", "long_short_gross_exposure")),
                periods_per_day=periods_per_day,
            )
            try:
                output = engine.run(strategy, variant)
                return_value = (1 + output.returns["net_return"]).prod() - 1
                values.append(float(return_value))
            except Exception:
                continue
        if not values or not np.isfinite(base_return):
            return 0.0
        signs = [np.sign(value) == np.sign(base_return) for value in values]
        dispersion = np.std(values) / (abs(np.mean(values)) + 1e-9)
        return float(np.clip(np.mean(signs) * np.exp(-dispersion), 0, 1))

    def _cost_resilience(self, returns: pd.DataFrame) -> float:
        stress_values: list[float] = []
        gross = returns["gross_return"]
        turnover = returns["turnover"]
        for bps in self.config.get("backtest", "cost_stress_bps", default=[10, 20, 50]):
            net = gross - turnover * float(bps) / 10_000
            total = float((1 + net).prod() - 1)
            stress_values.append(total)
        if not stress_values:
            return 0.0
        base = stress_values[0]
        if base <= 0:
            return 0.0
        positive = np.mean([value > 0 for value in stress_values])
        retained = max(0.0, stress_values[-1] / base)
        return float(np.clip(0.5 * positive + 0.5 * retained, 0, 1))

    @staticmethod
    def _row_key(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
        if frame.empty:
            return pd.Series(dtype=str)
        missing = [column for column in columns if column not in frame]
        for column in missing:
            frame[column] = ""
        return frame[columns].astype(str).agg("||".join, axis=1)

    def _merge_existing_rows(self, path: Path, new_rows: pd.DataFrame, keys: list[str], *, parquet: bool = False) -> pd.DataFrame:
        if not path.exists() or new_rows.empty:
            return new_rows
        existing = pd.read_parquet(path) if parquet else pd.read_csv(path)
        if existing.empty:
            return new_rows
        new_keys = set(self._row_key(new_rows.copy(), keys))
        existing = existing.loc[~self._row_key(existing.copy(), keys).isin(new_keys)]
        return pd.concat([existing, new_rows], ignore_index=True, sort=False)

    def run(
        self,
        strategy_limit: int | None = None,
        *,
        strategy_ids: Iterable[str] | None = None,
        strategies: Iterable[StrategyDefinition] | None = None,
        append: bool = False,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        panels = self._load_or_build_panels()
        strategies = list(strategies) if strategies is not None else self.catalog.load()
        if strategy_ids is not None:
            wanted = {str(strategy_id) for strategy_id in strategy_ids}
            strategies = [strategy for strategy in strategies if strategy.id in wanted]
        if strategy_limit:
            strategies = strategies[:strategy_limit]
        readiness_frames = []
        for strategy in strategies:
            resolution, _ = self._select_resolution(strategy, panels)
            row = self.catalog.readiness_table(panels[resolution].columns, strategies=[strategy])
            row = row[row["strategy_id"] == strategy.id].copy()
            row["data_resolution"] = resolution
            readiness_frames.append(row)
        readiness = pd.concat(readiness_frames, ignore_index=True) if readiness_frames else pd.DataFrame()
        readiness_to_write = (
            self._merge_existing_rows(self.outputs / "strategy_readiness.csv", readiness, ["strategy_id"])
            if append
            else readiness
        )
        write_csv(self.outputs / "strategy_readiness.csv", readiness_to_write)

        backtest_ready_ids = set(readiness.loc[readiness["status"] == "BACKTEST_READY", "strategy_id"])
        result_rows: list[dict[str, Any]] = []
        status_rows: list[dict[str, Any]] = []
        total_jobs = sum(len(self._strategy_variants(strategy)) for strategy in strategies)
        job = 0

        for strategy in strategies:
            variants = self._strategy_variants(strategy)
            for variant in variants:
                job += 1
                self.progress.update("backtest", job, total_jobs, f"{strategy.id} {variant}")
                started = datetime.now(UTC)
                if strategy.id not in backtest_ready_ids:
                    ready_row = readiness[readiness["strategy_id"] == strategy.id].iloc[0]
                    status_rows.append(
                        {
                            "strategy_id": strategy.id,
                            "strategy_name": strategy.name,
                            "portfolio_variant": variant,
                            "status": ready_row["status"],
                            "reason": ready_row["missing_fields"] or "No ranking factors",
                        }
                    )
                    continue

                try:
                    resolution, periods_per_day = self._select_resolution(strategy, panels)
                    panel = panels[resolution]
                    cost = float(self.config.get("backtest", "transaction_cost_bps_per_side"))
                    if strategy.horizon_bucket == "Now":
                        cost = float(self.config.get("backtest", "higher_intraday_cost_bps_per_side"))
                    engine = CrossSectionalBacktester(
                        panel,
                        top_n=int(self.config.get("backtest", "top_n")),
                        short_n=int(self.config.get("backtest", "short_n")),
                        transaction_cost_bps_per_side=cost,
                        minimum_cross_section_size=int(self.config.get("backtest", "minimum_cross_section_size")),
                        long_short_gross_exposure=float(self.config.get("backtest", "long_short_gross_exposure")),
                        periods_per_day=periods_per_day,
                    )
                    output = engine.run(strategy, variant)
                    if output.returns.empty or output.trades.empty:
                        raise RuntimeError("No trades were generated")

                    preliminary_horizon_days = float(max(0.25, output.trades["holding_days"].median()))
                    preliminary_horizon = int(max(1, round(preliminary_horizon_days * periods_per_day)))
                    metrics = calculate_metrics(
                        output.returns,
                        output.trades,
                        horizon_days=preliminary_horizon,
                        annual_risk_free_rate=float(self.config.get("backtest", "annual_risk_free_rate")),
                        periods_per_year=252 * periods_per_day,
                    )
                    metrics.update(
                        split_period_metrics(
                            output.returns,
                            float(self.config.get("backtest", "train_fraction")),
                            float(self.config.get("backtest", "validation_fraction")),
                            periods_per_year=252 * periods_per_day,
                        )
                    )
                    classification = classify_strategy(
                        trades=output.trades,
                        signal_scores=output.signal_scores,
                        price_panel=panel,
                        rebalance_dates=output.rebalance_dates,
                        weights=self.config.get("classification", "effective_horizon_weights"),
                        boundaries=self.config.get("classification", "bucket_boundaries_trading_days"),
                        decay_horizons=[int(value) for value in self.config.get("backtest", "signal_decay_horizons_days")],
                        delay_grid=[int(value) for value in self.config.get("backtest", "delay_grid_trading_days")],
                        periods_per_day=periods_per_day,
                    )
                    total_return = float((1 + output.returns["net_return"]).prod() - 1)
                    metrics["parameter_stability"] = self._parameter_stability(panel, strategy, variant, total_return, periods_per_day)
                    metrics["cost_resilience"] = self._cost_resilience(output.returns)

                    stem = f"{strategy.id}__{variant}"
                    equity_path = self.outputs / "equity_curves" / f"{stem}.parquet"
                    trades_path = self.outputs / "trades" / f"{stem}.parquet"
                    write_parquet(equity_path, output.returns)
                    write_parquet(trades_path, output.trades)

                    row = {
                        "strategy_id": strategy.id,
                        "strategy_name": strategy.name,
                        "family": strategy.family,
                        "category": strategy.category,
                        "portfolio_variant": variant,
                        "status": "BACKTESTED",
                        "data_resolution": resolution,
                        "existing_bucket": strategy.horizon_bucket,
                        **metrics,
                        **{key: value for key, value in classification.items() if not isinstance(value, dict)},
                        "equity_curve_file": str(equity_path.relative_to(self.config.root)),
                        "trades_file": str(trades_path.relative_to(self.config.root)),
                    }
                    result_rows.append(row)
                    detail = BacktestResult(
                        strategy_id=strategy.id,
                        strategy_name=strategy.name,
                        portfolio_variant=variant,
                        status="BACKTESTED",
                        started_at=started,
                        completed_at=datetime.now(UTC),
                        metrics=metrics,
                        classification=classification,
                        data_quality=output.diagnostics,
                        output_files={
                            "equity_curve": str(equity_path.relative_to(self.config.root)),
                            "trades": str(trades_path.relative_to(self.config.root)),
                        },
                    )
                    detail_payload = detail.model_dump(mode="json")
                    detail_payload["definition"] = strategy.model_dump(mode="json")
                    detail_payload["source"] = {
                        "references": strategy.references,
                        "source_payload": strategy.source_payload,
                    }
                    detail_payload["processing_status"] = "processed"
                    write_json(self.outputs / "strategy_json" / f"{stem}.json", detail_payload)
                except Exception as exc:
                    status_rows.append(
                        {
                            "strategy_id": strategy.id,
                            "strategy_name": strategy.name,
                            "portfolio_variant": variant,
                            "status": "BACKTEST_FAILED",
                            "reason": str(exc),
                        }
                    )

        current_results = pd.DataFrame(result_rows)
        statuses = pd.DataFrame(status_rows)
        results_to_score = (
            self._merge_existing_rows(
                self.outputs / "strategy_results.parquet",
                current_results,
                ["strategy_id", "portfolio_variant"],
                parquet=True,
            )
            if append
            else current_results
        )
        if not results_to_score.empty:
            self.progress.update("scoring", 0, len(results_to_score), "Calculating peer-relative scores")
            scored_results = score_results(
                results_to_score,
                peer_columns=list(self.config.get("scoring", "peer_group_columns")),
                return_weights=self.config.get("scoring", "return_weights"),
                risk_weights=self.config.get("scoring", "risk_weights"),
                efficiency_weights=self.config.get("scoring", "efficiency_weights"),
                final_weights=self.config.get("scoring", "final_weights"),
            )
            self.progress.update("scoring", len(scored_results), len(scored_results), "Scores calculated")
            write_parquet(self.outputs / "strategy_results.parquet", scored_results)
            write_csv(self.outputs / "strategy_results.csv", scored_results)
            # Update each detailed JSON with final peer-relative scores.
            for _, result in scored_results.iterrows():
                stem = f"{result['strategy_id']}__{result['portfolio_variant']}"
                detail_path = self.outputs / "strategy_json" / f"{stem}.json"
                if detail_path.exists():
                    detail = json.loads(detail_path.read_text(encoding="utf-8"))
                    detail["scores"] = {
                        "return_score": result.get("return_score"),
                        "risk_score": result.get("risk_score"),
                        "risk_adjusted_score": result.get("risk_adjusted_score"),
                        "robustness_score": result.get("robustness_score"),
                        "risk_return_score": result.get("risk_return_score"),
                    }
                    write_json(detail_path, detail)
            if append and not current_results.empty:
                new_keys = set(self._row_key(current_results.copy(), ["strategy_id", "portfolio_variant"]))
                results = scored_results.loc[
                    self._row_key(scored_results.copy(), ["strategy_id", "portfolio_variant"]).isin(new_keys)
                ].copy()
            else:
                results = scored_results
        else:
            results = current_results
        statuses_to_write = (
            self._merge_existing_rows(self.outputs / "strategy_statuses.csv", statuses, ["strategy_id", "portfolio_variant"])
            if append
            else statuses
        )
        write_csv(self.outputs / "strategy_statuses.csv", statuses_to_write)
        return results, statuses
