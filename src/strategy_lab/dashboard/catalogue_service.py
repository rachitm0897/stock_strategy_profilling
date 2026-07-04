from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from strategy_lab.config import ProjectConfig, ensure_project_directories
from strategy_lab.strategies.catalog import StrategyCatalog


BUCKET_ORDER = ["Now", "Hurry", "Fast", "Build", "Grow", "Compound"]
CATALOGUE_STATUSES = {
    "existing_catalogue",
    "new_candidate",
    "approved_candidate",
    "processing",
    "processed",
    "rejected",
    "duplicate",
    "failed",
}


CSV_RENAME = {
    "Strategy ID": "strategy_id",
    "Strategy Name": "strategy_name",
    "Family": "family",
    "Category": "category",
    "Typical Holding Period": "typical_holding_period",
    "Signal Lifespan": "signal_lifespan",
    "Trading Frequency": "trading_frequency",
    "Expected Recovery Period": "expected_recovery_period",
    "Timing Sensitivity": "timing_sensitivity",
    "Horizon Bucket": "catalogue_horizon_bucket",
    "Overall Score": "catalogue_overall_score",
    "Required Data Fields": "required_data_fields",
    "Key References": "key_references",
    "Remark / Why Chosen": "classification_reason",
}


@dataclass(frozen=True)
class CatalogueValidation:
    csv_missing_from_json: list[str]
    json_missing_from_csv: list[str]
    results_missing_from_json: list[str]

    @property
    def has_warnings(self) -> bool:
        return bool(self.csv_missing_from_json or self.json_missing_from_csv or self.results_missing_from_json)


def _safe_read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return default


def _safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def _safe_read_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_parquet(path)
    except Exception:
        return pd.DataFrame()


def _first_present(payload: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        value = payload.get(key)
        if value not in (None, ""):
            return value
    return default


def _normalise_references(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        output = []
        for item in raw:
            if isinstance(item, dict):
                output.append(item)
            elif item:
                output.append({"title": str(item), "url": None})
        return output
    if isinstance(raw, str) and raw.strip():
        return [{"title": part.strip(), "url": None} for part in raw.split("|") if part.strip()]
    return []


def _coerce_required_data(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    if isinstance(value, str):
        return [part.strip() for part in value.replace(",", ";").split(";") if part.strip()]
    return []


def _candidate_dirs(config: ProjectConfig) -> dict[str, list[Path]]:
    return {
        "new_candidate": [
            config.root / "catalogue" / "candidates",
            config.path("outputs") / "discovery_pending",
        ],
        "approved_candidate": [
            config.root / "catalogue" / "approved",
            config.path("outputs") / "discovery_approved",
        ],
        "rejected": [config.root / "catalogue" / "rejected"],
    }


class CatalogueService:
    """Read-only view over existing strategy definitions, optional results and candidates."""

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        ensure_project_directories(config)
        self.outputs = config.path("outputs")
        self.catalogue_dir = config.root / "catalogue"
        self.catalogue_csv_path = self.catalogue_dir / "catalogue.csv"
        self.catalogue_json_path = self.catalogue_dir / "catalogue.json"
        self.strategy_dir = self.catalogue_dir / "strategies"
        self.results_path = self.outputs / "strategy_results.parquet"
        self.statuses_path = self.outputs / "strategy_statuses.csv"
        self.readiness_path = self.outputs / "strategy_readiness.csv"
        self.availability_path = self.outputs / "data_availability.csv"

    def _definition_row(self, raw: dict[str, Any], strategy_id: str, *, status: str = "existing_catalogue") -> dict[str, Any]:
        return {
            "strategy_id": strategy_id,
            "strategy_name": _first_present(raw, "name", "strategy_name", default="Unnamed Strategy"),
            "name": _first_present(raw, "name", "strategy_name", default="Unnamed Strategy"),
            "family": raw.get("family", "Unclassified"),
            "category": raw.get("category", "Unclassified"),
            "description": raw.get("description", ""),
            "objective": raw.get("objective", ""),
            "horizon_bucket": raw.get("horizon_bucket"),
            "catalogue_horizon_bucket": raw.get("horizon_bucket"),
            "typical_holding_months": raw.get("typical_holding_months"),
            "typical_holding_period": raw.get("typical_holding_period"),
            "signal_lifespan": raw.get("signal_lifespan"),
            "trading_frequency": raw.get("trading_frequency"),
            "rebalance_frequency": raw.get("rebalance_frequency") or raw.get("trading_frequency"),
            "expected_recovery_period": raw.get("expected_recovery_period"),
            "timing_sensitivity": raw.get("timing_sensitivity"),
            "required_data": _coerce_required_data(raw.get("required_data", [])),
            "required_data_fields": "; ".join(_coerce_required_data(raw.get("required_data", []))),
            "screening_rules": raw.get("screening_rules", []),
            "ranking_factors": raw.get("ranking_factors", []),
            "entry_conditions": raw.get("entry_conditions", ""),
            "exit_conditions": raw.get("exit_conditions", ""),
            "position_sizing": raw.get("position_sizing", ""),
            "risk_management": raw.get("risk_management", []),
            "limitations": raw.get("limitations", []),
            "references": _normalise_references(raw.get("references", [])),
            "portfolio_direction": raw.get("portfolio_direction", "both"),
            "approval_status": raw.get("approval_status", "approved"),
            "classification_reason": raw.get("classification_remark") or raw.get("classification_reason", ""),
            "catalogue_status": status,
            "source_payload": raw,
        }

    def definition_payloads(self) -> dict[str, dict[str, Any]]:
        payload = _safe_read_json(self.config.path("strategy_definitions_json"), {"strategies": []})
        rows: dict[str, dict[str, Any]] = {}
        for index, raw in enumerate(payload.get("strategies", []), start=1):
            if not isinstance(raw, dict):
                continue
            strategy_id = str(raw.get("id") or raw.get("strategy_id") or f"AUTO-{index:04d}")
            rows[strategy_id] = self._definition_row(
                raw,
                strategy_id,
                status="processed" if raw.get("discovery_metadata") else "existing_catalogue",
            )

        for strategy_path in sorted(self.strategy_dir.glob("*.json")):
            payload = _safe_read_json(strategy_path, {})
            if not isinstance(payload, dict):
                continue
            strategy_id = str(payload.get("strategy_id") or strategy_path.stem)
            raw = payload.get("original_strategy_definition")
            if not isinstance(raw, dict):
                raw = payload
            row = self._definition_row(raw, strategy_id, status=str(payload.get("status") or "processed"))
            row["strategy_name"] = payload.get("name") or row["strategy_name"]
            row["name"] = row["strategy_name"]
            row["horizon_bucket"] = payload.get("assigned_bucket") or row["horizon_bucket"]
            row["processed_payload"] = payload
            rows[strategy_id] = {**rows.get(strategy_id, {}), **row}
        return rows

    def processed_catalogue(self) -> pd.DataFrame:
        frame = _safe_read_csv(self.catalogue_csv_path)
        if frame.empty:
            payload = _safe_read_json(self.catalogue_json_path, {})
            strategies = payload.get("strategies", []) if isinstance(payload, dict) else []
            frame = pd.DataFrame(strategies)
        if frame.empty or "strategy_id" not in frame:
            return pd.DataFrame()
        frame = frame.copy()
        frame["strategy_id"] = frame["strategy_id"].astype(str)
        rename = {
            "name": "strategy_name",
            "status": "backtest_status",
            "assigned_bucket": "horizon_bucket",
            "final_risk_return_score": "risk_return_score",
            "confidence_score": "classification_confidence",
            "trade_file": "trades_file",
        }
        return frame.rename(columns=rename)

    def csv_catalogue(self) -> pd.DataFrame:
        csv = _safe_read_csv(self.config.path("strategy_catalogue_csv"))
        if csv.empty:
            return csv
        csv = csv.rename(columns=CSV_RENAME)
        if "strategy_id" not in csv:
            return pd.DataFrame()
        csv["strategy_id"] = csv["strategy_id"].astype(str)
        return csv

    def results(self) -> pd.DataFrame:
        payload = _safe_read_json(self.catalogue_json_path, {})
        variants = payload.get("variants", []) if isinstance(payload, dict) else []
        results = pd.DataFrame(variants)
        if results.empty:
            results = _safe_read_parquet(self.results_path)
        if results.empty:
            csv_path = self.outputs / "strategy_results.csv"
            results = _safe_read_csv(csv_path)
        if not results.empty and "strategy_id" in results:
            results["strategy_id"] = results["strategy_id"].astype(str)
        return results

    def statuses(self) -> pd.DataFrame:
        statuses = _safe_read_csv(self.statuses_path)
        if not statuses.empty and "strategy_id" in statuses:
            statuses["strategy_id"] = statuses["strategy_id"].astype(str)
        return statuses

    def readiness(self) -> pd.DataFrame:
        readiness = _safe_read_csv(self.readiness_path)
        if not readiness.empty and "strategy_id" in readiness:
            readiness["strategy_id"] = readiness["strategy_id"].astype(str)
        return readiness

    def data_availability(self) -> pd.DataFrame:
        return _safe_read_csv(self.availability_path)

    def validation(self) -> CatalogueValidation:
        csv = self.csv_catalogue()
        json_ids = set(self.definition_payloads())
        csv_ids = set(csv["strategy_id"]) if not csv.empty else set()
        results = self.results()
        result_ids = set(results["strategy_id"]) if not results.empty and "strategy_id" in results else set()
        return CatalogueValidation(
            csv_missing_from_json=sorted(csv_ids - json_ids),
            json_missing_from_csv=sorted(json_ids - csv_ids),
            results_missing_from_json=sorted(result_ids - json_ids),
        )

    def catalogue_frame(self) -> pd.DataFrame:
        definitions = self.definition_payloads()
        base = pd.DataFrame(definitions.values())
        if base.empty:
            return base

        csv = self.csv_catalogue()
        if not csv.empty:
            csv_columns = [
                column
                for column in csv.columns
                if column == "strategy_id" or column not in base.columns or column in {"classification_reason", "key_references"}
            ]
            base = base.merge(csv[csv_columns], on="strategy_id", how="left", suffixes=("", "_csv"))
            for column in ("classification_reason", "key_references"):
                csv_column = f"{column}_csv"
                if csv_column in base:
                    base[column] = base[column].fillna(base[csv_column])
                    base = base.drop(columns=[csv_column])

        processed = self.processed_catalogue()
        if not processed.empty:
            processed_columns = [
                column
                for column in processed.columns
                if column
                in {
                    "strategy_id",
                    "strategy_name",
                    "family",
                    "category",
                    "backtest_status",
                    "horizon_bucket",
                    "primary_variant",
                    "return_score",
                    "risk_score",
                    "risk_adjusted_score",
                    "robustness_score",
                    "risk_return_score",
                    "classification_confidence",
                    "equity_curve_file",
                    "trades_file",
                }
            ]
            base = base.merge(processed[processed_columns], on="strategy_id", how="left", suffixes=("", "_processed"))
            for column in [
                "strategy_name",
                "family",
                "category",
                "horizon_bucket",
                "primary_variant",
                "return_score",
                "risk_score",
                "risk_adjusted_score",
                "robustness_score",
                "risk_return_score",
                "classification_confidence",
                "equity_curve_file",
                "trades_file",
            ]:
                processed_column = f"{column}_processed"
                if processed_column in base:
                    base[column] = base[processed_column].combine_first(base[column] if column in base else pd.Series(np.nan, index=base.index))
                    base = base.drop(columns=[processed_column])
            if "backtest_status_processed" in base:
                base["backtest_status"] = base["backtest_status_processed"].combine_first(
                    base["backtest_status"] if "backtest_status" in base else pd.Series(np.nan, index=base.index)
                )
                base = base.drop(columns=["backtest_status_processed"])

        results = self.results()
        statuses = self.statuses()
        readiness = self.readiness()

        if not results.empty and "strategy_id" in results:
            sort_column = "risk_return_score" if "risk_return_score" in results else "net_annualized_return"
            best = (
                results.sort_values(sort_column, ascending=False, na_position="last")
                .drop_duplicates("strategy_id", keep="first")
                .copy()
            )
            metric_columns = [
                column
                for column in best.columns
                if column
                not in {
                    "strategy_name",
                    "family",
                    "category",
                    "existing_bucket",
                }
            ]
            base = base.merge(best[metric_columns], on="strategy_id", how="left", suffixes=("", "_result"))
            variant_status = base["status"] if "status" in base else pd.Series(np.nan, index=base.index)
            existing_status = base["backtest_status"] if "backtest_status" in base else pd.Series("NO_RESULT", index=base.index)
            base["backtest_status"] = np.where(variant_status.eq("BACKTESTED"), "BACKTESTED", existing_status.fillna("NO_RESULT"))
        else:
            if "backtest_status" not in base:
                base["backtest_status"] = "NO_RESULT"
            else:
                base["backtest_status"] = base["backtest_status"].fillna("NO_RESULT")

        if not statuses.empty and "strategy_id" in statuses:
            latest_status = statuses.drop_duplicates("strategy_id", keep="last")
            status_cols = [column for column in ["strategy_id", "status", "reason"] if column in latest_status]
            base = base.merge(latest_status[status_cols], on="strategy_id", how="left", suffixes=("", "_latest"))
            if "status_latest" in base:
                base["backtest_status"] = base["backtest_status"].where(
                    base["backtest_status"].eq("BACKTESTED"), base["status_latest"].fillna(base["backtest_status"])
                )
            if "reason" in base:
                base["backtest_reason"] = base["reason"]
        if not readiness.empty and "strategy_id" in readiness:
            readiness_cols = [column for column in ["strategy_id", "status", "missing_fields", "data_resolution"] if column in readiness]
            base = base.merge(
                readiness[readiness_cols].drop_duplicates("strategy_id", keep="last"),
                on="strategy_id",
                how="left",
                suffixes=("", "_readiness"),
            )
            if "status_readiness" in base:
                base["implementation_status"] = base["status_readiness"].fillna(base["catalogue_status"])
            else:
                base["implementation_status"] = base["catalogue_status"]
        else:
            base["implementation_status"] = base["backtest_status"] if "backtest_status" in base else base["catalogue_status"]

        score_columns = [
            "return_score",
            "risk_score",
            "risk_adjusted_score",
            "robustness_score",
            "risk_return_score",
            "classification_confidence",
        ]
        for column in score_columns:
            if column not in base:
                base[column] = np.nan
        effective_horizon = (
            base["effective_horizon_days"]
            if "effective_horizon_days" in base
            else pd.Series(np.nan, index=base.index)
        )
        base["holding_period"] = effective_horizon.fillna(base.get("typical_holding_period"))
        return base.sort_values("strategy_id").reset_index(drop=True)

    def result_variants(self, strategy_id: str) -> pd.DataFrame:
        results = self.results()
        if results.empty or "strategy_id" not in results:
            return pd.DataFrame()
        return results[results["strategy_id"].astype(str) == str(strategy_id)].copy()

    def strategy_definition(self, strategy_id: str) -> dict[str, Any]:
        return self.definition_payloads().get(str(strategy_id), {})

    def detail_json(self, strategy_id: str, variant: str | None = None) -> dict[str, Any]:
        strategy_path = self.strategy_dir / f"{strategy_id}.json"
        if strategy_path.exists():
            payload = _safe_read_json(strategy_path, {})
            if variant and isinstance(payload, dict):
                for result in payload.get("variants", []):
                    if isinstance(result, dict) and str(result.get("portfolio_variant")) == str(variant):
                        return result
            return payload if isinstance(payload, dict) else {}
        if variant:
            path = self.outputs / "strategy_json" / f"{strategy_id}__{variant}.json"
            if path.exists():
                return _safe_read_json(path, {})
        paths = sorted((self.outputs / "strategy_json").glob(f"{strategy_id}__*.json"))
        return _safe_read_json(paths[0], {}) if paths else {}

    def candidates(self, statuses: Iterable[str] | None = None) -> list[dict[str, Any]]:
        wanted = {status.lower() for status in statuses} if statuses else None
        records: dict[str, dict[str, Any]] = {}
        for canonical_status, dirs in _candidate_dirs(self.config).items():
            if wanted and canonical_status.lower() not in wanted:
                continue
            for directory in dirs:
                if not directory.exists():
                    continue
                for path in sorted(directory.glob("*.json")):
                    payload = _safe_read_json(path, {})
                    if not isinstance(payload, dict):
                        continue
                    record_id = str(payload.get("id") or path.stem)
                    status = str(payload.get("status") or canonical_status).upper()
                    if status == "PENDING_REVIEW":
                        display_status = "new_candidate"
                    elif status == "APPROVED":
                        display_status = "approved_candidate"
                    elif status == "REJECTED":
                        display_status = "rejected"
                    elif status == "DUPLICATE":
                        display_status = "duplicate"
                    elif status in {"PROCESSED", "BACKTESTED"}:
                        display_status = "processed"
                    elif "FAIL" in status or "ERROR" in status:
                        display_status = "failed"
                    else:
                        display_status = canonical_status
                    payload["_path"] = str(path)
                    payload["_display_status"] = display_status if display_status in CATALOGUE_STATUSES else canonical_status
                    records[record_id] = payload
        return list(records.values())

    def summary(self) -> dict[str, Any]:
        frame = self.catalogue_frame()
        candidates = self.candidates()
        pending = sum(record.get("_display_status") == "new_candidate" for record in candidates)
        if frame.empty:
            return {
                "total_strategies": 0,
                "bucket_counts": pd.Series(dtype=int),
                "backtested_strategies": 0,
                "missing_data": 0,
                "awaiting_review": pending,
                "average_risk_score": np.nan,
                "average_return_score": np.nan,
                "average_risk_return_score": np.nan,
            }
        bucket = frame.get("horizon_bucket", frame.get("catalogue_horizon_bucket", pd.Series(dtype=str))).fillna("Unclassified")
        bucket_counts = bucket.value_counts().reindex(BUCKET_ORDER, fill_value=0)
        implementation = frame.get("implementation_status", pd.Series("", index=frame.index)).astype(str)
        return {
            "total_strategies": len(frame),
            "bucket_counts": bucket_counts,
            "backtested_strategies": int((frame.get("backtest_status") == "BACKTESTED").sum()),
            "missing_data": int(implementation.str.contains("MISSING|FAILED|NO_RESULT", case=False, na=False).sum()),
            "awaiting_review": pending,
            "average_risk_score": pd.to_numeric(frame.get("risk_score"), errors="coerce").mean(),
            "average_return_score": pd.to_numeric(frame.get("return_score"), errors="coerce").mean(),
            "average_risk_return_score": pd.to_numeric(frame.get("risk_return_score"), errors="coerce").mean(),
        }

    def feature_columns(self, resolution: str = "daily") -> set[str]:
        path = self.config.path("processed_data") / f"feature_panel_{resolution}.parquet"
        if not path.exists():
            return set()
        try:
            import pyarrow.parquet as pq

            return set(pq.ParquetFile(path).schema.names)
        except Exception:
            frame = pd.read_parquet(path, columns=[])
            return set(frame.columns)

    def available_result_files(self) -> dict[str, Path]:
        if self.catalogue_csv_path.exists() or self.catalogue_json_path.exists():
            return {
                "catalogue_excel": self.catalogue_dir / "catalogue.xlsx",
                "catalogue_csv": self.catalogue_csv_path,
                "catalogue_json": self.catalogue_json_path,
            }
        return {
            "excel": self.outputs / "strategy_classification_results.xlsx",
            "combined_json": self.outputs / "strategy_results_combined.json",
            "results_csv": self.outputs / "strategy_results.csv",
        }
