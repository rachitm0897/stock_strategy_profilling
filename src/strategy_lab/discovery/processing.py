from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from strategy_lab.backtest.runner import BacktestPipeline
from strategy_lab.config import ProjectConfig
from strategy_lab.dashboard.catalogue_service import CatalogueService
from strategy_lab.data.storage import write_csv, write_json
from strategy_lab.discovery.approval import list_approved, mark_duplicate, mark_failed, mark_processed
from strategy_lab.discovery.dedup import find_duplicate
from strategy_lab.models import DiscoveryCandidate, StrategyDefinition
from strategy_lab.outputs.exporter import ResultExporter
from strategy_lab.progress import ProgressReporter
from strategy_lab.strategies.catalog import StrategyCatalog


@dataclass
class CandidateProcessingSummary:
    attempted: int = 0
    prepared: int = 0
    completed: int = 0
    failed: int = 0
    duplicates: int = 0
    promoted_ids: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_") or "strategy"


def _next_strategy_id(existing_ids: set[str], offset: int = 0) -> str:
    numeric = [
        int(strategy_id[4:])
        for strategy_id in existing_ids
        if strategy_id.startswith("STK-") and strategy_id[4:].isdigit()
    ]
    return f"STK-{max(numeric, default=0) + 1 + offset:03d}"


def _strategy_fields(strategy: StrategyDefinition) -> set[str]:
    fields = set(strategy.required_data)
    fields.update(rule.field for rule in strategy.screening_rules)
    fields.update(factor.field for factor in strategy.ranking_factors)
    return {field for field in fields if field}


def candidate_to_strategy_payload(
    candidate: DiscoveryCandidate,
    strategy_id: str,
    source_record: dict[str, Any],
) -> dict[str, Any]:
    return {
        "id": strategy_id,
        "slug": _slugify(candidate.name),
        "name": candidate.name,
        "aliases": candidate.aliases,
        "family": candidate.family or "Discovered",
        "category": candidate.category or "Discovered",
        "asset_scope": "Individual common stocks only",
        "description": candidate.description,
        "objective": candidate.objective,
        "required_data": candidate.required_data,
        "screening_rules": [rule.model_dump(mode="json") for rule in candidate.screening_rules],
        "ranking_factors": [factor.model_dump(mode="json") for factor in candidate.ranking_factors],
        "entry_conditions": candidate.entry_conditions,
        "exit_conditions": candidate.exit_conditions,
        "rebalance_frequency": candidate.rebalance_frequency,
        "trading_frequency": candidate.rebalance_frequency,
        "typical_holding_period": candidate.expected_holding_period,
        "portfolio_direction": candidate.portfolio_direction,
        "risk_management": candidate.risk_management,
        "limitations": candidate.limitations,
        "references": [
            {
                "title": candidate.source_title or source_record.get("title"),
                "url": candidate.source_url or source_record.get("url"),
                "source": source_record.get("source"),
                "year": candidate.source_year or source_record.get("year"),
            }
        ],
        "approval_status": "approved",
        "discovery_metadata": {
            "source": source_record,
            "extraction_confidence_0_to_100": candidate.extraction_confidence_0_to_100,
            "inferred_fields": candidate.inferred_fields,
            "processed_at": datetime.now(UTC).isoformat(),
        },
    }


def _classification_reason(row: pd.Series) -> str:
    bucket = row.get("horizon_bucket")
    horizon = row.get("effective_horizon_days")
    confidence = row.get("classification_confidence")
    return (
        f"Assigned to {bucket} from deterministic measured horizon metrics: "
        f"effective horizon {horizon:.2f} trading days, confidence {confidence:.1f}."
        if pd.notna(bucket) and pd.notna(horizon) and pd.notna(confidence)
        else "Assigned by deterministic measured horizon metrics after successful processing."
    )


def _promote_successful_strategy(
    config: ProjectConfig,
    strategy_payload: dict[str, Any],
    result_row: pd.Series,
) -> None:
    catalogue_path = config.path("strategy_definitions_json")
    catalogue = json.loads(catalogue_path.read_text(encoding="utf-8"))
    strategies = catalogue.setdefault("strategies", [])
    existing_ids = {str(item.get("id", "")) for item in strategies}
    if strategy_payload["id"] in existing_ids:
        return

    strategy_payload["horizon_bucket"] = result_row.get("horizon_bucket")
    strategy_payload["classification_remark"] = _classification_reason(result_row)
    strategy_payload["scores"] = {
        "return_score": result_row.get("return_score"),
        "risk_score": result_row.get("risk_score"),
        "risk_adjusted_score": result_row.get("risk_adjusted_score"),
        "robustness_score": result_row.get("robustness_score"),
        "risk_return_score": result_row.get("risk_return_score"),
    }
    strategy_payload["classification_metrics"] = {
        "effective_horizon_days": result_row.get("effective_horizon_days"),
        "median_holding_days": result_row.get("median_holding_days"),
        "signal_half_life_days": result_row.get("signal_half_life_days"),
        "rebalance_interval_days": result_row.get("rebalance_interval_days"),
        "entry_delay_tolerance_days": result_row.get("entry_delay_tolerance_days"),
        "classification_confidence": result_row.get("classification_confidence"),
    }
    strategies.append(strategy_payload)
    if isinstance(catalogue.get("scope"), dict):
        catalogue["scope"]["strategy_count"] = len(strategies)
    catalogue["generated_on"] = datetime.now(UTC).date().isoformat()
    write_json(catalogue_path, catalogue)

    csv_path = config.path("strategy_catalogue_csv")
    if csv_path.exists():
        csv = pd.read_csv(csv_path)
    else:
        csv = pd.DataFrame()
    row = {
        "Strategy ID": strategy_payload["id"],
        "Strategy Name": strategy_payload["name"],
        "Family": strategy_payload.get("family", "Discovered"),
        "Category": strategy_payload.get("category", "Discovered"),
        "Typical Holding Period": strategy_payload.get("typical_holding_period", ""),
        "Signal Lifespan": "",
        "Trading Frequency": strategy_payload.get("trading_frequency", ""),
        "Expected Recovery Period": "",
        "Timing Sensitivity": "",
        "Horizon Bucket": result_row.get("horizon_bucket"),
        "Bucket Range": "",
        "Horizon Fit Points": "",
        "Risk Control Points": "",
        "Return Potential Points": "",
        "Execution Practicality Points": "",
        "Robustness Points": result_row.get("robustness_score"),
        "Overall Score": result_row.get("risk_return_score"),
        "Remark / Why Chosen": strategy_payload["classification_remark"],
        "Required Data Fields": "; ".join(strategy_payload.get("required_data", [])),
        "Key References": " | ".join(
            f"{ref.get('title', '')} ({ref.get('url', '')})"
            for ref in strategy_payload.get("references", [])
            if ref.get("title") or ref.get("url")
        ),
    }
    if csv.empty:
        csv = pd.DataFrame([row])
    else:
        for column in row:
            if column not in csv:
                csv[column] = ""
        csv = pd.concat([csv, pd.DataFrame([{column: row.get(column, "") for column in csv.columns}])], ignore_index=True)
    write_csv(csv_path, csv)


def process_approved_candidates(
    config: ProjectConfig,
    *,
    selected_ids: set[str] | None = None,
    max_count: int | None = None,
    progress: ProgressReporter | None = None,
) -> CandidateProcessingSummary:
    reporter = progress or ProgressReporter()
    service = CatalogueService(config)
    approved = list_approved(config)
    if selected_ids:
        approved = [
            record
            for record in approved
            if str(record.get("id")) in selected_ids or str(Path(record.get("_path", "")).name) in selected_ids
        ]
    if max_count:
        approved = approved[:max_count]

    summary = CandidateProcessingSummary(attempted=len(approved))
    if not approved:
        return summary

    existing = StrategyCatalog(config).load(include_pending=True)
    existing_ids = {strategy.id for strategy in existing}
    available_columns = service.feature_columns("daily")
    if not available_columns:
        reason = "Daily feature panel is unavailable. Build features before processing approved strategies."
        for index, record in enumerate(approved, start=1):
            reporter.update("validation", index, len(approved), f"{record.get('id')} failed: no feature panel")
            mark_failed(record["_path"], reason)
            summary.failed += 1
            summary.errors.append(f"{record.get('id')}: {reason}")
        return summary

    prepared: list[tuple[dict[str, Any], dict[str, Any], StrategyDefinition]] = []
    id_offset = 0
    for index, record in enumerate(approved, start=1):
        reporter.update("validation", index, len(approved), f"Checking {record.get('id')}")
        try:
            candidate = DiscoveryCandidate.model_validate(record.get("candidate", {}))
            duplicate, duplicate_score = find_duplicate(
                candidate,
                existing,
                float(config.get("strategy_discovery", "duplicate_similarity_threshold", default=88)),
            )
            if duplicate:
                mark_duplicate(
                    config,
                    record["_path"],
                    f"Duplicate recheck matched {duplicate.id} {duplicate.name} ({duplicate_score:.1f}).",
                )
                summary.duplicates += 1
                continue
            strategy_id = _next_strategy_id(existing_ids, id_offset)
            id_offset += 1
            strategy_payload = candidate_to_strategy_payload(candidate, strategy_id, record.get("source_record", {}))
            strategy = StrategyDefinition.model_validate(strategy_payload)
            missing = sorted(_strategy_fields(strategy) - available_columns)
            warnings: list[str] = []
            if not strategy.ranking_factors:
                warnings.append("No ranking factors were extracted.")
            if missing:
                warnings.append(f"Missing feature fields: {', '.join(missing)}")
            if warnings:
                mark_failed(record["_path"], "Required-data or feature-availability check failed.", warnings)
                summary.failed += 1
                summary.errors.append(f"{record.get('id')}: {'; '.join(warnings)}")
                continue
            prepared.append((record, strategy_payload, strategy))
            existing_ids.add(strategy_id)
        except Exception as exc:
            mark_failed(record["_path"], str(exc))
            summary.failed += 1
            summary.errors.append(f"{record.get('id')}: {exc}")

    summary.prepared = len(prepared)
    if not prepared:
        return summary

    strategies = [item[2] for item in prepared]
    reporter.update("backtesting", 0, len(strategies), "Starting approved strategy backtests")
    results, statuses = BacktestPipeline(config, reporter).run(strategies=strategies, append=True)
    status_lookup = {}
    if not statuses.empty:
        for _, row in statuses.iterrows():
            status_lookup.setdefault(str(row.get("strategy_id")), []).append(str(row.get("reason", row.get("status", ""))))

    result_by_id = {}
    if not results.empty:
        sorted_results = results.sort_values("risk_return_score", ascending=False, na_position="last")
        for _, row in sorted_results.iterrows():
            result_by_id.setdefault(str(row["strategy_id"]), row)

    for index, (record, strategy_payload, strategy) in enumerate(prepared, start=1):
        reporter.update("export", index, len(prepared), f"Finalizing {strategy.id}")
        result_row = result_by_id.get(strategy.id)
        if result_row is None:
            reason = "; ".join(status_lookup.get(strategy.id, ["Backtest produced no successful result."]))
            mark_failed(record["_path"], reason)
            summary.failed += 1
            summary.errors.append(f"{record.get('id')}: {reason}")
            continue
        _promote_successful_strategy(config, strategy_payload, result_row)
        mark_processed(
            record["_path"],
            strategy.id,
            {
                "portfolio_variant": result_row.get("portfolio_variant"),
                "horizon_bucket": result_row.get("horizon_bucket"),
                "risk_return_score": result_row.get("risk_return_score"),
            },
        )
        summary.completed += 1
        summary.promoted_ids.append(strategy.id)

    if summary.completed:
        reporter.update("export", len(prepared), len(prepared), "Writing combined exports")
        ResultExporter(config).run()
    return summary
