from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

import pandas as pd

from strategy_lab.config import ProjectConfig
from strategy_lab.models import StrategyDefinition


def _infer_direction(payload: dict) -> str:
    text = " ".join(
        str(payload.get(key, ""))
        for key in ("name", "description", "objective", "entry_conditions", "common_variations")
    ).lower()
    if "long-short" in text or "long short" in text or "market-neutral" in text:
        return "long_short"
    if "short-only" in text or "short only" in text:
        return "long_short"
    return "both"


def _slugify(value: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return value or "strategy"


class StrategyCatalog:
    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        self.path = config.path("strategy_definitions_json")

    def load(self, include_pending: bool = False) -> list[StrategyDefinition]:
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        strategies: list[StrategyDefinition] = []
        for raw in payload.get("strategies", []):
            normalized = {
                "id": raw.get("id") or raw.get("strategy_id") or f"AUTO-{len(strategies)+1:04d}",
                "slug": raw.get("slug") or _slugify(raw.get("name", "strategy")),
                "name": raw.get("name") or raw.get("strategy_name", "Unnamed Strategy"),
                "aliases": raw.get("aliases", []),
                "family": raw.get("family", "Unclassified"),
                "category": raw.get("category", "Unclassified"),
                "description": raw.get("description", ""),
                "objective": raw.get("objective", ""),
                "horizon_bucket": raw.get("horizon_bucket"),
                "typical_holding_months": raw.get("typical_holding_months"),
                "typical_holding_period": raw.get("typical_holding_period"),
                "signal_lifespan": raw.get("signal_lifespan"),
                "trading_frequency": raw.get("trading_frequency"),
                "rebalance_frequency": raw.get("rebalance_frequency") or raw.get("trading_frequency"),
                "expected_recovery_period": raw.get("expected_recovery_period"),
                "timing_sensitivity": raw.get("timing_sensitivity"),
                "required_data": raw.get("required_data", []),
                "screening_rules": raw.get("screening_rules", []),
                "ranking_factors": raw.get("ranking_factors", []),
                "entry_conditions": raw.get("entry_conditions", ""),
                "exit_conditions": raw.get("exit_conditions", ""),
                "position_sizing": raw.get("position_sizing", ""),
                "risk_management": raw.get("risk_management", []),
                "limitations": raw.get("limitations", []),
                "suitable_market_regimes": raw.get("suitable_market_regimes", []),
                "references": raw.get("references", []),
                "source_payload": raw,
                "portfolio_direction": raw.get("portfolio_direction") or _infer_direction(raw),
                "approval_status": raw.get("approval_status", "approved"),
            }
            strategy = StrategyDefinition.model_validate(normalized)
            if include_pending or strategy.approval_status == "approved":
                strategies.append(strategy)
        return strategies

    def readiness_table(
        self,
        available_columns: Iterable[str],
        strategies: Iterable[StrategyDefinition] | None = None,
    ) -> pd.DataFrame:
        available = set(available_columns)
        rows = []
        for strategy in strategies or self.load():
            required = set(strategy.required_data)
            required.update(rule.field for rule in strategy.screening_rules)
            required.update(factor.field for factor in strategy.ranking_factors)
            missing = sorted(required - available)
            rows.append(
                {
                    "strategy_id": strategy.id,
                    "strategy_name": strategy.name,
                    "family": strategy.family,
                    "existing_bucket": strategy.horizon_bucket,
                    "required_field_count": len(required),
                    "available_field_count": len(required) - len(missing),
                    "missing_fields": ", ".join(missing),
                    "status": "BACKTEST_READY" if not missing and strategy.ranking_factors else "MISSING_DATA" if missing else "RULES_INCOMPLETE",
                }
            )
        return pd.DataFrame(rows)
