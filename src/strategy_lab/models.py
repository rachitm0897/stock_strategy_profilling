from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class Rule(BaseModel):
    field: str
    op: Literal[">=", ">", "<=", "<", "==", "between", "top_pct", "bottom_pct"]
    value: Any
    why: str | None = None


class RankingFactor(BaseModel):
    field: str
    direction: Literal["high", "low"] = "high"
    weight: float = 1.0


class ExtractedRule(BaseModel):
    field: str
    op: Literal[">=", ">", "<=", "<", "==", "between", "top_pct", "bottom_pct"]
    value: str
    why: str = ""


class FieldProvenance(BaseModel):
    field_name: str
    value: str
    source: str
    source_location: str = ""
    confidence: float = Field(ge=0, le=100)
    extracted_or_inferred: Literal["extracted", "inferred"]


class StrategyDefinition(BaseModel):
    id: str
    slug: str
    name: str
    aliases: list[str] = Field(default_factory=list)
    family: str = "Unclassified"
    category: str = "Unclassified"
    description: str = ""
    objective: str = ""
    horizon_bucket: str | None = None
    typical_holding_months: float | None = None
    typical_holding_period: str | None = None
    signal_lifespan: str | None = None
    trading_frequency: str | None = None
    rebalance_frequency: str | None = None
    expected_recovery_period: str | None = None
    timing_sensitivity: str | None = None
    required_data: list[str] = Field(default_factory=list)
    screening_rules: list[Rule] = Field(default_factory=list)
    ranking_factors: list[RankingFactor] = Field(default_factory=list)
    entry_conditions: str = ""
    exit_conditions: str = ""
    position_sizing: str = ""
    risk_management: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    suitable_market_regimes: list[str] = Field(default_factory=list)
    references: list[dict[str, Any]] = Field(default_factory=list)
    source_payload: dict[str, Any] = Field(default_factory=dict)
    portfolio_direction: Literal["long_only", "long_short", "both"] = "both"
    approval_status: Literal["approved", "pending", "rejected"] = "approved"

    @field_validator("typical_holding_months", mode="before")
    @classmethod
    def normalize_months(cls, value: Any) -> float | None:
        if value in (None, ""):
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None


class DiscoveryCandidate(BaseModel):
    name: str
    aliases: list[str] = Field(default_factory=list)
    family: str
    category: str
    description: str
    objective: str
    economic_rationale: str
    universe: str
    required_data: list[str]
    screening_rules: list[ExtractedRule] = Field(default_factory=list)
    ranking_factors: list[RankingFactor] = Field(default_factory=list)
    entry_conditions: str
    exit_conditions: str
    rebalance_frequency: str
    expected_holding_period: str
    portfolio_direction: Literal["long_only", "long_short", "both"]
    risk_management: list[str]
    limitations: list[str]
    source_title: str
    source_url: str | None = None
    source_year: int | None = None
    extraction_confidence_0_to_100: float = Field(ge=0, le=100)
    inferred_fields: list[str] = Field(default_factory=list)
    field_provenance: list[FieldProvenance] = Field(default_factory=list)

    @field_validator("field_provenance", mode="before")
    @classmethod
    def normalize_field_provenance(cls, value: Any) -> list[dict[str, Any]]:
        if not isinstance(value, dict):
            return value or []
        rows = []
        for field_name, payload in value.items():
            if isinstance(payload, dict):
                rows.append({"field_name": field_name, **payload})
            else:
                rows.append(
                    {
                        "field_name": field_name,
                        "value": str(payload),
                        "source": "",
                        "source_location": "",
                        "confidence": 0,
                        "extracted_or_inferred": "inferred",
                    }
                )
        return rows


class BacktestResult(BaseModel):
    strategy_id: str
    strategy_name: str
    portfolio_variant: str
    status: str
    reason: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    metrics: dict[str, float | int | None] = Field(default_factory=dict)
    classification: dict[str, Any] = Field(default_factory=dict)
    scores: dict[str, float | None] = Field(default_factory=dict)
    data_quality: dict[str, Any] = Field(default_factory=dict)
    output_files: dict[str, str] = Field(default_factory=dict)
