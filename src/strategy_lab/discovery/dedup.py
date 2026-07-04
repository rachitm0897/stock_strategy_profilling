from __future__ import annotations

import json
from pathlib import Path
from typing import Any

try:
    from rapidfuzz.fuzz import token_set_ratio
except ModuleNotFoundError:
    from difflib import SequenceMatcher

    def token_set_ratio(left: str, right: str) -> float:
        left_tokens = set(str(left).lower().split())
        right_tokens = set(str(right).lower().split())
        combined_left = " ".join(sorted(left_tokens))
        combined_right = " ".join(sorted(right_tokens))
        return 100 * SequenceMatcher(None, combined_left, combined_right).ratio()

from strategy_lab.models import DiscoveryCandidate, StrategyDefinition


def rule_fingerprint(candidate: DiscoveryCandidate | StrategyDefinition) -> str:
    fields = sorted(
        {rule.field for rule in candidate.screening_rules}
        | {factor.field for factor in candidate.ranking_factors}
        | set(candidate.required_data)
    )
    return "|".join(fields)


def duplicate_score(candidate: DiscoveryCandidate, existing: StrategyDefinition) -> float:
    name_score = token_set_ratio(candidate.name, existing.name)
    alias_score = max(
        [token_set_ratio(candidate.name, alias) for alias in existing.aliases] + [0]
    )
    fingerprint_score = token_set_ratio(rule_fingerprint(candidate), rule_fingerprint(existing))
    description_score = token_set_ratio(candidate.description, existing.description)
    return 0.45 * max(name_score, alias_score) + 0.35 * fingerprint_score + 0.20 * description_score


def find_duplicate(
    candidate: DiscoveryCandidate,
    existing: list[StrategyDefinition],
    threshold: float,
) -> tuple[StrategyDefinition | None, float]:
    if not existing:
        return None, 0.0
    scored = [(strategy, duplicate_score(candidate, strategy)) for strategy in existing]
    best, score = max(scored, key=lambda item: item[1])
    return (best, score) if score >= threshold else (None, score)
