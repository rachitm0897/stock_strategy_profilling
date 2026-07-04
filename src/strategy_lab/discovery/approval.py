from __future__ import annotations

import json
import shutil
import re
from datetime import UTC, datetime
from pathlib import Path

from strategy_lab.config import ProjectConfig
from strategy_lab.data.storage import write_json


def list_pending(config: ProjectConfig) -> list[dict]:
    pending_dir = config.path("outputs") / "discovery_pending"
    records = []
    for path in sorted(pending_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["_path"] = str(path)
        records.append(payload)
    return records


def approve_candidate(config: ProjectConfig, pending_path: str, note: str = "") -> Path:
    source = Path(pending_path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["status"] = "APPROVED"
    payload["approval"] = {
        "approved": True,
        "reviewer_note": note,
        "reviewed_at": datetime.now(UTC).isoformat(),
    }
    destination = config.path("outputs") / "discovery_approved" / source.name
    write_json(destination, payload)
    source.unlink(missing_ok=True)
    return destination


def reject_candidate(config: ProjectConfig, pending_path: str, note: str = "") -> Path:
    source = Path(pending_path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["status"] = "REJECTED"
    payload["approval"] = {
        "approved": False,
        "reviewer_note": note,
        "reviewed_at": datetime.now(UTC).isoformat(),
    }
    destination = config.path("outputs") / "discovery_approved" / source.name.replace(".json", "__rejected.json")
    write_json(destination, payload)
    source.unlink(missing_ok=True)
    return destination


def promote_approved_candidates(config: ProjectConfig) -> int:
    catalogue_path = config.path("strategy_definitions_json")
    catalogue = json.loads(catalogue_path.read_text(encoding="utf-8"))
    strategies = catalogue.setdefault("strategies", [])
    existing_names = {str(item.get("name", "")).strip().lower() for item in strategies}
    existing_ids = {str(item.get("id", "")) for item in strategies}
    approved_dir = config.path("outputs") / "discovery_approved"
    promoted = 0

    numeric_ids = []
    for strategy_id in existing_ids:
        if strategy_id.startswith("STK-") and strategy_id[4:].isdigit():
            numeric_ids.append(int(strategy_id[4:]))
    next_id = max(numeric_ids, default=0) + 1

    for path in sorted(approved_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") != "APPROVED" or payload.get("promoted_at"):
            continue
        candidate = payload.get("candidate", {})
        name = str(candidate.get("name", "")).strip()
        if not name or name.lower() in existing_names:
            payload["promoted_at"] = datetime.now(UTC).isoformat()
            payload["promotion_note"] = "Skipped because the strategy name already exists."
            write_json(path, payload)
            continue
        strategy_id = f"STK-{next_id:03d}"
        next_id += 1
        strategy = {
            "id": strategy_id,
            "slug": re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_"),
            "name": name,
            "aliases": candidate.get("aliases", []),
            "family": candidate.get("family", "Discovered"),
            "category": candidate.get("category", "Discovered"),
            "asset_scope": "Individual common stocks only",
            "description": candidate.get("description", ""),
            "objective": candidate.get("objective", ""),
            "required_data": candidate.get("required_data", []),
            "screening_rules": candidate.get("screening_rules", []),
            "ranking_factors": candidate.get("ranking_factors", []),
            "entry_conditions": candidate.get("entry_conditions", ""),
            "exit_conditions": candidate.get("exit_conditions", ""),
            "rebalance_frequency": candidate.get("rebalance_frequency", ""),
            "typical_holding_period": candidate.get("expected_holding_period", ""),
            "portfolio_direction": candidate.get("portfolio_direction", "both"),
            "risk_management": candidate.get("risk_management", []),
            "limitations": candidate.get("limitations", []),
            "references": [
                {
                    "title": candidate.get("source_title") or payload.get("source_record", {}).get("title"),
                    "url": candidate.get("source_url") or payload.get("source_record", {}).get("url"),
                }
            ],
            "approval_status": "approved",
            "discovery_metadata": {
                "source": payload.get("source_record", {}),
                "extraction_confidence_0_to_100": candidate.get("extraction_confidence_0_to_100"),
                "inferred_fields": candidate.get("inferred_fields", []),
            },
        }
        strategies.append(strategy)
        existing_names.add(name.lower())
        payload["promoted_at"] = datetime.now(UTC).isoformat()
        payload["promoted_strategy_id"] = strategy_id
        write_json(path, payload)
        promoted += 1

    if promoted:
        catalogue["scope"]["strategy_count"] = len(strategies)
        catalogue["generated_on"] = datetime.now(UTC).date().isoformat()
        write_json(catalogue_path, catalogue)
    return promoted
