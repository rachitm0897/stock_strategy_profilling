from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from strategy_lab.config import ProjectConfig, ensure_project_directories
from strategy_lab.data.storage import write_json


def candidate_root(config: ProjectConfig) -> Path:
    ensure_project_directories(config)
    return config.root / "catalogue"


def pending_dir(config: ProjectConfig) -> Path:
    return candidate_root(config) / "candidates"


def approved_dir(config: ProjectConfig) -> Path:
    return candidate_root(config) / "approved"


def rejected_dir(config: ProjectConfig) -> Path:
    return candidate_root(config) / "rejected"


def legacy_pending_dir(config: ProjectConfig) -> Path:
    return config.path("outputs") / "discovery_pending"


def legacy_approved_dir(config: ProjectConfig) -> Path:
    return config.path("outputs") / "discovery_approved"


def _read(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _candidate_path(record: dict[str, Any]) -> Path:
    return Path(record["_path"])


def _load_from_dirs(directories: list[Path]) -> list[dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for directory in directories:
        if not directory.exists():
            continue
        for path in sorted(directory.glob("*.json")):
            payload = _read(path)
            record_id = str(payload.get("id") or path.stem)
            payload["_path"] = str(path)
            records[record_id] = payload
    return list(records.values())


def list_pending(config: ProjectConfig) -> list[dict[str, Any]]:
    records = _load_from_dirs([pending_dir(config), legacy_pending_dir(config)])
    return [
        record
        for record in records
        if str(record.get("status", "")).upper() in {"PENDING_REVIEW", "DUPLICATE", "EXTRACTION_ERROR"}
    ]


def list_approved(config: ProjectConfig) -> list[dict[str, Any]]:
    records = _load_from_dirs([approved_dir(config), legacy_approved_dir(config)])
    return [record for record in records if str(record.get("status", "")).upper() == "APPROVED"]


def list_rejected(config: ProjectConfig) -> list[dict[str, Any]]:
    return _load_from_dirs([rejected_dir(config)])


def write_candidate(path: str | Path, payload: dict[str, Any]) -> Path:
    destination = Path(path)
    write_json(destination, payload)
    return destination


def approve_candidate(config: ProjectConfig, pending_path: str, note: str = "") -> Path:
    source = Path(pending_path)
    payload = _read(source)
    payload["status"] = "APPROVED"
    payload["approval"] = {
        "approved": True,
        "reviewer_note": note,
        "reviewed_at": datetime.now(UTC).isoformat(),
    }
    destination = approved_dir(config) / source.name
    write_json(destination, payload)
    source.unlink(missing_ok=True)
    return destination


def reject_candidate(config: ProjectConfig, candidate_path: str, note: str = "") -> Path:
    source = Path(candidate_path)
    payload = _read(source)
    payload["status"] = "REJECTED"
    payload["approval"] = {
        "approved": False,
        "reviewer_note": note,
        "reviewed_at": datetime.now(UTC).isoformat(),
    }
    destination = rejected_dir(config) / source.name
    write_json(destination, payload)
    source.unlink(missing_ok=True)
    return destination


def mark_duplicate(config: ProjectConfig, candidate_path: str, note: str = "") -> Path:
    source = Path(candidate_path)
    payload = _read(source)
    payload["status"] = "DUPLICATE"
    payload.setdefault("approval", {})["reviewer_note"] = note
    payload["duplicate_marked_at"] = datetime.now(UTC).isoformat()
    write_json(source, payload)
    return source


def save_reviewer_note(candidate_path: str, note: str) -> Path:
    source = Path(candidate_path)
    payload = _read(source)
    payload.setdefault("approval", {})["reviewer_note"] = note
    payload["approval"]["note_saved_at"] = datetime.now(UTC).isoformat()
    write_json(source, payload)
    return source


def update_candidate_fields(candidate_path: str, fields: dict[str, Any], note: str = "") -> Path:
    source = Path(candidate_path)
    payload = _read(source)
    candidate = payload.setdefault("candidate", {})
    candidate.update(fields)
    payload.setdefault("review_edits", []).append(
        {
            "edited_at": datetime.now(UTC).isoformat(),
            "fields": sorted(fields),
            "note": note,
        }
    )
    write_json(source, payload)
    return source


def mark_processed(candidate_path: str, strategy_id: str, result_summary: dict[str, Any]) -> Path:
    source = Path(candidate_path)
    payload = _read(source)
    payload["status"] = "PROCESSED"
    payload["processed_at"] = datetime.now(UTC).isoformat()
    payload["processed_strategy_id"] = strategy_id
    payload["processing_result"] = result_summary
    write_json(source, payload)
    return source


def mark_failed(candidate_path: str, reason: str, warnings: list[str] | None = None) -> Path:
    source = Path(candidate_path)
    payload = _read(source)
    payload["status"] = "FAILED"
    payload["failed_at"] = datetime.now(UTC).isoformat()
    payload["failure_reason"] = reason
    payload["validation_warnings"] = warnings or []
    write_json(source, payload)
    return source


def promote_approved_candidates(config: ProjectConfig) -> int:
    """Deprecated compatibility hook.

    Approval no longer mutates the permanent catalogue. Use
    strategy_lab.discovery.processing.process_approved_candidates instead.
    """

    return 0
