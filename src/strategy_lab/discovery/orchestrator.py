from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from typing import Any

from strategy_lab.config import ProjectConfig
from strategy_lab.data.storage import write_json
from strategy_lab.discovery.dedup import find_duplicate
from strategy_lab.discovery.llm import StrategyExtractor
from strategy_lab.discovery.sources import ResearchRecord, build_sources
from strategy_lab.progress import ProgressReporter
from strategy_lab.strategies.catalog import StrategyCatalog


class DiscoveryPipeline:
    def __init__(self, config: ProjectConfig, progress: ProgressReporter | None = None) -> None:
        self.config = config
        self.progress = progress or ProgressReporter()
        self.settings = config.get("strategy_discovery")
        self.outputs = config.path("outputs")
        self.sources = build_sources(list(self.settings.get("sources", [])))
        self.extractor = StrategyExtractor(model=str(self.settings.get("model", "gpt-4o-mini")))
        self.existing = StrategyCatalog(config).load(include_pending=True)

    @staticmethod
    def _record_key(record: ResearchRecord) -> str:
        raw = record.external_id or record.url or record.title
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]

    def run(self) -> list[dict[str, Any]]:
        queries = list(self.settings.get("queries", []))
        max_results = int(self.settings.get("max_results_per_query_per_source", 10))
        records: dict[str, ResearchRecord] = {}
        source_jobs = len(queries) * len(self.sources)
        job = 0
        for query in queries:
            for source in self.sources:
                job += 1
                self.progress.update("discovery_search", job, source_jobs, f"{source.__class__.__name__}: {query}")
                try:
                    for record in source.search(query, max_results):
                        if record.title and (record.abstract or record.url):
                            records[self._record_key(record)] = record
                except Exception as exc:
                    error_path = self.outputs / "logs" / "discovery_errors.log"
                    with error_path.open("a", encoding="utf-8") as handle:
                        handle.write(f"{datetime.now(UTC).isoformat()} | {source.__class__.__name__} | {query} | {exc}\n")

        outputs: list[dict[str, Any]] = []
        threshold = float(self.settings.get("duplicate_similarity_threshold", 88))
        for index, (key, record) in enumerate(records.items(), start=1):
            self.progress.update("llm_extract", index, len(records), record.title)
            try:
                candidate = self.extractor.extract(record)
                duplicate, duplicate_score = find_duplicate(candidate, self.existing, threshold)
                payload = {
                    "id": f"DISC-{key}",
                    "status": "DUPLICATE" if duplicate else "PENDING_REVIEW",
                    "created_at": datetime.now(UTC).isoformat(),
                    "source_record": record.to_dict(),
                    "candidate": candidate.model_dump(mode="json"),
                    "duplicate_match": (
                        {"strategy_id": duplicate.id, "strategy_name": duplicate.name, "score": duplicate_score}
                        if duplicate
                        else {"score": duplicate_score}
                    ),
                    "approval": {"approved": False, "reviewer_note": ""},
                }
                write_json(self.outputs / "discovery_pending" / f"DISC-{key}.json", payload)
                outputs.append(payload)
            except Exception as exc:
                payload = {
                    "id": f"DISC-{key}",
                    "status": "EXTRACTION_ERROR",
                    "source_record": record.to_dict(),
                    "error": str(exc),
                }
                write_json(self.outputs / "discovery_pending" / f"DISC-{key}.json", payload)
                outputs.append(payload)
        return outputs
