import json
from pathlib import Path

import pandas as pd

from strategy_lab.config import ProjectConfig, ensure_project_directories
from strategy_lab.dashboard.catalogue_service import CatalogueService
from strategy_lab.discovery.approval import approve_candidate, pending_dir, promote_approved_candidates
from strategy_lab.discovery.processing import process_approved_candidates
from strategy_lab.progress import ProgressReporter


def make_config(tmp_path: Path) -> ProjectConfig:
    values = {
        "paths": {
            "universe": "inputs/universe_49.json",
            "strategy_catalogue_csv": "inputs/strategy_catalogue.csv",
            "strategy_definitions_json": "inputs/strategy_definitions.json",
            "raw_data": "data/raw",
            "processed_data": "data/processed",
            "cache": "data/cache",
            "outputs": "outputs",
        },
        "strategy_discovery": {"duplicate_similarity_threshold": 99},
        "backtest": {
            "run_long_only": True,
            "run_long_short": True,
            "top_n": 2,
            "short_n": 2,
            "transaction_cost_bps_per_side": 10,
            "higher_intraday_cost_bps_per_side": 20,
            "minimum_cross_section_size": 3,
            "long_short_gross_exposure": 1.0,
            "annual_risk_free_rate": 0.03,
            "train_fraction": 0.6,
            "validation_fraction": 0.2,
            "parameter_top_n_grid": [2],
            "cost_stress_bps": [10],
            "signal_decay_horizons_days": [1, 5],
            "delay_grid_trading_days": [0, 1],
        },
        "classification": {
            "effective_horizon_weights": {
                "median_holding_days": 0.6,
                "signal_half_life_days": 0.2,
                "rebalance_interval_days": 0.1,
                "entry_delay_tolerance_days": 0.1,
            },
            "bucket_boundaries_trading_days": {
                "Now": 21,
                "Hurry": 63,
                "Fast": 252,
                "Build": 756,
                "Grow": 1764,
                "Compound": None,
            },
        },
        "scoring": {
            "peer_group_columns": ["horizon_bucket", "portfolio_variant"],
            "return_weights": {"net_annualized_return": 1.0},
            "risk_weights": {"max_drawdown": 1.0},
            "efficiency_weights": {"sharpe_ratio": 1.0},
            "final_weights": {"return_score": 1.0},
        },
    }
    config = ProjectConfig(root=tmp_path, values=values)
    ensure_project_directories(config)
    (tmp_path / "inputs").mkdir(parents=True, exist_ok=True)
    return config


def write_catalogue(config: ProjectConfig, strategies: list[dict]) -> None:
    payload = {"schema_version": "test", "scope": {"strategy_count": len(strategies)}, "strategies": strategies}
    config.path("strategy_definitions_json").write_text(json.dumps(payload), encoding="utf-8")
    rows = [
        {
            "Strategy ID": item["id"],
            "Strategy Name": item["name"],
            "Family": item.get("family", "Test"),
            "Category": item.get("category", "Test"),
            "Horizon Bucket": item.get("horizon_bucket", "Fast"),
            "Required Data Fields": "; ".join(item.get("required_data", [])),
        }
        for item in strategies
    ]
    pd.DataFrame(rows).to_csv(config.path("strategy_catalogue_csv"), index=False)


def base_strategy(strategy_id: str = "STK-001", name: str = "Momentum") -> dict:
    return {
        "id": strategy_id,
        "slug": name.lower(),
        "name": name,
        "family": "Momentum",
        "category": "Price",
        "horizon_bucket": "Fast",
        "description": "Ranks stocks by momentum.",
        "required_data": ["momentum"],
        "ranking_factors": [{"field": "momentum", "direction": "high", "weight": 1}],
        "approval_status": "approved",
    }


def candidate_payload(record_id: str = "DISC-1", name: str = "New Signal") -> dict:
    return {
        "id": record_id,
        "status": "PENDING_REVIEW",
        "source_record": {"source": "openalex", "title": "A paper", "url": "https://example.com"},
        "candidate": {
            "name": name,
            "aliases": [],
            "family": "Momentum",
            "category": "Price",
            "description": "Ranks stocks by a new signal.",
            "objective": "Earn excess returns.",
            "economic_rationale": "Investors underreact.",
            "universe": "US stocks",
            "required_data": ["new_signal"],
            "screening_rules": [],
            "ranking_factors": [{"field": "new_signal", "direction": "high", "weight": 1}],
            "entry_conditions": "Buy high-ranked stocks.",
            "exit_conditions": "Exit on rebalance.",
            "rebalance_frequency": "monthly",
            "expected_holding_period": "one month",
            "portfolio_direction": "long_only",
            "risk_management": [],
            "limitations": [],
            "source_title": "A paper",
            "source_url": "https://example.com",
            "source_year": 2024,
            "extraction_confidence_0_to_100": 75,
            "inferred_fields": [],
        },
        "approval": {"approved": False, "reviewer_note": ""},
    }


def test_existing_catalogue_loads_without_pipeline_results(tmp_path):
    config = make_config(tmp_path)
    write_catalogue(config, [base_strategy(), base_strategy("STK-002", "Value")])

    frame = CatalogueService(config).catalogue_frame()

    assert len(frame) == 2
    assert set(frame["backtest_status"]) == {"NO_RESULT"}
    assert set(frame["catalogue_status"]) == {"existing_catalogue"}


def test_strategy_id_matching_reports_mismatched_results(tmp_path):
    config = make_config(tmp_path)
    write_catalogue(config, [base_strategy()])
    pd.DataFrame(
        [
            {
                "strategy_id": "STK-999",
                "strategy_name": "Missing",
                "portfolio_variant": "long_only",
                "horizon_bucket": "Fast",
                "risk_return_score": 50,
            }
        ]
    ).to_parquet(config.path("outputs") / "strategy_results.parquet", index=False)

    validation = CatalogueService(config).validation()

    assert validation.results_missing_from_json == ["STK-999"]


def test_candidate_approval_status_is_saved_without_catalogue_promotion(tmp_path):
    config = make_config(tmp_path)
    write_catalogue(config, [base_strategy()])
    path = pending_dir(config) / "DISC-1.json"
    path.write_text(json.dumps(candidate_payload()), encoding="utf-8")

    approved_path = approve_candidate(config, str(path), "looks implementable")

    payload = json.loads(approved_path.read_text(encoding="utf-8"))
    assert payload["status"] == "APPROVED"
    assert payload["approval"]["reviewer_note"] == "looks implementable"
    assert not path.exists()
    assert promote_approved_candidates(config) == 0
    catalogue = json.loads(config.path("strategy_definitions_json").read_text(encoding="utf-8"))
    assert len(catalogue["strategies"]) == 1


def test_only_selected_approved_candidates_are_processed_and_failures_do_not_corrupt_catalogue(tmp_path):
    config = make_config(tmp_path)
    write_catalogue(config, [base_strategy()])
    approved = tmp_path / "catalogue" / "approved"
    first = approved / "DISC-1.json"
    second = approved / "DISC-2.json"
    payload_one = candidate_payload("DISC-1", "Signal One")
    payload_one["status"] = "APPROVED"
    payload_two = candidate_payload("DISC-2", "Signal Two")
    payload_two["status"] = "APPROVED"
    first.write_text(json.dumps(payload_one), encoding="utf-8")
    second.write_text(json.dumps(payload_two), encoding="utf-8")

    summary = process_approved_candidates(config, selected_ids={"DISC-1"})

    assert summary.attempted == 1
    assert summary.failed == 1
    assert json.loads(first.read_text(encoding="utf-8"))["status"] == "FAILED"
    assert json.loads(second.read_text(encoding="utf-8"))["status"] == "APPROVED"
    catalogue = json.loads(config.path("strategy_definitions_json").read_text(encoding="utf-8"))
    assert [item["id"] for item in catalogue["strategies"]] == ["STK-001"]


def test_progress_callback_updates_for_each_event():
    events = []
    reporter = ProgressReporter(lambda stage, current, total, message: events.append((stage, current, total, message)))

    reporter.update("backtesting", 1, 3, "STK-001")
    reporter.update("backtesting", 2, 3, "STK-002")

    assert events == [("backtesting", 1, 3, "STK-001"), ("backtesting", 2, 3, "STK-002")]


def test_processed_strategy_appears_in_catalogue_frame(tmp_path):
    config = make_config(tmp_path)
    processed = base_strategy("STK-276", "Processed Signal")
    processed["discovery_metadata"] = {"source": {"source": "openalex"}}
    write_catalogue(config, [base_strategy(), processed])

    frame = CatalogueService(config).catalogue_frame()

    statuses = dict(zip(frame["strategy_id"], frame["catalogue_status"]))
    assert statuses["STK-001"] == "existing_catalogue"
    assert statuses["STK-276"] == "processed"
