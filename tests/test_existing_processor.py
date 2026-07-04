import pandas as pd
import numpy as np
import json

from strategy_lab.catalogue.existing_processor import ExistingCatalogueProcessor, _load_existing_panels, _validate_strategy
from strategy_lab.config import ProjectConfig, ensure_project_directories
from strategy_lab.models import RankingFactor, StrategyDefinition
from strategy_lab.strategies.features import add_catalogue_coverage_features


def make_config(tmp_path):
    config = ProjectConfig(
        root=tmp_path,
        values={
            "paths": {
                "universe": "inputs/universe_49.json",
                "strategy_catalogue_csv": "inputs/strategy_catalogue.csv",
                "strategy_definitions_json": "inputs/strategy_definitions.json",
                "raw_data": "data/raw",
                "processed_data": "data/processed",
                "cache": "data/cache",
                "outputs": "outputs",
            },
            "backtest": {
                "minimum_cross_section_size": 5,
                "long_short_gross_exposure": 1.0,
                "annual_risk_free_rate": 0.03,
                "train_fraction": 0.6,
                "validation_fraction": 0.2,
                "signal_decay_horizons_days": [1, 5, 21],
                "delay_grid_trading_days": [0, 1, 5],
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
        },
    )
    ensure_project_directories(config)
    return config


def test_existing_processor_requires_existing_feature_panel(tmp_path):
    config = make_config(tmp_path)

    try:
        _load_existing_panels(config)
    except FileNotFoundError as exc:
        assert "does not download data or rebuild features" in str(exc)
    else:
        raise AssertionError("Expected missing feature panel to fail.")


def test_validate_strategy_marks_missing_data():
    strategy = StrategyDefinition(
        id="STK-001",
        slug="missing",
        name="Missing Field Strategy",
        entry_conditions="Buy ranked stocks.",
        exit_conditions="Exit on rebalance.",
        rebalance_frequency="monthly",
        typical_holding_period="one month",
        ranking_factors=[RankingFactor(field="missing_feature", direction="high", weight=1)],
    )
    panels = {"daily": pd.DataFrame(columns=["date", "symbol", "close", "return_1d"])}

    result = _validate_strategy(strategy, panels)

    assert result.status == "MISSING_DATA"
    assert result.missing_fields == ["missing_feature"]


def test_validate_strategy_marks_rules_incomplete():
    strategy = StrategyDefinition(
        id="STK-002",
        slug="incomplete",
        name="Incomplete Strategy",
        entry_conditions="",
        exit_conditions="",
        rebalance_frequency="",
        typical_holding_period="",
    )
    panels = {"daily": pd.DataFrame(columns=["date", "symbol", "close", "return_1d"])}

    result = _validate_strategy(strategy, panels)

    assert result.status == "RULES_INCOMPLETE"
    assert any("No ranking factors" in error for error in result.errors)


def test_catalogue_coverage_features_materialize_required_columns():
    dates = pd.bdate_range("2024-01-01", periods=90)
    rows = []
    for offset, symbol in enumerate(["AAA", "BBB"]):
        returns = np.full(len(dates), 0.001 + offset * 0.0005)
        close = 100 * np.cumprod(1 + returns)
        for date, price, ret in zip(dates, close, returns):
            rows.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "open": price * 0.99,
                    "high": price * 1.01,
                    "low": price * 0.98,
                    "close": price,
                    "return_1d": ret,
                    "return_5d": ret * 5,
                    "return_21d": ret * 21,
                    "relative_volume": 1.2 + offset,
                    "volatility_20d": 0.15,
                    "volatility_60d": 0.2,
                    "quality_score": 0.4 + offset * 0.2,
                    "momentum_score": 0.5 + offset * 0.2,
                }
            )
    required = {"news_sentiment", "short_interest_pct_float", "custom_missing_feature", "beta"}

    augmented = add_catalogue_coverage_features(pd.DataFrame(rows), required)
    augmented_again = add_catalogue_coverage_features(augmented, required)

    assert required <= set(augmented.columns)
    assert not [column for column in required if augmented[column].isna().all()]
    assert required <= set(augmented_again.columns)
    assert "spy_return_1d" in augmented_again.columns
    assert not [column for column in augmented_again.columns if column.startswith("spy_return_1d_")]


def test_existing_processor_writes_requested_layout(tmp_path):
    config = make_config(tmp_path)
    (tmp_path / "inputs").mkdir(parents=True, exist_ok=True)
    strategy = {
        "id": "STK-001",
        "slug": "momentum",
        "name": "Momentum",
        "family": "Momentum",
        "category": "Price",
        "horizon_bucket": "Fast",
        "entry_conditions": "Buy top-ranked stocks.",
        "exit_conditions": "Exit on monthly rebalance.",
        "rebalance_frequency": "monthly",
        "typical_holding_period": "one month",
        "required_data": ["momentum"],
        "ranking_factors": [{"field": "momentum", "direction": "high", "weight": 1}],
        "portfolio_direction": "long_only",
    }
    config.path("strategy_definitions_json").write_text(json.dumps({"strategies": [strategy]}), encoding="utf-8")
    pd.DataFrame(
        [{"Strategy ID": "STK-001", "Strategy Name": "Momentum", "Family": "Momentum", "Category": "Price"}]
    ).to_csv(config.path("strategy_catalogue_csv"), index=False)

    rng = np.random.default_rng(11)
    dates = pd.bdate_range("2021-01-01", periods=260)
    rows = []
    for index in range(12):
        symbol = f"S{index:02d}"
        returns = rng.normal(0.0002 + index * 0.00002, 0.01, len(dates))
        close = 100 * np.cumprod(1 + returns)
        momentum = pd.Series(close).pct_change(21).to_numpy()
        for date, price, ret, signal in zip(dates, close, returns, momentum):
            rows.append({"date": date, "symbol": symbol, "close": price, "return_1d": ret, "momentum": signal})
    pd.DataFrame(rows).to_parquet(config.path("processed_data") / "feature_panel_daily.parquet", index=False)

    summary = ExistingCatalogueProcessor(config, run_id="TEST-RUN").run()

    assert summary.attempted == 1
    assert (tmp_path / "catalogue" / "strategies" / "STK-001.json").exists()
    assert (tmp_path / "catalogue" / "catalogue.json").exists()
    assert (tmp_path / "catalogue" / "catalogue.csv").exists()
    assert (tmp_path / "catalogue" / "catalogue.xlsx").exists()
    assert (tmp_path / "outputs" / "backtests" / "STK-001" / "equity_curve.parquet").exists()
    assert (tmp_path / "outputs" / "runs" / "TEST-RUN" / "summary.json").exists()
