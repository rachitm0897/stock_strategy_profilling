from strategy_lab.backtest.classification import bucket_from_days, effective_horizon


def test_bucket_boundaries():
    assert bucket_from_days(21) == "Now"
    assert bucket_from_days(22) == "Hurry"
    assert bucket_from_days(63) == "Hurry"
    assert bucket_from_days(64) == "Fast"
    assert bucket_from_days(252) == "Fast"
    assert bucket_from_days(253) == "Build"
    assert bucket_from_days(756) == "Build"
    assert bucket_from_days(757) == "Grow"
    assert bucket_from_days(1764) == "Grow"
    assert bucket_from_days(1765) == "Compound"


def test_effective_horizon_is_geometric():
    metrics = {
        "median_holding_days": 21,
        "signal_half_life_days": 21,
        "rebalance_interval_days": 21,
        "entry_delay_tolerance_days": 21,
    }
    weights = {key: 0.25 for key in metrics}
    assert round(effective_horizon(metrics, weights), 8) == 21
