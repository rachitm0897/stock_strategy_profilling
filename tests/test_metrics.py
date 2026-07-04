import numpy as np
import pandas as pd

from strategy_lab.backtest.metrics import calculate_metrics


def test_metrics_are_numeric():
    rng = np.random.default_rng(4)
    returns = rng.normal(0.0004, 0.01, 500)
    frame = pd.DataFrame(
        {
            "date": pd.bdate_range("2022-01-01", periods=500),
            "gross_return": returns + 0.0001,
            "transaction_cost": 0.0001,
            "net_return": returns,
            "turnover": 0.1,
            "equal_weight_benchmark": rng.normal(0.0002, 0.009, 500),
            "spy_return": rng.normal(0.0002, 0.009, 500),
        }
    )
    trades = pd.DataFrame({"trade_return": [0.1, -0.05, 0.03], "holding_days": [20, 20, 20]})
    metrics = calculate_metrics(frame, trades, horizon_days=21, annual_risk_free_rate=0.03)
    assert metrics["observation_days"] == 500
    assert np.isfinite(metrics["annualized_volatility"])
    assert np.isfinite(metrics["total_return"])
    assert metrics["annualized_return"] == metrics["net_annualized_return"]
