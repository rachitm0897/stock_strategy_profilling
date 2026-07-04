import numpy as np
import pandas as pd

from strategy_lab.backtest.engine import CrossSectionalBacktester
from strategy_lab.models import RankingFactor, StrategyDefinition


def synthetic_panel():
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2020-01-01", periods=400)
    rows = []
    for index in range(12):
        symbol = f"S{index:02d}"
        returns = rng.normal(0.0002 + index * 0.00002, 0.01, len(dates))
        close = 100 * np.cumprod(1 + returns)
        momentum = pd.Series(close).pct_change(21).to_numpy()
        for date, price, ret, score in zip(dates, close, returns, momentum):
            rows.append(
                {
                    "date": date,
                    "timestamp": date,
                    "symbol": symbol,
                    "close": price,
                    "return_1d": ret,
                    "momentum_1m": score,
                }
            )
    return pd.DataFrame(rows)


def test_engine_generates_returns_and_trades():
    strategy = StrategyDefinition(
        id="TEST",
        slug="momentum",
        name="Momentum",
        horizon_bucket="Fast",
        rebalance_frequency="monthly",
        ranking_factors=[RankingFactor(field="momentum_1m", direction="high", weight=1)],
    )
    engine = CrossSectionalBacktester(synthetic_panel(), top_n=3, short_n=3, minimum_cross_section_size=5)
    output = engine.run(strategy, "long_short")
    assert not output.returns.empty
    assert not output.trades.empty
    assert output.returns["net_return"].notna().all()
