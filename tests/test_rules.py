import pandas as pd

from strategy_lab.models import RankingFactor, Rule, StrategyDefinition
from strategy_lab.strategies.rules import score_cross_section


def test_screen_and_rank():
    frame = pd.DataFrame(
        {
            "date": pd.Timestamp("2025-01-01"),
            "symbol": ["A", "B", "C", "D"],
            "momentum": [0.4, 0.3, -0.1, 0.2],
            "liquidity": [10, 20, 30, 40],
        }
    )
    strategy = StrategyDefinition(
        id="TEST",
        slug="test",
        name="Test",
        screening_rules=[Rule(field="liquidity", op=">=", value=20)],
        ranking_factors=[RankingFactor(field="momentum", direction="high", weight=1)],
    )
    result = score_cross_section(frame, strategy)
    assert result.iloc[0]["symbol"] == "B"
    assert "A" not in result["symbol"].tolist()
