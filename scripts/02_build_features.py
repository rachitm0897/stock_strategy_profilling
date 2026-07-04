from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from strategy_lab.config import load_config
from strategy_lab.strategies.features import FeatureBuilder


if __name__ == "__main__":
    config = load_config(ROOT)
    builder = FeatureBuilder(config)
    daily = builder.build("daily")
    print(f"Daily feature rows: {len(daily):,}")
    hourly_dir = config.path("raw_data") / "hourly"
    if hourly_dir.exists() and any(hourly_dir.glob("*.parquet")):
        hourly = builder.build("hourly")
        print(f"Hourly feature rows: {len(hourly):,}")
