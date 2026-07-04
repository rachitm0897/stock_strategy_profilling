from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from strategy_lab.config import load_config
from strategy_lab.strategies.catalog import StrategyCatalog


if __name__ == "__main__":
    config = load_config(ROOT)
    checks = {
        "FINNHUB_API_KEY": bool(os.getenv("FINNHUB_API_KEY")),
        "OPENAI_API_KEY": bool(os.getenv("OPENAI_API_KEY")),
        "Universe file": config.path("universe").exists(),
        "Strategy JSON": config.path("strategy_definitions_json").exists(),
        "Strategy CSV": config.path("strategy_catalogue_csv").exists(),
    }
    universe = json.loads(config.path("universe").read_text(encoding="utf-8"))
    strategies = StrategyCatalog(config).load()
    print("Setup validation")
    print("=" * 40)
    for name, passed in checks.items():
        print(f"{'OK' if passed else 'MISSING':8} {name}")
    print(f"\nUniverse stocks: {len(universe.get('symbols', []))}")
    print(f"Strategies: {len(strategies)}")
    if not checks["FINNHUB_API_KEY"] or not checks["OPENAI_API_KEY"]:
        print("\nCopy .env.example to .env and add the missing keys.")
