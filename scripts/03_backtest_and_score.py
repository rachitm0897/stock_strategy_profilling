from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from strategy_lab.backtest.runner import BacktestPipeline
from strategy_lab.config import load_config
from strategy_lab.outputs.exporter import ResultExporter


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backtest, classify and score the current strategy catalogue.")
    parser.add_argument("--limit", type=int, default=None, help="Optional strategy limit for a quick test.")
    args = parser.parse_args()
    config = load_config(ROOT)
    results, statuses = BacktestPipeline(config).run(strategy_limit=args.limit)
    excel, combined_json = ResultExporter(config).run()
    print(f"\nBacktested variants: {len(results)}")
    print(f"Unsupported or failed variants: {len(statuses)}")
    print(f"Excel: {excel}")
    print(f"JSON: {combined_json}")
