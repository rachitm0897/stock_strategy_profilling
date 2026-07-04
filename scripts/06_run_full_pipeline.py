from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from strategy_lab.config import load_config
from strategy_lab.pipeline import FullPipeline


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the full prototype pipeline.")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-discovery", action="store_true")
    parser.add_argument("--skip-features", action="store_true")
    parser.add_argument("--skip-backtest", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Optional strategy limit for a quick smoke run.")
    args = parser.parse_args()

    config = load_config(ROOT)
    summary = FullPipeline(config).run(
        download_data=not args.skip_download,
        discover_strategies=not args.skip_discovery,
        build_features=not args.skip_features,
        backtest=not args.skip_backtest,
        strategy_limit=args.limit,
    )
    print(json.dumps(summary.__dict__, indent=2))
