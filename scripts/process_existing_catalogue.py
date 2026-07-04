from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from strategy_lab.catalogue.existing_processor import ExistingCatalogueProcessor, configure_run_logger
from strategy_lab.config import load_config


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Process the existing strategy catalogue using already downloaded Finnhub data "
            "and already generated feature panels."
        )
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional smoke-test limit. Omit to process all strategies.")
    parser.add_argument("--run-id", default=None, help="Optional run ID. Defaults to a UTC timestamp.")
    args = parser.parse_args()

    config = load_config(ROOT)
    run_id = args.run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = config.path("outputs") / "runs" / run_id
    logger = configure_run_logger(run_dir / "run.log")
    processor = ExistingCatalogueProcessor(config, run_id=run_id, logger=logger)
    summary = processor.run(limit=args.limit)
    print("\nExisting catalogue processing complete")
    print(f"Run ID: {summary.run_id}")
    print(f"Strategies attempted: {summary.attempted}")
    print(f"Strategies backtested: {summary.backtested}")
    print(f"Strategies failed/not testable: {summary.failed}")
    print(f"Backtested variants: {summary.variants_backtested}")
    print(f"Catalogue JSON: {summary.output_catalogue}")
    print(f"Catalogue Excel: {summary.output_excel}")
    print(f"Failures CSV: {summary.failures_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
