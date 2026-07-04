from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from strategy_lab.config import load_config
from strategy_lab.discovery.orchestrator import DiscoveryPipeline


if __name__ == "__main__":
    config = load_config(ROOT)
    candidates = DiscoveryPipeline(config).run()
    print(f"\nCandidate files written: {len(candidates)}")
    print(f"Review them in: {config.path('outputs') / 'discovery_pending'}")
