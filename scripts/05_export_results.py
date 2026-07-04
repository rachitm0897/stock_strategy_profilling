from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from strategy_lab.config import load_config
from strategy_lab.outputs.exporter import ResultExporter


if __name__ == "__main__":
    config = load_config(ROOT)
    excel, combined_json = ResultExporter(config).run()
    print(excel)
    print(combined_json)
