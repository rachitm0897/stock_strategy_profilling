from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from strategy_lab.config import load_config
from strategy_lab.data.downloader import DataDownloader


if __name__ == "__main__":
    config = load_config(ROOT)
    report = DataDownloader(config).run()
    print(f"\nFinished. Data availability report: {config.path('outputs') / 'data_availability.csv'}")
    print(report.groupby(["dataset", "status"]).size().to_string())
