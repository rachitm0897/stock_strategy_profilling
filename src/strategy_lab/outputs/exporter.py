from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from strategy_lab.config import ProjectConfig
from strategy_lab.data.storage import write_json
from strategy_lab.strategies.catalog import StrategyCatalog


def _json_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    if pd.isna(value) if not isinstance(value, (dict, list, tuple, str)) else False:
        return None
    return value


class ResultExporter:
    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        self.outputs = config.path("outputs")

    @staticmethod
    def _safe_frame(path: Path) -> pd.DataFrame:
        if path.suffix == ".parquet" and path.exists():
            return pd.read_parquet(path)
        if path.exists():
            return pd.read_csv(path)
        return pd.DataFrame()

    def export_excel(self, destination: Path | None = None) -> Path:
        destination = destination or self.outputs / "strategy_classification_results.xlsx"
        results = self._safe_frame(self.outputs / "strategy_results.parquet")
        statuses = self._safe_frame(self.outputs / "strategy_statuses.csv")
        readiness = self._safe_frame(self.outputs / "strategy_readiness.csv")
        availability = self._safe_frame(self.outputs / "data_availability.csv")
        catalogue = pd.read_csv(self.config.path("strategy_catalogue_csv"))

        with pd.ExcelWriter(destination, engine="xlsxwriter") as writer:
            workbook = writer.book
            title_format = workbook.add_format(
                {"bold": True, "font_color": "white", "bg_color": "#17365D", "font_size": 14, "align": "left"}
            )
            header_format = workbook.add_format(
                {"bold": True, "font_color": "white", "bg_color": "#1F4E78", "border": 1, "text_wrap": True}
            )
            percent_format = workbook.add_format({"num_format": "0.00%;[Red](0.00%);-"})
            decimal_format = workbook.add_format({"num_format": "0.00;[Red](0.00);-"})
            score_format = workbook.add_format({"num_format": "0.0", "align": "center"})

            sheets = {
                "Results": results,
                "Catalogue": catalogue,
                "Readiness": readiness,
                "Statuses": statuses,
                "Data Availability": availability,
            }
            for sheet_name, frame in sheets.items():
                frame.to_excel(writer, sheet_name=sheet_name, index=False, startrow=2)
                worksheet = writer.sheets[sheet_name]
                worksheet.hide_gridlines(2)
                worksheet.freeze_panes(3, 2)
                worksheet.merge_range(0, 0, 0, max(0, len(frame.columns) - 1), sheet_name, title_format)
                for column_index, column_name in enumerate(frame.columns):
                    worksheet.write(2, column_index, column_name, header_format)
                    width = min(40, max(12, len(str(column_name)) + 2))
                    worksheet.set_column(column_index, column_index, width)
                if not frame.empty:
                    worksheet.autofilter(2, 0, len(frame) + 2, max(0, len(frame.columns) - 1))
                    for column_index, column_name in enumerate(frame.columns):
                        lower = str(column_name).lower()
                        if any(token in lower for token in ("return", "drawdown", "volatility", "deviation", "loss", "rate", "yield")):
                            worksheet.set_column(column_index, column_index, 16, percent_format)
                        elif "score" in lower or "confidence" in lower:
                            worksheet.set_column(column_index, column_index, 16, score_format)
                        elif frame[column_name].dtype.kind in "f":
                            worksheet.set_column(column_index, column_index, 14, decimal_format)

            summary = workbook.add_worksheet("Dashboard")
            summary.hide_gridlines(2)
            summary.set_column("A:A", 28)
            summary.set_column("B:B", 18)
            summary.merge_range("A1:H1", "49-Stock Strategy Classification Prototype", title_format)
            summary.write("A3", "Metric", header_format)
            summary.write("B3", "Value", header_format)
            metrics = [
                ("Catalogue strategies", len(catalogue)),
                ("Backtested variants", len(results)),
                ("Unsupported / failed variants", len(statuses)),
                ("Backtest-ready strategies", int((readiness.get("status") == "BACKTEST_READY").sum()) if not readiness.empty else 0),
                ("Median Risk-Return Score", float(results.get("risk_return_score", pd.Series(dtype=float)).median()) if not results.empty else np.nan),
            ]
            for row_index, (label, value) in enumerate(metrics, start=3):
                summary.write(row_index, 0, label)
                summary.write(row_index, 1, value)

            if not results.empty and "horizon_bucket" in results:
                bucket_counts = results["horizon_bucket"].value_counts().reindex(
                    ["Now", "Hurry", "Fast", "Build", "Grow", "Compound"], fill_value=0
                )
                summary.write("D3", "Bucket", header_format)
                summary.write("E3", "Count", header_format)
                for row_offset, (bucket, count) in enumerate(bucket_counts.items(), start=3):
                    summary.write(row_offset, 3, bucket)
                    summary.write(row_offset, 4, int(count))
                chart = workbook.add_chart({"type": "column"})
                chart.add_series(
                    {
                        "name": "Strategies",
                        "categories": "=Dashboard!$D$4:$D$9",
                        "values": "=Dashboard!$E$4:$E$9",
                    }
                )
                chart.set_title({"name": "Backtested Variants by Horizon"})
                chart.set_legend({"none": True})
                summary.insert_chart("D11", chart, {"x_scale": 1.2, "y_scale": 1.1})

        return destination

    def export_combined_json(self, destination: Path | None = None) -> Path:
        destination = destination or self.outputs / "strategy_results_combined.json"
        results = self._safe_frame(self.outputs / "strategy_results.parquet")
        statuses = self._safe_frame(self.outputs / "strategy_statuses.csv")
        catalogue = {strategy.id: strategy.model_dump(mode="json") for strategy in StrategyCatalog(self.config).load(include_pending=True)}
        records: list[dict[str, Any]] = []
        if not results.empty:
            for _, row in results.iterrows():
                strategy_id = str(row["strategy_id"])
                records.append(
                    {
                        "strategy": catalogue.get(strategy_id, {}),
                        "portfolio_variant": row.get("portfolio_variant"),
                        "status": row.get("status"),
                        "metrics": {
                            key: _json_scalar(value)
                            for key, value in row.items()
                            if key not in {"strategy_id", "strategy_name", "family", "category", "portfolio_variant", "status"}
                        },
                    }
                )
        payload = {
            "project": self.config.get("project", "name"),
            "universe_size": 49,
            "generated_at": pd.Timestamp.utcnow().isoformat(),
            "catalogue": list(catalogue.values()),
            "records": records,
            "non_backtested": statuses.replace({np.nan: None}).to_dict(orient="records") if not statuses.empty else [],
        }
        write_json(destination, payload)
        return destination

    def export_strategy_definition_jsons(self) -> Path:
        destination = self.outputs / "strategy_json" / "definitions"
        destination.mkdir(parents=True, exist_ok=True)
        for strategy in StrategyCatalog(self.config).load(include_pending=True):
            write_json(destination / f"{strategy.id}.json", strategy.model_dump(mode="json"))
        return destination

    def run(self) -> tuple[Path, Path]:
        self.export_strategy_definition_jsons()
        excel = self.export_excel()
        combined_json = self.export_combined_json()
        self.export_excel(self.outputs / "excel" / excel.name)
        self.export_combined_json(self.outputs / "combined" / combined_json.name)
        return excel, combined_json
