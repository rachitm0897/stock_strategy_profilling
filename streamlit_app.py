from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from strategy_lab.backtest.runner import BacktestPipeline
from strategy_lab.config import load_config
from strategy_lab.data.downloader import DataDownloader
from strategy_lab.discovery.approval import approve_candidate, list_pending, promote_approved_candidates, reject_candidate
from strategy_lab.discovery.orchestrator import DiscoveryPipeline
from strategy_lab.outputs.exporter import ResultExporter
from strategy_lab.pipeline import FullPipeline
from strategy_lab.progress import ProgressReporter
from strategy_lab.strategies.features import FeatureBuilder


config = load_config(ROOT)
settings = config.get("streamlit")
st.set_page_config(
    page_title=settings.get("page_title", "Stock Strategy Classifier"),
    page_icon=settings.get("page_icon", "📊"),
    layout="wide",
)


@st.cache_data(show_spinner=False)
def read_csv_if_exists(path: str) -> pd.DataFrame:
    file_path = Path(path)
    return pd.read_csv(file_path) if file_path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def read_parquet_if_exists(path: str) -> pd.DataFrame:
    file_path = Path(path)
    return pd.read_parquet(file_path) if file_path.exists() else pd.DataFrame()


def clear_cached_files() -> None:
    read_csv_if_exists.clear()
    read_parquet_if_exists.clear()


def make_progress_callback(container):
    progress_bar = container.progress(0.0, text="Waiting to start")
    message_box = container.empty()

    def callback(stage: str, current: int, total: int, message: str) -> None:
        fraction = current / total if total else 0.0
        progress_bar.progress(min(max(fraction, 0.0), 1.0), text=f"{stage}: {current}/{total}")
        message_box.caption(message)

    return callback


outputs = config.path("outputs")
results_path = outputs / "strategy_results.parquet"
statuses_path = outputs / "strategy_statuses.csv"
readiness_path = outputs / "strategy_readiness.csv"
availability_path = outputs / "data_availability.csv"
excel_path = outputs / "strategy_classification_results.xlsx"
combined_json_path = outputs / "strategy_results_combined.json"

st.title("49-Stock Strategy Classifier")
st.caption("Finnhub data, deterministic backtests and scoring, OpenAI-assisted strategy extraction, and human approval.")

with st.sidebar:
    st.header("Environment")
    st.write("Finnhub key:", "Available" if os.getenv("FINNHUB_API_KEY") else "Missing")
    st.write("OpenAI key:", "Available" if os.getenv("OPENAI_API_KEY") else "Missing")
    st.write("Universe:", "49 stocks + SPY benchmark")
    st.divider()
    st.header("Quick controls")
    strategy_limit = st.number_input("Strategy limit (0 = all)", min_value=0, max_value=275, value=0, step=5)
    limit_value = int(strategy_limit) or None

results = read_parquet_if_exists(str(results_path))
statuses = read_csv_if_exists(str(statuses_path))
readiness = read_csv_if_exists(str(readiness_path))
availability = read_csv_if_exists(str(availability_path))

overview_tab, strategy_tab, performance_tab, pipeline_tab, discovery_tab, data_tab = st.tabs(
    ["Overview", "Strategies", "Performance", "Pipeline", "Discovery Review", "Data Status"]
)

with overview_tab:
    columns = st.columns(5)
    columns[0].metric("Catalogue", "275")
    columns[1].metric("Backtested variants", f"{len(results):,}")
    columns[2].metric("Unsupported / failed", f"{len(statuses):,}")
    ready_count = int((readiness.get("status") == "BACKTEST_READY").sum()) if not readiness.empty else 0
    columns[3].metric("Backtest-ready", f"{ready_count:,}")
    median_score = results.get("risk_return_score", pd.Series(dtype=float)).median() if not results.empty else None
    columns[4].metric("Median risk-return score", "-" if pd.isna(median_score) else f"{median_score:.1f}")

    if not results.empty:
        left, right = st.columns(2)
        bucket_order = ["Now", "Hurry", "Fast", "Build", "Grow", "Compound"]
        counts = results["horizon_bucket"].value_counts().reindex(bucket_order, fill_value=0).reset_index()
        counts.columns = ["Bucket", "Count"]
        left.plotly_chart(px.bar(counts, x="Bucket", y="Count", title="Backtested variants by horizon"), use_container_width=True)
        right.plotly_chart(
            px.scatter(
                results,
                x="annualized_volatility",
                y="net_annualized_return",
                size="risk_return_score",
                color="horizon_bucket",
                hover_name="strategy_name",
                hover_data=["portfolio_variant", "max_drawdown", "sharpe_ratio", "classification_confidence"],
                title="Risk-return map",
            ),
            use_container_width=True,
        )
    else:
        st.info("No results yet. Use the Pipeline tab to download data and run the classifier.")

    download_columns = st.columns(2)
    if excel_path.exists():
        download_columns[0].download_button(
            "Download Excel results",
            data=excel_path.read_bytes(),
            file_name=excel_path.name,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    if combined_json_path.exists():
        download_columns[1].download_button(
            "Download combined JSON",
            data=combined_json_path.read_bytes(),
            file_name=combined_json_path.name,
            mime="application/json",
        )

with strategy_tab:
    if results.empty:
        st.info("Run backtests first.")
    else:
        bucket_filter = st.multiselect(
            "Horizon bucket",
            sorted(results["horizon_bucket"].dropna().unique()),
            default=sorted(results["horizon_bucket"].dropna().unique()),
        )
        variant_filter = st.multiselect(
            "Portfolio variant",
            sorted(results["portfolio_variant"].dropna().unique()),
            default=sorted(results["portfolio_variant"].dropna().unique()),
        )
        filtered = results[
            results["horizon_bucket"].isin(bucket_filter) & results["portfolio_variant"].isin(variant_filter)
        ].sort_values("risk_return_score", ascending=False)
        display_columns = [
            "strategy_id",
            "strategy_name",
            "portfolio_variant",
            "horizon_bucket",
            "effective_horizon_days",
            "classification_confidence",
            "net_annualized_return",
            "annualized_volatility",
            "max_drawdown",
            "sharpe_ratio",
            "return_score",
            "risk_score",
            "risk_return_score",
        ]
        st.dataframe(filtered[[column for column in display_columns if column in filtered]], use_container_width=True, hide_index=True)

with performance_tab:
    if results.empty:
        st.info("Run backtests first.")
    else:
        labels = results.apply(lambda row: f"{row['strategy_id']} | {row['strategy_name']} | {row['portfolio_variant']}", axis=1)
        selected_label = st.selectbox("Strategy result", labels.tolist())
        selected = results.loc[labels == selected_label].iloc[0]
        metric_columns = st.columns(5)
        metric_columns[0].metric("Bucket", selected.get("horizon_bucket", "-"))
        metric_columns[1].metric("Risk-return", f"{selected.get('risk_return_score', float('nan')):.1f}")
        metric_columns[2].metric("Annual return", f"{selected.get('net_annualized_return', float('nan')):.2%}")
        metric_columns[3].metric("Max drawdown", f"{selected.get('max_drawdown', float('nan')):.2%}")
        metric_columns[4].metric("Sharpe", f"{selected.get('sharpe_ratio', float('nan')):.2f}")

        equity_file = ROOT / str(selected.get("equity_curve_file", ""))
        if equity_file.exists():
            equity = pd.read_parquet(equity_file)
            chart_data = equity.melt(
                id_vars="date",
                value_vars=[column for column in ["equity", "equal_weight_equity", "spy_equity"] if column in equity],
                var_name="Series",
                value_name="Value",
            )
            st.plotly_chart(px.line(chart_data, x="date", y="Value", color="Series", title="Equity curve"), use_container_width=True)
            equity["drawdown"] = equity["equity"] / equity["equity"].cummax() - 1
            st.plotly_chart(px.area(equity, x="date", y="drawdown", title="Drawdown"), use_container_width=True)

        detail_path = outputs / "strategy_json" / f"{selected['strategy_id']}__{selected['portfolio_variant']}.json"
        if detail_path.exists():
            with st.expander("Detailed strategy JSON"):
                st.json(json.loads(detail_path.read_text(encoding="utf-8")))

with pipeline_tab:
    st.subheader("Run pipeline stages")
    progress_container = st.container()
    callback = make_progress_callback(progress_container)
    reporter = ProgressReporter(callback)

    button_columns = st.columns(4)
    if button_columns[0].button("1. Download data", use_container_width=True):
        with st.status("Downloading Finnhub data", expanded=True) as status:
            try:
                report = DataDownloader(config, reporter).run()
                status.update(label=f"Completed: {len(report)} dataset checks", state="complete")
                clear_cached_files()
            except Exception as exc:
                status.update(label=f"Failed: {exc}", state="error")

    if button_columns[1].button("2. Build features", use_container_width=True):
        with st.status("Building features", expanded=True) as status:
            try:
                builder = FeatureBuilder(config, reporter)
                daily = builder.build("daily")
                hourly_dir = config.path("raw_data") / "hourly"
                hourly_rows = 0
                if hourly_dir.exists() and any(hourly_dir.glob("*.parquet")):
                    hourly_rows = len(builder.build("hourly"))
                status.update(label=f"Completed: {len(daily):,} daily and {hourly_rows:,} hourly rows", state="complete")
            except Exception as exc:
                status.update(label=f"Failed: {exc}", state="error")

    if button_columns[2].button("3. Backtest and score", use_container_width=True):
        with st.status("Backtesting strategies", expanded=True) as status:
            try:
                backtested, failed = BacktestPipeline(config, reporter).run(strategy_limit=limit_value)
                ResultExporter(config).run()
                status.update(label=f"Completed: {len(backtested)} backtested, {len(failed)} unsupported/failed", state="complete")
                clear_cached_files()
            except Exception as exc:
                status.update(label=f"Failed: {exc}", state="error")

    if button_columns[3].button("4. Discover strategies", use_container_width=True):
        with st.status("Searching research sources and extracting rules", expanded=True) as status:
            try:
                candidates = DiscoveryPipeline(config, reporter).run()
                status.update(label=f"Completed: {len(candidates)} candidate files", state="complete")
            except Exception as exc:
                status.update(label=f"Failed: {exc}", state="error")

    st.divider()
    col1, col2, col3 = st.columns(3)
    run_download = col1.checkbox("Include data download", value=True)
    run_discovery = col2.checkbox("Include strategy discovery", value=False)
    run_backtest = col3.checkbox("Include backtests", value=True)
    if st.button("Run full automated pipeline", type="primary", use_container_width=True):
        with st.status("Running full pipeline", expanded=True) as status:
            try:
                summary = FullPipeline(config, reporter).run(
                    download_data=run_download,
                    discover_strategies=run_discovery,
                    build_features=True,
                    backtest=run_backtest,
                    strategy_limit=limit_value,
                )
                status.update(label="Pipeline completed", state="complete")
                st.json(summary.__dict__)
                clear_cached_files()
            except Exception as exc:
                status.update(label=f"Pipeline failed: {exc}", state="error")

with discovery_tab:
    pending = list_pending(config)
    st.write(f"Pending records: {len(pending)}")
    if not pending:
        st.info("No pending candidates. Run strategy discovery from the Pipeline tab.")
    for record in pending:
        candidate = record.get("candidate", {})
        title = candidate.get("name") or record.get("source_record", {}).get("title") or record.get("id")
        with st.expander(f"{record.get('status')} | {title}"):
            st.write(candidate.get("description", ""))
            st.caption(record.get("source_record", {}).get("url", ""))
            st.json(candidate)
            note = st.text_input("Reviewer note", key=f"note_{record.get('id')}")
            approve_col, reject_col = st.columns(2)
            if approve_col.button("Approve", key=f"approve_{record.get('id')}", use_container_width=True):
                approve_candidate(config, record["_path"], note)
                st.rerun()
            if reject_col.button("Reject", key=f"reject_{record.get('id')}", use_container_width=True):
                reject_candidate(config, record["_path"], note)
                st.rerun()
    if st.button("Promote approved candidates into catalogue"):
        count = promote_approved_candidates(config)
        st.success(f"Promoted {count} approved candidates.")

with data_tab:
    if availability.empty:
        st.info("No data availability report yet.")
    else:
        status_filter = st.multiselect(
            "Status",
            sorted(availability["status"].dropna().unique()),
            default=sorted(availability["status"].dropna().unique()),
        )
        filtered = availability[availability["status"].isin(status_filter)]
        st.dataframe(filtered, use_container_width=True, hide_index=True)
        summary = filtered.groupby(["dataset", "status"]).size().reset_index(name="count")
        st.plotly_chart(px.bar(summary, x="dataset", y="count", color="status", title="Data download status"), use_container_width=True)
