from __future__ import annotations

import copy
import json
import os
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from strategy_lab.config import ProjectConfig, load_config
from strategy_lab.dashboard.catalogue_service import BUCKET_ORDER, CatalogueService
from strategy_lab.data.downloader import DataDownloader
from strategy_lab.discovery.approval import (
    approve_candidate,
    list_approved,
    mark_duplicate,
    reject_candidate,
    save_reviewer_note,
    update_candidate_fields,
)
from strategy_lab.discovery.orchestrator import DiscoveryPipeline
from strategy_lab.discovery.processing import process_approved_candidates
from strategy_lab.outputs.exporter import ResultExporter
from strategy_lab.progress import ProgressReporter
from strategy_lab.strategies.features import FeatureBuilder


config = load_config(ROOT)
settings = config.get("streamlit") or {}
st.set_page_config(
    page_title=settings.get("page_title", "Stock Strategy Classifier"),
    page_icon="chart_with_upwards_trend",
    layout="wide",
)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def format_value(value: Any, kind: str = "number") -> str:
    if _is_missing(value):
        return "-"
    if kind == "percent":
        return f"{float(value):.2%}"
    if kind == "score":
        return f"{float(value):.1f}"
    if kind == "int":
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.3f}"
    return str(value)


def as_numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        return pd.Series(np.nan, index=frame.index)
    return pd.to_numeric(frame[column], errors="coerce")


def listify(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, str) and value.strip():
        return [part.strip() for part in value.replace(",", ";").split(";") if part.strip()]
    return []


def clear_dashboard_cache() -> None:
    load_catalogue_frame.clear()
    load_summary.clear()
    load_candidates.clear()
    load_availability.clear()


@st.cache_data(show_spinner=False)
def load_catalogue_frame() -> pd.DataFrame:
    return CatalogueService(load_config(ROOT)).catalogue_frame()


@st.cache_data(show_spinner=False)
def load_summary() -> dict[str, Any]:
    return CatalogueService(load_config(ROOT)).summary()


@st.cache_data(show_spinner=False)
def load_candidates() -> list[dict[str, Any]]:
    return CatalogueService(load_config(ROOT)).candidates()


@st.cache_data(show_spinner=False)
def load_availability() -> pd.DataFrame:
    return CatalogueService(load_config(ROOT)).data_availability()


def make_run_log(label: str) -> tuple[str, Path]:
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    safe_label = "".join(ch if ch.isalnum() else "_" for ch in label.lower()).strip("_")
    path = config.path("outputs") / "runs" / f"{run_id}_{safe_label}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{datetime.now(UTC).isoformat()} | START | {label}\n", encoding="utf-8")
    return run_id, path


def append_log(path: Path, message: str) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"{datetime.now(UTC).isoformat()} | {message}\n")


def make_progress_callback(container, log_path: Path):
    progress_bar = container.progress(0.0, text="Waiting to start")
    status_box = container.empty()
    counts_box = container.empty()
    started = time.monotonic()
    state = {"stage": "", "current": 0, "total": 0}

    def callback(stage: str, current: int, total: int, message: str) -> None:
        total = max(int(total or 0), 0)
        current = max(int(current or 0), 0)
        fraction = current / total if total else 0.0
        elapsed = time.monotonic() - started
        state.update({"stage": stage, "current": current, "total": total})
        progress_bar.progress(min(max(fraction, 0.0), 1.0), text=f"{stage}: {current}/{total}" if total else stage)
        status_box.write(f"Stage: {stage}  \nCurrent: {message}")
        counts_box.caption(f"Completed: {current} / {total or '-'} | Elapsed: {elapsed:,.1f}s")
        append_log(log_path, f"{stage} | {current}/{total} | {message}")

    return callback


def run_with_progress(label: str, container, func: Callable[[ProgressReporter, Path], Any]) -> Any:
    run_id, log_path = make_run_log(label)
    callback = make_progress_callback(container, log_path)
    reporter = ProgressReporter(callback)
    with st.status(f"{label} ({run_id})", expanded=True) as status:
        try:
            result = func(reporter, log_path)
            append_log(log_path, f"COMPLETE | {label}")
            status.update(label=f"{label} completed", state="complete")
            return result
        except Exception as exc:
            append_log(log_path, f"ERROR | {exc}")
            append_log(log_path, traceback.format_exc())
            status.update(label=f"{label} failed", state="error")
            st.error(str(exc))
            st.exception(exc)
            return None


def child_config_with_market_flags(**flags: bool) -> ProjectConfig:
    values = copy.deepcopy(config.values)
    market = values.setdefault("market_data", {})
    for key, value in flags.items():
        market[key] = value
    return ProjectConfig(root=config.root, values=values)


def candidate_title(record: dict[str, Any]) -> str:
    candidate = record.get("candidate", {})
    source = record.get("source_record", {})
    return candidate.get("name") or source.get("title") or record.get("id", "Candidate")


def references_markdown(refs: Any) -> None:
    references = listify(refs) if isinstance(refs, str) else refs if isinstance(refs, list) else []
    if not references:
        st.caption("No source references recorded.")
        return
    for ref in references:
        if isinstance(ref, dict):
            title = ref.get("title") or ref.get("name") or ref.get("url") or "Reference"
            url = ref.get("url")
            st.write(f"- [{title}]({url})" if url else f"- {title}")
        else:
            st.write(f"- {ref}")


def resolve_parquet_output(relative_path: Any) -> Path | None:
    if not isinstance(relative_path, str) or not relative_path.strip():
        return None
    path = ROOT / relative_path
    if not path.exists() or not path.is_file() or path.suffix.lower() != ".parquet":
        return None
    return path


def render_strategy_charts(service: CatalogueService, strategy_id: str, variant: str | None) -> None:
    detail = service.detail_json(strategy_id, variant)
    outputs = detail.get("output_files", {}) if isinstance(detail.get("output_files", {}), dict) else {}
    equity_path = resolve_parquet_output(outputs.get("equity_curve") or detail.get("equity_curve_file"))
    trades_path = resolve_parquet_output(outputs.get("trades") or detail.get("trades_file") or detail.get("trade_file"))
    if equity_path is None:
        st.info("No equity-curve chart data is stored for this strategy.")
        return

    try:
        equity = pd.read_parquet(equity_path)
    except Exception as exc:
        st.error(f"Could not read stored equity chart data: {exc}")
        return
    if equity.empty or "date" not in equity:
        st.info("Stored equity data is empty.")
        return

    chart_cols = [column for column in ["equity", "equal_weight_equity", "spy_equity"] if column in equity]
    if chart_cols:
        st.plotly_chart(
            px.line(
                equity.melt(id_vars="date", value_vars=chart_cols, var_name="Series", value_name="Value"),
                x="date",
                y="Value",
                color="Series",
                title="Equity Curve and Benchmarks",
            ),
            use_container_width=True,
        )
    if "equity" in equity:
        equity = equity.copy()
        equity["drawdown"] = equity["equity"] / equity["equity"].cummax() - 1
        st.plotly_chart(px.area(equity, x="date", y="drawdown", title="Drawdown Curve"), use_container_width=True)

    if {"date", "net_return"}.issubset(equity.columns):
        monthly = equity.set_index(pd.to_datetime(equity["date"]))["net_return"].resample("ME").apply(lambda x: (1 + x).prod() - 1)
        st.plotly_chart(
            px.bar(monthly.reset_index(name="return"), x="date", y="return", title="Monthly Returns"),
            use_container_width=True,
        )
        rolling = equity.set_index(pd.to_datetime(equity["date"]))["net_return"]
        vol = rolling.rolling(63).std() * np.sqrt(252)
        sharpe = rolling.rolling(126).mean() / rolling.rolling(126).std() * np.sqrt(252)
        roll_frame = pd.DataFrame({"date": vol.index, "rolling_volatility": vol.values, "rolling_sharpe": sharpe.values})
        left, right = st.columns(2)
        left.plotly_chart(px.line(roll_frame, x="date", y="rolling_volatility", title="Rolling Volatility"), use_container_width=True)
        right.plotly_chart(px.line(roll_frame, x="date", y="rolling_sharpe", title="Rolling Sharpe Ratio"), use_container_width=True)

    if trades_path is not None:
        try:
            trades = pd.read_parquet(trades_path)
        except Exception as exc:
            st.warning(f"Could not read stored trade chart data: {exc}")
            trades = pd.DataFrame()
        if not trades.empty and "trade_return" in trades:
            left, right = st.columns(2)
            left.plotly_chart(px.histogram(trades, x="trade_return", nbins=40, title="Trade-Return Distribution"), use_container_width=True)
            if "holding_days" in trades:
                right.plotly_chart(px.histogram(trades, x="holding_days", nbins=40, title="Holding-Period Distribution"), use_container_width=True)

    classification = detail.get("classification", {}) or detail.get("classification_curves", {})
    decay = classification.get("signal_decay_curve") or {}
    persistence = classification.get("signal_persistence_curve") or {}
    if decay:
        decay_frame = pd.DataFrame({"delay": list(decay.keys()), "value": list(decay.values())})
        st.plotly_chart(px.line(decay_frame, x="delay", y="value", markers=True, title="Signal-Decay Curve"), use_container_width=True)
    if persistence:
        persistence_frame = pd.DataFrame({"delay": list(persistence.keys()), "value": list(persistence.values())})
        st.plotly_chart(
            px.line(persistence_frame, x="delay", y="value", markers=True, title="Delayed-Entry Performance Proxy"),
            use_container_width=True,
        )


service = CatalogueService(config)
catalogue = load_catalogue_frame()
summary = load_summary()
availability = load_availability()

st.title("49-Stock Strategy Catalogue")
st.caption("Existing strategy library, human-reviewed discovery, deterministic backtesting, horizon classification and scoring.")

with st.sidebar:
    st.header("Environment")
    st.write("Finnhub key:", "Available" if os.getenv("FINNHUB_API_KEY") else "Missing")
    st.write("OpenAI key:", "Available" if os.getenv("OPENAI_API_KEY") else "Missing")
    st.write("Universe:", "49 stocks + SPY benchmark")
    validation = service.validation()
    if validation.has_warnings:
        st.warning("Catalogue ID warnings found.")
    if st.button("Refresh catalogue files", use_container_width=True):
        clear_dashboard_cache()
        st.rerun()

tabs = st.tabs(
    [
        "Catalogue Overview",
        "Strategy Explorer",
        "Strategy Details",
        "Find New Strategies",
        "Review New Strategies",
        "Process Approved Strategies",
        "Pipeline Runs and Logs",
        "Data Management",
    ]
)


with tabs[0]:
    metrics = st.columns(8)
    metrics[0].metric("Total strategies", format_value(summary["total_strategies"], "int"))
    metrics[1].metric("Backtested", format_value(summary["backtested_strategies"], "int"))
    metrics[2].metric("Missing data/results", format_value(summary["missing_data"], "int"))
    metrics[3].metric("Awaiting review", format_value(summary["awaiting_review"], "int"))
    metrics[4].metric("Avg risk", format_value(summary["average_risk_score"], "score"))
    metrics[5].metric("Avg return", format_value(summary["average_return_score"], "score"))
    metrics[6].metric("Avg final score", format_value(summary["average_risk_return_score"], "score"))
    metrics[7].metric("Catalogue source", "CSV + JSON")

    if validation.has_warnings:
        with st.expander("Catalogue ID validation warnings"):
            st.write("CSV IDs missing from JSON:", validation.csv_missing_from_json)
            st.write("JSON IDs missing from CSV:", validation.json_missing_from_csv)
            st.write("Result IDs missing from JSON:", validation.results_missing_from_json)

    if catalogue.empty:
        st.info("No catalogue definitions were found.")
    else:
        chart_left, chart_right = st.columns(2)
        bucket_counts = summary["bucket_counts"].reset_index()
        bucket_counts.columns = ["Bucket", "Count"]
        chart_left.plotly_chart(px.bar(bucket_counts, x="Bucket", y="Count", title="Strategies by Horizon Bucket"), use_container_width=True)
        family_counts = catalogue["family"].fillna("Unclassified").value_counts().head(20).reset_index()
        family_counts.columns = ["Family", "Count"]
        chart_right.plotly_chart(px.bar(family_counts, x="Family", y="Count", title="Strategies by Family"), use_container_width=True)

        score_frame = catalogue.copy()
        score_frame["return_score_numeric"] = as_numeric(score_frame, "return_score")
        score_frame["risk_score_numeric"] = as_numeric(score_frame, "risk_score")
        score_frame["final_score_numeric"] = as_numeric(score_frame, "risk_return_score")
        left, right = st.columns(2)
        scored = score_frame.dropna(subset=["return_score_numeric", "risk_score_numeric"])
        if not scored.empty:
            left.plotly_chart(
                px.scatter(
                    scored,
                    x="risk_score_numeric",
                    y="return_score_numeric",
                    color="horizon_bucket",
                    hover_name="strategy_name",
                    title="Risk Versus Return Scores",
                ),
                use_container_width=True,
            )
        else:
            left.info("Risk and return scores are not available yet.")
        final_scores = score_frame.dropna(subset=["final_score_numeric"])
        if not final_scores.empty:
            right.plotly_chart(px.histogram(final_scores, x="final_score_numeric", nbins=25, title="Risk-Return Score Distribution"), use_container_width=True)
        else:
            right.info("Risk-return score distribution is not available yet.")

        status_counts = catalogue["implementation_status"].fillna("existing_catalogue").value_counts().reset_index()
        status_counts.columns = ["Implementation Status", "Count"]
        st.plotly_chart(px.bar(status_counts, x="Implementation Status", y="Count", title="Implementation Status Distribution"), use_container_width=True)

        result_files = service.available_result_files()
        download_cols = st.columns(3)
        for column, (label, path) in zip(download_cols, result_files.items()):
            if path.exists():
                column.download_button(
                    f"Download {label.replace('_', ' ')}",
                    data=path.read_bytes(),
                    file_name=path.name,
                    use_container_width=True,
                )


with tabs[1]:
    st.subheader("Strategy Explorer")
    if catalogue.empty:
        st.info("No strategies are available.")
    else:
        filter_cols = st.columns(4)
        name_query = filter_cols[0].text_input("Strategy name")
        families = sorted(catalogue["family"].dropna().astype(str).unique())
        categories = sorted(catalogue["category"].dropna().astype(str).unique())
        buckets = [bucket for bucket in BUCKET_ORDER if bucket in set(catalogue["horizon_bucket"].dropna())]
        selected_families = filter_cols[1].multiselect("Strategy family", families)
        selected_categories = filter_cols[2].multiselect("Category", categories)
        selected_buckets = filter_cols[3].multiselect("Horizon bucket", buckets)

        filter_cols = st.columns(4)
        directions = sorted(catalogue["portfolio_direction"].dropna().astype(str).unique())
        implementation_statuses = sorted(catalogue["implementation_status"].dropna().astype(str).unique())
        backtest_statuses = sorted(catalogue["backtest_status"].dropna().astype(str).unique())
        selected_directions = filter_cols[0].multiselect("Long-only or long-short", directions)
        selected_implementation = filter_cols[1].multiselect("Implementation status", implementation_statuses)
        selected_backtest = filter_cols[2].multiselect("Backtest status", backtest_statuses)
        min_confidence = filter_cols[3].slider("Confidence score", 0, 100, 0)

        score_cols = st.columns(3)
        min_return = score_cols[0].slider("Minimum return score", 0, 100, 0)
        min_risk = score_cols[1].slider("Minimum risk score", 0, 100, 0)
        min_final = score_cols[2].slider("Minimum risk-return score", 0, 100, 0)

        filtered = catalogue.copy()
        if name_query:
            filtered = filtered[filtered["strategy_name"].str.contains(name_query, case=False, na=False)]
        if selected_families:
            filtered = filtered[filtered["family"].isin(selected_families)]
        if selected_categories:
            filtered = filtered[filtered["category"].isin(selected_categories)]
        if selected_buckets:
            filtered = filtered[filtered["horizon_bucket"].isin(selected_buckets)]
        if selected_directions:
            filtered = filtered[filtered["portfolio_direction"].isin(selected_directions)]
        if selected_implementation:
            filtered = filtered[filtered["implementation_status"].isin(selected_implementation)]
        if selected_backtest:
            filtered = filtered[filtered["backtest_status"].isin(selected_backtest)]
        filtered = filtered[
            (as_numeric(filtered, "return_score").fillna(-1) >= min_return)
            & (as_numeric(filtered, "risk_score").fillna(-1) >= min_risk)
            & (as_numeric(filtered, "risk_return_score").fillna(-1) >= min_final)
            & (as_numeric(filtered, "classification_confidence").fillna(-1) >= min_confidence)
        ]

        display_columns = [
            "strategy_id",
            "strategy_name",
            "family",
            "horizon_bucket",
            "holding_period",
            "return_score",
            "risk_score",
            "risk_adjusted_score",
            "risk_return_score",
            "classification_confidence",
            "backtest_status",
        ]
        st.dataframe(
            filtered[[column for column in display_columns if column in filtered]].sort_values(
                "risk_return_score", ascending=False, na_position="last"
            ),
            use_container_width=True,
            hide_index=True,
        )

        labels = [
            f"{row.strategy_id} | {row.strategy_name}"
            for row in filtered[["strategy_id", "strategy_name"]].drop_duplicates().itertuples(index=False)
        ]
        if labels:
            selected_label = st.selectbox("Select one strategy", labels)
            st.session_state["selected_strategy_id"] = selected_label.split(" | ", 1)[0]
            st.caption("Open Strategy Details to inspect definition, metrics and charts.")


with tabs[2]:
    st.subheader("Strategy Details")
    strategy_ids = catalogue["strategy_id"].astype(str).tolist() if not catalogue.empty else []
    selected_id = st.session_state.get("selected_strategy_id")
    if selected_id not in strategy_ids and strategy_ids:
        selected_id = strategy_ids[0]
    if not strategy_ids:
        st.info("No strategy definitions are available.")
    else:
        selected_id = st.selectbox("Strategy", strategy_ids, index=strategy_ids.index(selected_id), format_func=lambda sid: f"{sid} | {service.strategy_definition(sid).get('strategy_name', '')}")
        st.session_state["selected_strategy_id"] = selected_id
        variants = service.result_variants(selected_id)
        variant = None
        if not variants.empty and "portfolio_variant" in variants:
            variant = st.selectbox("Result variant", variants["portfolio_variant"].astype(str).tolist())
        definition = service.strategy_definition(selected_id)
        detail = service.detail_json(selected_id, variant)
        result_row = variants[variants["portfolio_variant"].astype(str) == str(variant)].head(1) if variant else pd.DataFrame()
        row = result_row.iloc[0] if not result_row.empty else pd.Series(dtype=object)

        definition_tab, classification_tab, risk_tab, chart_tab, json_tab = st.tabs(["Definition", "Classification", "Risk and Return", "Charts", "JSON"])

        with definition_tab:
            st.write("Name:", definition.get("strategy_name", "-"))
            st.write("Description:", definition.get("description", "-"))
            st.write("Family and category:", f"{definition.get('family', '-')} / {definition.get('category', '-')}")
            st.write("Required data:", ", ".join(listify(definition.get("required_data"))) or "-")
            st.write("Universe:", definition.get("source_payload", {}).get("universe", "49-stock universe"))
            st.write("Long-only or long-short:", definition.get("portfolio_direction", "-"))
            st.write("Ranking or signal logic:", definition.get("ranking_factors", []))
            st.write("Entry rules:", definition.get("entry_conditions", "-"))
            st.write("Exit rules:", definition.get("exit_conditions", "-"))
            st.write("Position sizing:", definition.get("position_sizing", "-"))
            st.write("Rebalance frequency:", definition.get("rebalance_frequency", "-"))
            st.write("Risk controls:", definition.get("risk_management", []))
            st.write("Limitations:", definition.get("limitations", []))
            st.write("Source references:")
            references_markdown(definition.get("references"))

        with classification_tab:
            cols = st.columns(4)
            cols[0].metric("Assigned bucket", format_value(row.get("horizon_bucket") or definition.get("horizon_bucket")))
            cols[1].metric("Effective horizon", format_value(row.get("effective_horizon_days")))
            cols[2].metric("Median holding", format_value(row.get("median_holding_days")))
            cols[3].metric("Confidence", format_value(row.get("classification_confidence"), "score"))
            cols = st.columns(4)
            cols[0].metric("Signal half-life", format_value(row.get("signal_half_life_days")))
            cols[1].metric("Rebalance interval", format_value(row.get("rebalance_interval_days")))
            cols[2].metric("Entry-delay tolerance", format_value(row.get("entry_delay_tolerance_days")))
            cols[3].metric("Catalogue bucket", format_value(definition.get("horizon_bucket")))
            detail_classification = detail.get("classification", {}) if isinstance(detail.get("classification", {}), dict) else {}
            reason = detail.get("classification_reason") or detail_classification.get("classification_method") or row.get("classification_method") or definition.get("classification_reason")
            st.write("Reason:", reason or "-")

        with risk_tab:
            raw_metrics = [
                ("Total return", "total_return", "percent"),
                ("Annualized return", "annualized_return", "percent"),
                ("Net annualized return", "net_annualized_return", "percent"),
                ("Annualized volatility", "annualized_volatility", "percent"),
                ("Downside deviation", "downside_deviation", "percent"),
                ("Maximum drawdown", "max_drawdown", "percent"),
                ("Expected shortfall", "expected_shortfall_95", "percent"),
                ("Win rate", "win_rate", "percent"),
                ("Average gain", "average_gain", "percent"),
                ("Average loss", "average_loss", "percent"),
                ("Payoff ratio", "payoff_ratio", "number"),
                ("Profit factor", "profit_factor", "number"),
                ("Turnover", "turnover", "percent"),
                ("Probability of loss over horizon", "probability_of_loss_at_horizon", "percent"),
                ("Recovery time", "max_recovery_days", "number"),
                ("Sharpe ratio", "sharpe_ratio", "number"),
                ("Sortino ratio", "sortino_ratio", "number"),
                ("Calmar ratio", "calmar_ratio", "number"),
            ]
            metric_cols = st.columns(3)
            for index, (label, key, kind) in enumerate(raw_metrics):
                metric_cols[index % 3].metric(label, format_value(row.get(key), kind))
            st.divider()
            score_cols = st.columns(6)
            scores = [
                ("Return Score", "return_score"),
                ("Risk Score", "risk_score"),
                ("Risk-Adjusted Score", "risk_adjusted_score"),
                ("Robustness Score", "robustness_score"),
                ("Final Risk-Return Score", "risk_return_score"),
                ("Confidence Score", "classification_confidence"),
            ]
            for column, (label, key) in zip(score_cols, scores):
                column.metric(label, format_value(row.get(key), "score"))

        with chart_tab:
            render_strategy_charts(service, selected_id, variant)

        with json_tab:
            if detail:
                st.json(detail)
            else:
                st.json(definition)


with tabs[3]:
    st.subheader("Find New Strategies")
    search_query = st.text_input("Search query", value="cross-sectional stock return predictor trading strategy")
    input_cols = st.columns(3)
    max_sources = input_cols[0].number_input("Maximum papers or sources", min_value=1, max_value=100, value=10)
    max_candidates = input_cols[1].number_input("Maximum candidate strategies", min_value=1, max_value=50, value=5)
    start_year = input_cols[2].number_input("Start year", min_value=1900, max_value=2100, value=2000)
    input_cols = st.columns(3)
    end_year = input_cols[0].number_input("End year", min_value=1900, max_value=2100, value=datetime.now().year)
    sources = input_cols[1].multiselect("Research sources", ["openalex", "crossref", "arxiv"], default=["openalex", "crossref", "arxiv"])
    include_cols = st.columns(5)
    include_technical = include_cols[0].checkbox("Technical", value=True)
    include_fundamental = include_cols[1].checkbox("Fundamental", value=True)
    include_event = include_cols[2].checkbox("Event-driven", value=True)
    include_long_only = include_cols[3].checkbox("Long-only", value=True)
    include_long_short = include_cols[4].checkbox("Long-short", value=True)

    if st.button("Find candidate strategies", type="primary", use_container_width=True):
        terms = []
        if include_technical:
            terms.append("technical")
        if include_fundamental:
            terms.append("fundamental")
        if include_event:
            terms.append("event-driven")
        if include_long_only:
            terms.append("long-only")
        if include_long_short:
            terms.append("long-short")
        query = " ".join([search_query, *terms]).strip()
        progress_container = st.container()

        def run_discovery(reporter: ProgressReporter, _log_path: Path):
            return DiscoveryPipeline(config, reporter).run(
                queries=[query],
                sources=sources,
                max_results_per_source=int(max_sources),
                max_candidates=int(max_candidates),
                start_year=int(start_year),
                end_year=int(end_year),
            )

        candidates = run_with_progress("Research and extract strategies", progress_container, run_discovery)
        if candidates is not None:
            clear_dashboard_cache()
            st.success(f"Stored {len(candidates)} discovered candidate records for review.")


with tabs[4]:
    st.subheader("Review New Strategies")
    candidates = load_candidates()
    reviewable = [record for record in candidates if record.get("_display_status") in {"new_candidate", "duplicate", "failed"}]
    if not reviewable:
        st.info("No pending candidates are waiting for review.")
    for record in reviewable:
        candidate = record.get("candidate", {})
        duplicate = record.get("duplicate_match", {})
        implementability = record.get("implementability", {})
        with st.expander(f"{record.get('_display_status')} | {candidate_title(record)}"):
            cols = st.columns(3)
            cols[0].write(f"Source: {record.get('source_record', {}).get('source', '-')}")
            cols[1].write(f"Confidence: {candidate.get('extraction_confidence_0_to_100', '-')}")
            cols[2].write(f"Duplicate score: {duplicate.get('score', '-')}")
            st.write("Description:", candidate.get("description", "-"))
            st.write("Required data:", candidate.get("required_data", []))
            st.write("Entry rules:", candidate.get("entry_conditions", "-"))
            st.write("Exit rules:", candidate.get("exit_conditions", "-"))
            st.write("Holding-period information:", candidate.get("expected_holding_period", "-"))
            st.write("Implementability:", implementability)
            st.write("Missing fields:", implementability.get("missing_fields", []))
            if record.get("error"):
                st.error(record["error"])
            note = st.text_input("Reviewer note", value=record.get("approval", {}).get("reviewer_note", ""), key=f"note_{record.get('id')}")
            action_cols = st.columns(4)
            if action_cols[0].button("Approve", key=f"approve_{record.get('id')}", use_container_width=True):
                approve_candidate(config, record["_path"], note)
                clear_dashboard_cache()
                st.rerun()
            if action_cols[1].button("Reject", key=f"reject_{record.get('id')}", use_container_width=True):
                reject_candidate(config, record["_path"], note)
                clear_dashboard_cache()
                st.rerun()
            if action_cols[2].button("Mark duplicate", key=f"dupe_{record.get('id')}", use_container_width=True):
                mark_duplicate(config, record["_path"], note)
                clear_dashboard_cache()
                st.rerun()
            if action_cols[3].button("Save note", key=f"save_note_{record.get('id')}", use_container_width=True):
                save_reviewer_note(record["_path"], note)
                clear_dashboard_cache()
                st.rerun()
            with st.expander("Edit extracted fields"):
                edited = st.text_area("Candidate JSON", json.dumps(candidate, indent=2), height=280, key=f"edit_{record.get('id')}")
                if st.button("Save edited fields", key=f"save_edit_{record.get('id')}"):
                    try:
                        update_candidate_fields(record["_path"], json.loads(edited), note)
                        clear_dashboard_cache()
                        st.rerun()
                    except json.JSONDecodeError as exc:
                        st.error(f"Invalid JSON: {exc}")


with tabs[5]:
    st.subheader("Process Approved Strategies")
    approved = list_approved(config)
    if not approved:
        st.info("No approved candidates are queued for processing.")
    else:
        table = pd.DataFrame(
            [
                {
                    "id": record.get("id"),
                    "name": candidate_title(record),
                    "source": record.get("source_record", {}).get("source"),
                    "approved_at": record.get("approval", {}).get("reviewed_at"),
                    "confidence": record.get("candidate", {}).get("extraction_confidence_0_to_100"),
                    "missing_fields": ", ".join(record.get("implementability", {}).get("missing_fields", [])),
                }
                for record in approved
            ]
        )
        st.dataframe(table, use_container_width=True, hide_index=True)
        selected_ids: set[str] = set()
        with st.expander("Select approved strategies"):
            for record in approved:
                if st.checkbox(candidate_title(record), key=f"process_{record.get('id')}"):
                    selected_ids.add(str(record.get("id")))
        max_batch = st.number_input("Optional maximum number in this batch (0 = no limit)", min_value=0, max_value=len(approved), value=0)
        process_cols = st.columns(2)
        progress_container = st.container()

        def run_processing(ids: set[str] | None):
            def _runner(reporter: ProgressReporter, _log_path: Path):
                return process_approved_candidates(
                    config,
                    selected_ids=ids,
                    max_count=int(max_batch) or None,
                    progress=reporter,
                )

            summary_result = run_with_progress("Process approved strategies", progress_container, _runner)
            if summary_result is not None:
                clear_dashboard_cache()
                st.success(
                    f"Attempted {summary_result.attempted}; completed {summary_result.completed}; "
                    f"failed {summary_result.failed}; duplicates {summary_result.duplicates}."
                )
                if summary_result.errors:
                    st.warning("\n".join(summary_result.errors[:10]))

        if process_cols[0].button("Process selected strategies", use_container_width=True, disabled=not selected_ids):
            run_processing(selected_ids)
        if process_cols[1].button("Process all approved strategies", type="primary", use_container_width=True):
            run_processing(None)


with tabs[6]:
    st.subheader("Pipeline Runs and Logs")
    log_paths = sorted((config.path("outputs") / "runs").glob("*.log"), reverse=True)
    legacy_logs = sorted((config.path("outputs") / "logs").glob("*.log"), reverse=True)
    root_logs = sorted((config.root / "logs").glob("*.log"), reverse=True)
    all_logs = log_paths + legacy_logs + root_logs
    if not all_logs:
        st.info("No run logs have been written yet.")
    else:
        rows = []
        for path in all_logs:
            stat = path.stat()
            rows.append(
                {
                    "run_id": path.stem,
                    "start_time": datetime.fromtimestamp(stat.st_ctime).isoformat(timespec="seconds"),
                    "end_time": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
                    "current_stage": "-",
                    "status": "complete" if "ERROR" not in path.read_text(encoding="utf-8", errors="ignore") else "failed",
                    "strategies_attempted": "-",
                    "strategies_completed": "-",
                    "strategies_failed": "-",
                    "error_summary": "",
                    "output_location": str(path),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        selected_log = st.selectbox("Run log", all_logs, format_func=lambda path: path.name)
        text = selected_log.read_text(encoding="utf-8", errors="ignore")
        st.text_area("Live log", text, height=420)
        st.download_button("Download run log", data=text, file_name=selected_log.name, use_container_width=True)


with tabs[7]:
    st.subheader("Data Management")
    if availability.empty:
        st.info("No data availability report exists yet.")
    else:
        latest_update = pd.to_datetime(availability["updated_at"], errors="coerce").max()
        cols = st.columns(5)
        cols[0].metric("Last Finnhub update", "-" if pd.isna(latest_update) else latest_update.strftime("%Y-%m-%d %H:%M"))
        cols[1].metric("Daily OK", int(((availability["dataset"] == "daily") & (availability["status"] == "OK")).sum()))
        cols[2].metric("Hourly OK", int(((availability["dataset"] == "hourly") & (availability["status"] == "OK")).sum()))
        fundamental_mask = availability["dataset"].isin(["basic_financials", "financials_quarterly", "financials_annual"])
        cols[3].metric("Fundamentals OK", int((fundamental_mask & (availability["status"] == "OK")).sum()))
        cols[4].metric("Missing/error rows", int((availability["status"] != "OK").sum()))

        status_filter = st.multiselect(
            "Data status",
            sorted(availability["status"].dropna().unique()),
            default=sorted(availability["status"].dropna().unique()),
        )
        filtered_availability = availability[availability["status"].isin(status_filter)]
        st.dataframe(filtered_availability, use_container_width=True, hide_index=True)
        summary_frame = filtered_availability.groupby(["dataset", "status"]).size().reset_index(name="count")
        st.plotly_chart(px.bar(summary_frame, x="dataset", y="count", color="status", title="Missing-Data Summary"), use_container_width=True)

    feature_rows = []
    for path in sorted(config.path("processed_data").glob("feature_panel_*.parquet")):
        try:
            meta = pd.read_parquet(path, columns=["date", "symbol"])
            date_min = pd.to_datetime(meta["date"]).min()
            date_max = pd.to_datetime(meta["date"]).max()
            symbols = meta["symbol"].nunique()
        except Exception:
            date_min = date_max = None
            symbols = 0
        feature_rows.append(
            {
                "file": path.name,
                "status": "available",
                "symbols": symbols,
                "date_start": date_min,
                "date_end": date_max,
                "size_mb": path.stat().st_size / 1_000_000,
            }
        )
    if feature_rows:
        st.dataframe(pd.DataFrame(feature_rows), use_container_width=True, hide_index=True)

    control_cols = st.columns(3)
    data_progress = st.container()
    if control_cols[0].button("Update market data", use_container_width=True):
        update_config = child_config_with_market_flags(
            download_daily=True,
            download_hourly_for_now=True,
            download_profiles=False,
            download_basic_financials=False,
            download_reported_financials=False,
            download_earnings=False,
            download_recommendations=False,
            download_estimates=False,
            download_dividends=False,
            download_splits=False,
        )
        run_with_progress("Update market data", data_progress, lambda reporter, _log: DataDownloader(update_config, reporter).run())
        clear_dashboard_cache()
    if control_cols[1].button("Update fundamentals", use_container_width=True):
        update_config = child_config_with_market_flags(
            download_daily=False,
            download_hourly_for_now=False,
            download_profiles=True,
            download_basic_financials=True,
            download_reported_financials=True,
            download_earnings=True,
            download_recommendations=True,
            download_estimates=True,
            download_dividends=True,
            download_splits=True,
        )
        run_with_progress("Update fundamentals", data_progress, lambda reporter, _log: DataDownloader(update_config, reporter).run())
        clear_dashboard_cache()
    if control_cols[2].button("Rebuild features", use_container_width=True):
        def rebuild_features(reporter: ProgressReporter, _log_path: Path):
            builder = FeatureBuilder(config, reporter)
            daily = builder.build("daily")
            hourly_dir = config.path("raw_data") / "hourly"
            if hourly_dir.exists() and any(hourly_dir.glob("*.parquet")):
                builder.build("hourly")
            return daily

        run_with_progress("Rebuild features", data_progress, rebuild_features)
        clear_dashboard_cache()
