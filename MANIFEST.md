# Package manifest

## Inputs

- `inputs/universe_49.json` - supplied 49-stock universe
- `inputs/strategy_catalogue.csv` - 275-strategy classification catalogue
- `inputs/strategy_definitions.json` - detailed strategy rules and descriptions

## Main scripts

- `scripts/00_validate_setup.py`
- `scripts/01_download_data.py`
- `scripts/02_build_features.py`
- `scripts/03_backtest_and_score.py`
- `scripts/04_discover_strategies.py`
- `scripts/05_export_results.py`
- `scripts/06_run_full_pipeline.py`

## Application

- `streamlit_app.py`
- `run_dashboard.bat`
- `run_full_pipeline.bat`
- `setup_windows.bat`

## Core modules

- Finnhub client and local storage
- feature construction
- strategy schema and rule engine
- long-only and long-short backtester
- quantitative horizon classification
- risk-return metrics and peer scoring
- OpenAlex, Crossref and arXiv discovery
- OpenAI structured extraction
- approval and deduplication
- Excel and JSON export

## Included reference outputs

- `outputs/strategy_classification_results_template.xlsx`
- `outputs/strategy_json/definitions/` with one JSON definition per existing strategy
