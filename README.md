# 49-Stock Strategy Classification Prototype

This project downloads market and company data for the supplied 49 US stocks, displays the existing classified strategy catalogue, discovers new strategy candidates from free research sources, and processes only human-approved new strategies through deterministic backtesting, horizon classification and risk-return scoring.

It is a research prototype. It is not a trading system and should not be used to place live orders.

## What is included

- Finnhub-only market and company data downloader
- Daily data for all strategies
- Hourly data for strategies initially labelled `Now`
- Generic cross-sectional backtesting engine
- Long-only and long-short portfolio variants
- Equal-weighted positions
- Top 10 long selections and top 10 short selections
- Transaction costs and cost stress tests
- Quantitative horizon classification
- Quantitative risk, return and robustness scores
- Excel and JSON result exports
- OpenAlex, Crossref and arXiv strategy discovery
- `gpt-4o-mini` structured strategy extraction
- Human approval workflow for discovered strategies
- Catalogue-first Streamlit dashboard with separate discovery, review, processing, logs and data-management pages

## Keys and accounts

Required:

1. **Finnhub Premium API key** for market and company data.
2. **OpenAI API key** for strategy extraction with `gpt-4o-mini`.

Recommended:

3. **OpenAlex API key**. OpenAlex access is free; add the key if your account provides one. The code also supports requests without a key where permitted.
4. **OpenAlex email** and **Crossref email** for polite API identification.

Crossref and arXiv do not require API keys for this prototype.

Official references:

- Finnhub API: https://finnhub.io/docs/api
- OpenAI GPT-4o mini: https://platform.openai.com/docs/models/gpt-4o-mini
- OpenAlex Works API: https://developers.openalex.org/api-reference/works
- Crossref REST API: https://www.crossref.org/documentation/retrieve-metadata/rest-api/
- arXiv API: https://info.arxiv.org/help/api/index.html

## Windows Conda setup

Open Anaconda Prompt or Miniforge Prompt in this folder.

```bat
conda env create -f environment.yml
conda activate stock-strategy-prototype
copy .env.example .env
```

Edit `.env` and add your keys:

```text
FINNHUB_API_KEY=...
OPENAI_API_KEY=...
OPENALEX_API_KEY=...
OPENALEX_MAILTO=your_email@example.com
CROSSREF_MAILTO=your_email@example.com
OPENAI_MODEL=gpt-4o-mini
```

## Fastest way to run

```bat
cd /d D:\Finflock\stock_strategy_profilling
conda activate stock-strategy-prototype
set PYTHONPATH=%CD%\src
streamlit run streamlit_app.py
```

Or double-click:

```text
run_dashboard.bat
```

The Streamlit dashboard opens directly to the existing strategy catalogue. It does not require a pipeline run to view the 275 supplied strategy definitions.

## Command-line scripts

### Download Finnhub data

```bat
python scripts\01_download_data.py
```

The downloader stores each dataset separately and writes:

```text
outputs/data_availability.csv
```

It retries failed requests and does not stop the entire run when one endpoint fails.

### Build features

```bat
python scripts\02_build_features.py
```

This produces:

```text
data/processed/feature_panel_daily.parquet
data/processed/feature_panel_hourly.parquet
```

The hourly panel is built only when hourly files exist.

### Backtest, classify and score the current catalogue from the command line

```bat
python scripts\03_backtest_and_score.py
```

For a quick smoke run:

```bat
python scripts\03_backtest_and_score.py --limit 10
```

### Process the existing catalogue into the structured catalogue layout

This uses only the current strategy CSV/JSON files and already generated feature panels. It does not redownload Finnhub data, rebuild features, or modify `inputs/universe_49.json`.

```bat
cd /d D:\Finflock\stock_strategy_profilling
conda activate stock-strategy-prototype
set PYTHONPATH=%CD%\src
python scripts\process_existing_catalogue.py
```

For a small smoke run:

```bat
python scripts\process_existing_catalogue.py --limit 5
```

Outputs are written atomically to:

```text
catalogue/strategies/STK-001.json
catalogue/catalogue.json
catalogue/catalogue.csv
catalogue/catalogue.xlsx
outputs/backtests/STK-001/equity_curve.parquet
outputs/backtests/STK-001/trades.parquet
outputs/backtests/STK-001/signals.parquet
outputs/backtests/STK-001/metrics.json
outputs/runs/<run_id>/summary.json
outputs/runs/<run_id>/failures.csv
outputs/runs/<run_id>/run.log
```

### Discover new strategies

```bat
python scripts\04_discover_strategies.py
```

New candidates are written to:

```text
outputs/discovery_pending/
```

Review them in Streamlit before any backtesting or catalogue inclusion.

### Run the whole pipeline

```bat
python scripts\06_run_full_pipeline.py
```

Useful options:

```bat
python scripts\06_run_full_pipeline.py --skip-download --skip-discovery
python scripts\06_run_full_pipeline.py --limit 10
```

## Corrected dashboard workflow

### 1. Viewing existing strategies

Open Streamlit and use:

- **Catalogue Overview** for counts, bucket/family charts, risk-return charts and implementation status.
- **Strategy Explorer** for filtering, sorting and selecting strategies.
- **Strategy Details** for definitions, classifications, raw metrics, scores and stored chart data.

Existing strategies are loaded from:

```text
inputs/strategy_definitions.json
inputs/strategy_catalogue.csv
outputs/strategy_json/definitions/
```

Existing strategy definitions are treated as a read-only library unless a pipeline step explicitly writes an approved, successfully processed new strategy.

### 2. Finding new strategies

Use **Find New Strategies** to search free research sources:

```text
OpenAlex
Crossref
arXiv
```

`gpt-4o-mini` extracts structured candidate rules only. It does not calculate returns, drawdowns, Sharpe ratios, horizon buckets or risk-return scores.

Candidate files are stored before approval in:

```text
catalogue/candidates/
```

### 3. Reviewing candidates

Use **Review New Strategies** to inspect extracted rules, source metadata, duplicate checks, implementability checks, missing fields and warnings.

Human actions are:

- Approve
- Reject
- Edit extracted fields
- Mark duplicate
- Save reviewer note

Approval moves the candidate to:

```text
catalogue/approved/
```

Approval alone does not add the strategy to the permanent catalogue.

### 4. Processing approved strategies

Use **Process Approved Strategies** to backtest only approved new candidates. The visible maximum-number input limits the selected batch.

For each approved strategy the processor runs:

- schema validation;
- duplicate recheck;
- required-data and feature-availability checks;
- deterministic backtest;
- horizon metric calculation;
- deterministic bucket classification;
- risk, return, risk-adjusted and robustness scoring;
- result export;
- catalogue update after success.

Failed, duplicate or unimplementable candidates are not promoted. Successful processed strategies are appended to the main JSON and CSV catalogue and then appear in the explorer.

### 5. Updating market data

Use **Data Management** for explicit data operations:

- **Update market data** updates daily/hourly price files.
- **Update fundamentals** updates company/fundamental endpoints.
- **Rebuild features** rebuilds processed feature panels.

These operations do not run automatically when the dashboard starts.

## Pipeline internals

### 1. Data collection

The downloader reads `inputs/universe_49.json` and collects:

- daily OHLCV;
- hourly OHLCV;
- company profiles;
- basic financial metrics;
- reported quarterly and annual financial statements;
- earnings surprises;
- analyst recommendations;
- EPS and revenue estimates;
- dividends and splits.

SPY is downloaded only as a benchmark. It is not part of the stock-selection universe.

### 2. Feature construction

The feature builder creates common price and accounting variables, including:

- returns and momentum;
- moving averages;
- RSI, MACD, Bollinger bands, ATR and ADX;
- volume and liquidity;
- volatility and drawdown;
- profitability, growth, leverage and cash-flow fields where Finnhub data is available;
- cross-sectional value, quality, growth, momentum and financial-strength scores.

Reported financial data is joined from the first day after its reported filing date to reduce look-ahead bias.

### 3. Strategy readiness check

Every one of the 275 existing strategies is inspected.

A strategy is labelled:

- `BACKTEST_READY` when every required field and ranking rule is available;
- `MISSING_DATA` when one or more required fields are unavailable;
- `RULES_INCOMPLETE` when the catalogue does not contain a usable ranking rule;
- `BACKTEST_FAILED` when execution fails after passing the initial check.

The project does not invent performance for unsupported strategies.

### 4. Portfolio backtest

The default portfolio settings are:

- top 10 stocks;
- equal weights;
- both long-only and long-short variants where permitted;
- long-short portfolios use equal long and short gross allocations;
- 10 basis points per side for daily strategies;
- 20 basis points per side for `Now` strategies;
- positions become active after the signal date;
- the equal-weighted 49-stock universe and SPY are both reported as benchmarks.

These settings are editable in `config/config.yaml`.

### 5. Quantitative horizon classification

The final bucket is not assigned by the LLM. It is calculated from four measured variables:

1. median holding period;
2. signal half-life;
3. observed rebalance interval;
4. entry-delay tolerance.

The effective horizon is a weighted geometric average:

```text
60% median holding period
20% signal half-life
10% rebalance interval
10% entry-delay tolerance
```

Bucket boundaries use trading days:

| Bucket | Effective horizon |
|---|---:|
| Now | up to 21 days |
| Hurry | more than 21 to 63 days |
| Fast | more than 63 to 252 days |
| Build | more than 252 to 756 days |
| Grow | more than 756 to 1,764 days |
| Compound | more than 1,764 days |

A separate classification confidence score measures data completeness, number of trades, agreement between the four horizon measures and temporal stability.

### 6. Risk-return measurement

Raw metrics include:

- net and gross annualized return;
- excess return;
- volatility;
- downside deviation;
- maximum and average drawdown;
- expected shortfall;
- loss probability over the strategy's measured horizon;
- recovery duration;
- Sharpe, Sortino and Calmar ratios;
- win rate, payoff ratio and profit factor;
- turnover and transaction-cost drag;
- train, validation and test performance.

Peer-relative scores are calculated within the same horizon bucket and portfolio variant:

- Return Score
- Risk Score
- Risk-Adjusted Score
- Robustness Score
- Final Risk-Return Score

Raw metrics are always preserved. The score is only a normalized comparison layer.

### 7. Strategy discovery and approval

The discovery process:

1. searches OpenAlex, Crossref and arXiv;
2. collects paper metadata and abstracts;
3. uses `gpt-4o-mini` to extract a strict strategy schema;
4. checks for duplicates using names, aliases, features and rule fingerprints;
5. writes candidates to the pending-review folder;
6. waits for human approval;
7. processes only approved candidates;
8. promotes only successfully processed candidates into the strategy catalogue.

The LLM extracts and structures strategy rules. Deterministic Python code performs validation, backtesting, classification and scoring.

## Main outputs

```text
outputs/strategy_classification_results.xlsx
outputs/strategy_results_combined.json
outputs/excel/strategy_classification_results.xlsx
outputs/combined/strategy_results_combined.json
outputs/strategy_results.csv
outputs/strategy_readiness.csv
outputs/strategy_statuses.csv
outputs/data_availability.csv
outputs/strategy_json/*.json
outputs/equity_curves/*.parquet
outputs/trades/*.parquet
outputs/runs/*.log
catalogue/candidates/*.json
catalogue/approved/*.json
catalogue/rejected/*.json
```

The Excel workbook includes:

- Dashboard
- Results
- Catalogue
- Readiness
- Statuses
- Data Availability

Each successful strategy variant also gets its own JSON record with entry and exit rules, raw metrics, classification inputs, final bucket, scores and output file references.

## Important prototype limitations

- The 49-stock universe is selected from current, mostly large and liquid companies. It is not a historical point-in-time US market universe.
- Results therefore contain survivorship and selection bias.
- Small-cap, distressed, delisting and broad anomaly strategies cannot be validated properly on this universe.
- Historical fundamentals depend on Finnhub coverage and field consistency.
- Generic text exit rules are reduced to scheduled portfolio rebalancing unless an explicit machine-readable exit is available.
- Hourly data is used for `Now` strategies, but this is not a tick-level execution model.
- The code records unsupported strategies rather than forcing a backtest.

Use the results as **49-stock pilot evidence**, not as proof of universal strategy performance.

## Recommended first use

1. Add API keys to `.env`.
2. Start Streamlit.
3. Open **Catalogue Overview** and confirm the existing strategies are visible.
4. Use **Strategy Explorer** and **Strategy Details** to inspect the supplied library.
5. Use **Find New Strategies** only when you want additional research candidates.
6. Use **Review New Strategies** to approve or reject candidates.
7. Use **Process Approved Strategies** to backtest approved candidates.
8. Use **Data Management** only when market or feature data needs an explicit update.

The dashboard shows progress bars and status text for research, extraction, validation, backtesting, scoring, export and data-management runs. Logs are written to `outputs/runs/`.
