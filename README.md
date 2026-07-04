# 49-Stock Strategy Classification Prototype

This project downloads market and company data for the supplied 49 US stocks, evaluates the existing 275 stock strategies, assigns each backtested strategy to a time-horizon bucket, calculates risk-return scores, and presents the results in Streamlit.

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
- Streamlit dashboard with progress bars and run controls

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
conda activate stock-strategy-prototype
set PYTHONPATH=%CD%\src
streamlit run streamlit_app.py
```

Or double-click:

```text
run_dashboard.bat
```

The Streamlit **Pipeline** tab can run each stage separately or run the complete pipeline.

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

### Backtest, classify and score

```bat
python scripts\03_backtest_and_score.py
```

For a quick smoke run:

```bat
python scripts\03_backtest_and_score.py --limit 10
```

### Discover new strategies

```bat
python scripts\04_discover_strategies.py
```

New candidates are written to:

```text
outputs/discovery_pending/
```

Review them in Streamlit before promoting them into the catalogue.

### Run the whole pipeline

```bat
python scripts\06_run_full_pipeline.py
```

Useful options:

```bat
python scripts\06_run_full_pipeline.py --skip-download --skip-discovery
python scripts\06_run_full_pipeline.py --limit 10
```

## Project flow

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

### 7. Strategy discovery

The discovery process:

1. searches OpenAlex, Crossref and arXiv;
2. collects paper metadata and abstracts;
3. uses `gpt-4o-mini` to extract a strict strategy schema;
4. checks for duplicates using names, aliases, features and rule fingerprints;
5. writes candidates to the pending-review folder;
6. waits for human approval;
7. promotes approved candidates into the strategy catalogue;
8. checks data availability and backtests eligible candidates.

The LLM extracts and structures strategy rules. Deterministic Python code performs validation, backtesting, classification and scoring.

## Main outputs

```text
outputs/strategy_classification_results.xlsx
outputs/strategy_results_combined.json
outputs/strategy_results.csv
outputs/strategy_readiness.csv
outputs/strategy_statuses.csv
outputs/data_availability.csv
outputs/strategy_json/*.json
outputs/equity_curves/*.parquet
outputs/trades/*.parquet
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

## Recommended first run

1. Add API keys to `.env`.
2. Start Streamlit.
3. Run **Download data**.
4. Inspect the Data Status tab.
5. Run **Build features**.
6. Run **Backtest and score** with a strategy limit of 10.
7. Confirm the Excel and JSON outputs.
8. Run all 275 strategies.
9. Run strategy discovery only after the existing catalogue works correctly.
