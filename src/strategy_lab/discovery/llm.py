from __future__ import annotations

import os
from typing import Any

from openai import OpenAI

from strategy_lab.discovery.sources import ResearchRecord
from strategy_lab.models import DiscoveryCandidate


SYSTEM_PROMPT = """You extract implementable, stock-only trading or investment strategies from research metadata.
Return a strategy only when the source describes a measurable rule that can select or trade individual common stocks.
Exclude options, futures, ETFs, funds, crypto, FX, asset allocation, and purely discretionary philosophies.
Do not invent numerical thresholds. When the source does not specify a rule, describe it clearly and add the field name to inferred_fields.
The output must be suitable for a later deterministic validator and backtester.
For field_provenance, return a list of objects with field_name, value, source, source_location, confidence and extracted_or_inferred.
For screening rule values, return strings. Use a JSON-like string for ranges, such as "[0.1, 0.3]".
Do not calculate returns, volatility, drawdowns, Sharpe ratio, horizon bucket or risk-return scores.
"""


class StrategyExtractor:
    def __init__(self, model: str = "gpt-4o-mini") -> None:
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY is missing. Add it to .env.")
        self.client = OpenAI()
        self.model = model

    def extract(self, record: ResearchRecord) -> DiscoveryCandidate:
        user_prompt = f"""Source: {record.source}
Title: {record.title}
Year: {record.year}
Authors: {', '.join(record.authors)}
URL: {record.url}
Abstract or summary:
{record.abstract[:12000]}

Extract one implementable stock strategy. If the source is not an implementable stock strategy, set extraction confidence below 20 and explain the limitation in limitations.
"""
        # Newer SDK path.
        try:
            response = self.client.responses.parse(
                model=self.model,
                input=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                text_format=DiscoveryCandidate,
            )
            candidate = response.output_parsed
            if candidate is None:
                raise RuntimeError("OpenAI returned no parsed strategy")
            return candidate
        except (AttributeError, TypeError):
            # Compatibility path for earlier 1.x SDKs.
            completion = self.client.beta.chat.completions.parse(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                response_format=DiscoveryCandidate,
            )
            candidate = completion.choices[0].message.parsed
            if candidate is None:
                raise RuntimeError("OpenAI returned no parsed strategy")
            return candidate
