from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from typing import Any

import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential_jitter


class FinnhubError(RuntimeError):
    pass


@dataclass
class RateLimiter:
    min_interval_seconds: float

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        self._last_call = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            remaining = self.min_interval_seconds - (now - self._last_call)
            if remaining > 0:
                time.sleep(remaining)
            self._last_call = time.monotonic()


class FinnhubClient:
    """Small REST client used instead of hiding endpoint behaviour behind a large SDK."""

    BASE_URL = "https://finnhub.io/api/v1"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        min_interval_seconds: float = 0.25,
        timeout_seconds: int = 30,
        max_retries: int = 5,
    ) -> None:
        self.api_key = api_key or os.getenv("FINNHUB_API_KEY")
        if not self.api_key:
            raise ValueError("FINNHUB_API_KEY is missing. Add it to .env.")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.rate_limiter = RateLimiter(min_interval_seconds)
        self.session = requests.Session()
        self.session.headers.update({"X-Finnhub-Token": self.api_key, "User-Agent": "strategy-lab-prototype/1.0"})

    def _request_once(self, endpoint: str, params: dict[str, Any]) -> Any:
        self.rate_limiter.wait()
        response = self.session.get(
            f"{self.BASE_URL}/{endpoint.lstrip('/')}",
            params=params,
            timeout=self.timeout_seconds,
        )
        if response.status_code == 429:
            raise FinnhubError("Finnhub rate limit reached")
        if response.status_code >= 500:
            raise FinnhubError(f"Finnhub server error {response.status_code}")
        if response.status_code >= 400:
            raise FinnhubError(f"Finnhub request failed {response.status_code}: {response.text[:300]}")
        payload = response.json()
        if isinstance(payload, dict) and payload.get("error"):
            raise FinnhubError(str(payload["error"]))
        return payload

    def get(self, endpoint: str, **params: Any) -> Any:
        attempts = max(1, self.max_retries)

        @retry(
            retry=retry_if_exception_type((requests.RequestException, FinnhubError)),
            wait=wait_exponential_jitter(initial=1, max=30),
            stop=stop_after_attempt(attempts),
            reraise=True,
        )
        def wrapped() -> Any:
            return self._request_once(endpoint, params)

        return wrapped()

    def candles(self, symbol: str, resolution: str, start_epoch: int, end_epoch: int) -> dict[str, Any]:
        return self.get("stock/candle", symbol=symbol, resolution=resolution, **{"from": start_epoch, "to": end_epoch})

    def profile(self, symbol: str) -> dict[str, Any]:
        return self.get("stock/profile2", symbol=symbol)

    def basic_financials(self, symbol: str) -> dict[str, Any]:
        return self.get("stock/metric", symbol=symbol, metric="all")

    def reported_financials(self, symbol: str, freq: str) -> dict[str, Any]:
        return self.get("stock/financials-reported", symbol=symbol, freq=freq)

    def earnings(self, symbol: str, limit: int = 120) -> list[dict[str, Any]]:
        return self.get("stock/earnings", symbol=symbol, limit=limit)

    def recommendations(self, symbol: str) -> list[dict[str, Any]]:
        return self.get("stock/recommendation", symbol=symbol)

    def eps_estimates(self, symbol: str, freq: str = "quarterly") -> dict[str, Any]:
        return self.get("stock/eps-estimate", symbol=symbol, freq=freq)

    def revenue_estimates(self, symbol: str, freq: str = "quarterly") -> dict[str, Any]:
        return self.get("stock/revenue-estimate", symbol=symbol, freq=freq)

    def dividends(self, symbol: str, start: str, end: str) -> list[dict[str, Any]]:
        return self.get("stock/dividend2", symbol=symbol, **{"from": start, "to": end})

    def splits(self, symbol: str, start: str, end: str) -> list[dict[str, Any]]:
        return self.get("stock/split", symbol=symbol, **{"from": start, "to": end})

    def company_news(self, symbol: str, start: str, end: str) -> list[dict[str, Any]]:
        return self.get("company-news", symbol=symbol, **{"from": start, "to": end})
