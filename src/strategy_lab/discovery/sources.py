from __future__ import annotations

import html
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, asdict
from typing import Any
from urllib.parse import quote_plus

import requests


@dataclass
class ResearchRecord:
    source: str
    title: str
    abstract: str
    url: str | None
    year: int | None
    authors: list[str]
    external_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _strip_html(value: str | None) -> str:
    if not value:
        return ""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(value))).strip()


def _openalex_abstract(inverted: dict[str, list[int]] | None) -> str:
    if not inverted:
        return ""
    words: list[tuple[int, str]] = []
    for word, positions in inverted.items():
        words.extend((position, word) for position in positions)
    return " ".join(word for _, word in sorted(words))


class OpenAlexSource:
    def __init__(self, timeout: int = 30) -> None:
        self.timeout = timeout
        self.api_key = os.getenv("OPENALEX_API_KEY", "").strip()
        self.mailto = os.getenv("OPENALEX_MAILTO", "").strip()

    def search(self, query: str, limit: int) -> list[ResearchRecord]:
        params: dict[str, Any] = {
            "search": query,
            "per-page": min(limit, 100),
            "select": "id,display_name,publication_year,authorships,abstract_inverted_index,primary_location,doi",
        }
        if self.api_key:
            params["api_key"] = self.api_key
        if self.mailto:
            params["mailto"] = self.mailto
        response = requests.get("https://api.openalex.org/works", params=params, timeout=self.timeout)
        response.raise_for_status()
        records = []
        for item in response.json().get("results", []):
            location = item.get("primary_location") or {}
            url = location.get("landing_page_url") or item.get("doi") or item.get("id")
            records.append(
                ResearchRecord(
                    source="openalex",
                    title=item.get("display_name", ""),
                    abstract=_openalex_abstract(item.get("abstract_inverted_index")),
                    url=url,
                    year=item.get("publication_year"),
                    authors=[
                        authorship.get("author", {}).get("display_name", "")
                        for authorship in item.get("authorships", [])
                        if authorship.get("author")
                    ],
                    external_id=item.get("id"),
                )
            )
        return records


class CrossrefSource:
    def __init__(self, timeout: int = 30) -> None:
        self.timeout = timeout
        self.mailto = os.getenv("CROSSREF_MAILTO", "").strip()

    def search(self, query: str, limit: int) -> list[ResearchRecord]:
        params: dict[str, Any] = {
            "query.bibliographic": query,
            "rows": min(limit, 100),
            "select": "DOI,title,abstract,author,published,URL",
        }
        if self.mailto:
            params["mailto"] = self.mailto
        headers = {"User-Agent": f"strategy-lab-prototype/1.0 (mailto:{self.mailto or 'unknown'})"}
        response = requests.get("https://api.crossref.org/works", params=params, headers=headers, timeout=self.timeout)
        response.raise_for_status()
        records = []
        for item in response.json().get("message", {}).get("items", []):
            title = (item.get("title") or [""])[0]
            date_parts = ((item.get("published") or {}).get("date-parts") or [[None]])[0]
            year = date_parts[0] if date_parts else None
            authors = [
                " ".join(part for part in (author.get("given"), author.get("family")) if part)
                for author in item.get("author", [])
            ]
            records.append(
                ResearchRecord(
                    source="crossref",
                    title=title,
                    abstract=_strip_html(item.get("abstract")),
                    url=item.get("URL"),
                    year=year,
                    authors=authors,
                    external_id=item.get("DOI"),
                )
            )
        return records


class ArxivSource:
    NAMESPACE = {"atom": "http://www.w3.org/2005/Atom"}

    def __init__(self, timeout: int = 30) -> None:
        self.timeout = timeout

    def search(self, query: str, limit: int) -> list[ResearchRecord]:
        url = (
            "https://export.arxiv.org/api/query?"
            f"search_query=all:{quote_plus(query)}&start=0&max_results={min(limit, 50)}&sortBy=relevance"
        )
        response = requests.get(url, headers={"User-Agent": "strategy-lab-prototype/1.0"}, timeout=self.timeout)
        response.raise_for_status()
        root = ET.fromstring(response.text)
        records = []
        for entry in root.findall("atom:entry", self.NAMESPACE):
            title = " ".join((entry.findtext("atom:title", default="", namespaces=self.NAMESPACE)).split())
            abstract = " ".join((entry.findtext("atom:summary", default="", namespaces=self.NAMESPACE)).split())
            published = entry.findtext("atom:published", default="", namespaces=self.NAMESPACE)
            authors = [
                author.findtext("atom:name", default="", namespaces=self.NAMESPACE)
                for author in entry.findall("atom:author", self.NAMESPACE)
            ]
            external_id = entry.findtext("atom:id", default="", namespaces=self.NAMESPACE)
            records.append(
                ResearchRecord(
                    source="arxiv",
                    title=title,
                    abstract=abstract,
                    url=external_id,
                    year=int(published[:4]) if published[:4].isdigit() else None,
                    authors=authors,
                    external_id=external_id,
                )
            )
        return records


def build_sources(names: list[str]):
    available = {
        "openalex": OpenAlexSource,
        "crossref": CrossrefSource,
        "arxiv": ArxivSource,
    }
    return [available[name]() for name in names if name in available]
