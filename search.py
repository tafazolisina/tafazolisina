from __future__ import annotations

import hashlib
import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

from models import Paper


class SearchEngine:
    NEURAL_TERMS = {
        "neural",
        "neuronal",
        "brain",
        "cortex",
        "cortical",
        "bci",
        "electrophysiology",
        "ecog",
        "eeg",
        "neuro",
    }
    INTERVENTION_TERMS = {
        "stimulation",
        "microstimulation",
        "closed-loop",
        "closed loop",
        "feedback",
        "adaptive",
        "dbs",
        "optogenetic",
        "intervention",
        "perturbation",
    }

    def __init__(
        self,
        cache_dir: str = ".cache",
        semantic_limit: int = 20,
        arxiv_limit: int = 12,
        citation_chaining: bool = True,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.semantic_limit = semantic_limit
        self.arxiv_limit = arxiv_limit
        self.citation_chaining = citation_chaining

    def search_queries(self, queries: List[str]) -> List[Paper]:
        papers: List[Paper] = []
        for query in queries:
            semantic = self._cached_call(
                key=f"semantic::{query}::{self.semantic_limit}",
                fetch_fn=lambda q=query: self._search_semantic_scholar(q, self.semantic_limit),
            )
            papers.extend(semantic)

            arxiv = self._cached_call(
                key=f"arxiv::{query}::{self.arxiv_limit}",
                fetch_fn=lambda q=query: self._search_arxiv(q, self.arxiv_limit),
            )
            papers.extend(arxiv)

        deduped = self._dedupe_papers(papers)
        if self.citation_chaining and deduped:
            top_seed = sorted(deduped, key=lambda p: p.citation_count, reverse=True)[:3]
            chained: List[Paper] = []
            for seed in top_seed:
                if seed.source != "semantic_scholar":
                    continue
                chain_results = self._cached_call(
                    key=f"citations::{seed.paper_id}",
                    fetch_fn=lambda s=seed: self._fetch_citing_papers(s.paper_id, s.query),
                )
                chained.extend(chain_results)
            deduped = self._dedupe_papers(deduped + chained)

        return deduped

    def _cached_call(self, key: str, fetch_fn):
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]
        path = self.cache_dir / f"{digest}.json"
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                payload = json.load(f)
            return [Paper(**item) for item in payload]

        data = fetch_fn()
        with path.open("w", encoding="utf-8") as f:
            json.dump([asdict(p) for p in data], f, indent=2)
        return data

    def _fetch_json(self, url: str, timeout: int = 30, retries: int = 3) -> Optional[Dict]:
        for attempt in range(retries):
            try:
                req = urllib.request.Request(
                    url,
                    headers={
                        "User-Agent": "autonomous-neuro-lit-agent/1.0",
                        "Accept": "application/json",
                    },
                )
                with urllib.request.urlopen(req, timeout=timeout) as response:
                    body = response.read().decode("utf-8")
                    return json.loads(body)
            except Exception:
                if attempt == retries - 1:
                    return None
                time.sleep(1.5 * (attempt + 1))
        return None

    def _fetch_text(self, url: str, timeout: int = 30, retries: int = 3) -> Optional[str]:
        for attempt in range(retries):
            try:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "autonomous-neuro-lit-agent/1.0"},
                )
                with urllib.request.urlopen(req, timeout=timeout) as response:
                    return response.read().decode("utf-8")
            except Exception:
                if attempt == retries - 1:
                    return None
                time.sleep(1.5 * (attempt + 1))
        return None

    def _search_semantic_scholar(self, query: str, limit: int) -> List[Paper]:
        encoded = urllib.parse.quote(query)
        fields = ",".join(
            [
                "paperId",
                "title",
                "abstract",
                "year",
                "citationCount",
                "url",
                "authors",
                "venue",
                "externalIds",
            ]
        )
        url = (
            "https://api.semanticscholar.org/graph/v1/paper/search"
            f"?query={encoded}&limit={limit}&fields={fields}"
        )
        payload = self._fetch_json(url) or {}
        data = payload.get("data", []) or []

        papers: List[Paper] = []
        for item in data:
            title = (item.get("title") or "").strip()
            abstract = (item.get("abstract") or "").strip()
            if not title:
                continue
            if not self._passes_relevance_guard(title, abstract):
                continue
            papers.append(
                Paper(
                    paper_id=str(item.get("paperId") or f"ss-{hash(title)}"),
                    title=title,
                    abstract=abstract,
                    year=item.get("year"),
                    citation_count=int(item.get("citationCount") or 0),
                    url=item.get("url") or "",
                    source="semantic_scholar",
                    query=query,
                    authors=[a.get("name", "") for a in (item.get("authors") or []) if a.get("name")],
                    venue=item.get("venue") or "",
                    external_ids=item.get("externalIds") or {},
                )
            )
        return papers

    def _fetch_citing_papers(self, paper_id: str, query: str, limit: int = 10) -> List[Paper]:
        fields = ",".join(
            [
                "citingPaper.paperId",
                "citingPaper.title",
                "citingPaper.abstract",
                "citingPaper.year",
                "citingPaper.citationCount",
                "citingPaper.url",
                "citingPaper.authors",
                "citingPaper.venue",
                "citingPaper.externalIds",
            ]
        )
        url = (
            f"https://api.semanticscholar.org/graph/v1/paper/{paper_id}/citations"
            f"?limit={limit}&fields={urllib.parse.quote(fields)}"
        )
        payload = self._fetch_json(url) or {}
        data = payload.get("data", []) or []
        out: List[Paper] = []
        for row in data:
            item = row.get("citingPaper") or {}
            title = (item.get("title") or "").strip()
            if not title:
                continue
            if not self._passes_relevance_guard(title, (item.get("abstract") or "").strip()):
                continue
            out.append(
                Paper(
                    paper_id=str(item.get("paperId") or f"ss-citing-{hash(title)}"),
                    title=title,
                    abstract=(item.get("abstract") or "").strip(),
                    year=item.get("year"),
                    citation_count=int(item.get("citationCount") or 0),
                    url=item.get("url") or "",
                    source="semantic_scholar_citation_chain",
                    query=query,
                    authors=[a.get("name", "") for a in (item.get("authors") or []) if a.get("name")],
                    venue=item.get("venue") or "",
                    external_ids=item.get("externalIds") or {},
                )
            )
        return out

    def _search_arxiv(self, query: str, limit: int) -> List[Paper]:
        escaped = urllib.parse.quote(query)
        url = (
            "http://export.arxiv.org/api/query"
            f"?search_query=all:{escaped}&start=0&max_results={limit}"
            "&sortBy=relevance&sortOrder=descending"
        )
        xml_text = self._fetch_text(url)
        if not xml_text:
            return []

        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError:
            return []

        ns = {
            "atom": "http://www.w3.org/2005/Atom",
            "arxiv": "http://arxiv.org/schemas/atom",
        }
        out: List[Paper] = []
        for entry in root.findall("atom:entry", ns):
            title = (entry.findtext("atom:title", default="", namespaces=ns) or "").strip()
            abstract = (entry.findtext("atom:summary", default="", namespaces=ns) or "").strip()
            id_url = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
            published = (entry.findtext("atom:published", default="", namespaces=ns) or "").strip()
            year = None
            if len(published) >= 4 and published[:4].isdigit():
                year = int(published[:4])
            authors = [
                (node.findtext("atom:name", default="", namespaces=ns) or "").strip()
                for node in entry.findall("atom:author", ns)
            ]
            if not title:
                continue
            if not self._passes_relevance_guard(title, abstract):
                continue
            out.append(
                Paper(
                    paper_id=id_url or f"arxiv-{hash(title)}",
                    title=title,
                    abstract=abstract,
                    year=year,
                    citation_count=0,
                    url=id_url,
                    source="arxiv",
                    query=query,
                    authors=[a for a in authors if a],
                    venue="arXiv",
                    external_ids={},
                )
            )
        return out

    def _dedupe_papers(self, papers: List[Paper]) -> List[Paper]:
        by_key: Dict[str, Paper] = {}
        source_priority = {
            "semantic_scholar": 3,
            "semantic_scholar_citation_chain": 2,
            "arxiv": 1,
        }
        for paper in papers:
            doi = (paper.external_ids.get("DOI") if paper.external_ids else None) or ""
            key = doi.lower().strip() if doi else paper.canonical_title()
            if not key:
                continue
            existing = by_key.get(key)
            if existing is None:
                by_key[key] = paper
                continue
            prefer_new = False
            if source_priority.get(paper.source, 0) > source_priority.get(existing.source, 0):
                prefer_new = True
            elif (paper.abstract and not existing.abstract) or (paper.citation_count > existing.citation_count):
                prefer_new = True
            if prefer_new:
                by_key[key] = paper
        return list(by_key.values())

    def _passes_relevance_guard(self, title: str, abstract: str) -> bool:
        text = f"{title} {abstract}".lower()
        neural_hits = sum(1 for t in self.NEURAL_TERMS if t in text)
        intervention_hits = sum(1 for t in self.INTERVENTION_TERMS if t in text)

        if "brain-computer interface" in text or "bidirectional" in text:
            return neural_hits >= 1 and intervention_hits >= 1
        return neural_hits >= 1 and intervention_hits >= 1
