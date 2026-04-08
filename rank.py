from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Iterable, List, Set

from models import Paper


class Ranker:
    DOMAIN_TERMS = {
        "closed-loop",
        "stimulation",
        "microstimulation",
        "dbs",
        "optogenetic",
        "cortex",
        "neural",
        "brain",
        "representation",
        "coding",
        "bci",
        "prosthetic",
        "electrode",
    }
    OFF_DOMAIN_TERMS = {
        "quantum",
        "adaptive optics",
        "topological code",
        "audio signal",
        "polynomial chaos",
        "satellite",
    }

    def __init__(self, w_relevance: float = 0.42, w_recency: float = 0.16, w_citation: float = 0.2) -> None:
        self.w_relevance = w_relevance
        self.w_recency = w_recency
        self.w_citation = w_citation

    def rank(self, papers: List[Paper], topic: str, queries: Iterable[str]) -> List[Paper]:
        if not papers:
            return papers

        query_terms = self._tokenize(topic)
        for q in queries:
            query_terms.update(self._tokenize(q))

        citation_max = max((p.citation_count for p in papers), default=1)
        current_year = datetime.utcnow().year

        for paper in papers:
            relevance = self._relevance_score(paper, query_terms)
            recency = self._recency_score(paper.year, current_year)
            citation = self._citation_score(paper.citation_count, citation_max)
            domain = self._domain_score(paper)
            source = self._source_score(paper.source)
            penalty = self._off_domain_penalty(paper)
            score = (
                self.w_relevance * relevance
                + self.w_recency * recency
                + self.w_citation * citation
                + 0.14 * domain
                + 0.08 * source
                - penalty
            )
            paper.score = float(score)
            paper.score_breakdown = {
                "semantic_relevance": round(relevance, 4),
                "recency": round(recency, 4),
                "citation": round(citation, 4),
                "domain": round(domain, 4),
                "source_quality": round(source, 4),
                "off_domain_penalty": round(penalty, 4),
            }

        return sorted(papers, key=lambda p: p.score, reverse=True)

    def _relevance_score(self, paper: Paper, query_terms: Set[str]) -> float:
        doc_terms = self._tokenize(f"{paper.title} {paper.abstract}")
        if not query_terms or not doc_terms:
            return 0.0
        overlap = len(query_terms.intersection(doc_terms))
        return min(1.0, overlap / max(8.0, len(query_terms) * 0.5))

    def _recency_score(self, year: int | None, current_year: int) -> float:
        if not year:
            return 0.2
        age = max(0, current_year - year)
        # Smoothly decays over ~15 years.
        return max(0.0, min(1.0, math.exp(-age / 8.0)))

    def _citation_score(self, citations: int, citation_max: int) -> float:
        if citation_max <= 0:
            return 0.0
        return math.log1p(citations) / math.log1p(citation_max)

    def _domain_score(self, paper: Paper) -> float:
        text = f"{paper.title} {paper.abstract}".lower()
        hits = sum(1 for t in self.DOMAIN_TERMS if t in text)
        return min(1.0, hits / 6.0)

    @staticmethod
    def _source_score(source: str) -> float:
        if source == "semantic_scholar":
            return 1.0
        if source == "semantic_scholar_citation_chain":
            return 0.9
        if source == "arxiv":
            return 0.75
        return 0.6

    def _off_domain_penalty(self, paper: Paper) -> float:
        text = f"{paper.title} {paper.abstract}".lower()
        hits = sum(1 for t in self.OFF_DOMAIN_TERMS if t in text)
        if hits <= 0:
            return 0.0
        return min(0.3, 0.12 * hits)

    @staticmethod
    def _tokenize(text: str) -> Set[str]:
        stop = {
            "the",
            "and",
            "for",
            "with",
            "from",
            "that",
            "this",
            "into",
            "using",
            "through",
            "toward",
            "between",
            "study",
            "analysis",
            "based",
            "neural",
            "brain",
        }
        tokens = set(re.findall(r"[a-zA-Z][a-zA-Z0-9\-]{2,}", text.lower()))
        return {t for t in tokens if t not in stop}
