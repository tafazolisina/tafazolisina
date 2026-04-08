from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Paper:
    paper_id: str
    title: str
    abstract: str
    year: Optional[int]
    citation_count: int
    url: str
    source: str
    query: str
    authors: List[str] = field(default_factory=list)
    venue: str = ""
    external_ids: Dict[str, str] = field(default_factory=dict)
    score: float = 0.0
    score_breakdown: Dict[str, float] = field(default_factory=dict)

    def canonical_title(self) -> str:
        normalized = self.title.lower().strip()
        normalized = re.sub(r"[^a-z0-9\s]+", " ", normalized)
        return " ".join(normalized.split())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class IterationRecord:
    iteration: int
    queries: List[str]
    paper_count: int
    top_paper_ids: List[str]
    synthesis: Dict[str, Any]
    critique: Dict[str, Any]
    gaps: List[Dict[str, Any]]
    experiments: List[Dict[str, Any]]
    confidence: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
