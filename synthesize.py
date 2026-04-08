from __future__ import annotations

import json
import os
import re
import urllib.request
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

from models import Paper


class Synthesizer:
    def __init__(self, prefer_llm: bool = True) -> None:
        self.prefer_llm = prefer_llm

    def synthesize(self, papers: List[Paper], topic: str, top_n: int = 25) -> Dict[str, object]:
        selected = papers[:top_n]
        if not selected:
            return {
                "core_themes": [],
                "methods": {"stimulation_types": {}, "recording_modalities": {}},
                "converging_findings": [],
                "conflicting_findings": [],
                "coverage": {"papers_used": 0, "with_abstract": 0},
                "confidence": 0.0,
            }

        extractive = self._extractive_synthesis(selected, topic)
        if self.prefer_llm:
            llm_result = self._llm_synthesis(selected, topic)
            if llm_result:
                # Keep LLM output only if references map to actual paper IDs.
                if self._validate_llm_result(llm_result, {p.paper_id for p in selected}):
                    llm_result["coverage"] = extractive["coverage"]
                    llm_result["confidence"] = extractive["confidence"]
                    return llm_result
        return extractive

    def _extractive_synthesis(self, papers: List[Paper], topic: str) -> Dict[str, object]:
        category_rules = {
            "closed_loop_control": ["closed-loop", "adaptive", "feedback", "real-time", "online"],
            "representation_writing": ["write", "induce", "state", "manifold", "population code"],
            "causal_intervention": ["causal", "perturb", "stimulation", "intervention", "optogenetic"],
            "bci_and_prosthetics": ["bci", "prosthetic", "decoder", "bidirectional", "implant"],
            "clinical_translation": ["human", "patient", "clinical", "trial", "disease"],
        }
        stim_rules = {
            "electrical": ["electrical", "microstimulation", "deep brain stimulation", "dbs"],
            "optogenetic": ["optogenetic", "optical stimulation", "opsin"],
            "magnetic": ["tms", "magnetic stimulation"],
            "ultrasound": ["focused ultrasound", "ultrasound stimulation"],
        }
        rec_rules = {
            "intracortical": ["intracortical", "microelectrode", "utah array"],
            "eeg": ["eeg", "electroencephalography"],
            "ecog": ["ecog", "electrocorticography"],
            "fmri": ["fmri", "functional mri"],
            "calcium_imaging": ["calcium imaging", "two-photon", "imaging"],
        }

        theme_hits = defaultdict(list)
        stim_counts = Counter()
        rec_counts = Counter()
        outcome_pos, outcome_neg = [], []

        with_abstract = 0
        for p in papers:
            text = f"{p.title}. {p.abstract}".lower()
            if p.abstract:
                with_abstract += 1

            for cat, keys in category_rules.items():
                if any(k in text for k in keys):
                    theme_hits[cat].append(self._paper_ref(p))
            for cat, keys in stim_rules.items():
                if any(k in text for k in keys):
                    stim_counts[cat] += 1
            for cat, keys in rec_rules.items():
                if any(k in text for k in keys):
                    rec_counts[cat] += 1

            if any(k in text for k in ["improve", "enhance", "increase", "successful", "significant"]):
                outcome_pos.append(self._paper_ref(p))
            if any(k in text for k in ["no significant", "failed", "limited", "inconsistent", "null"]):
                outcome_neg.append(self._paper_ref(p))

        core_themes = []
        for theme, refs in sorted(theme_hits.items(), key=lambda kv: len(kv[1]), reverse=True):
            core_themes.append(
                {
                    "theme": theme,
                    "support_count": len(refs),
                    "evidence": refs[:8],
                }
            )

        converging = []
        if outcome_pos:
            converging.append(
                {
                    "claim": "Multiple papers report performance or representational improvements under closed-loop or adaptive stimulation.",
                    "evidence": outcome_pos[:10],
                }
            )
        if theme_hits.get("causal_intervention"):
            converging.append(
                {
                    "claim": "Causal perturbation framing appears repeatedly, but methodological rigor varies across modalities.",
                    "evidence": theme_hits["causal_intervention"][:10],
                }
            )

        conflicting = []
        if outcome_pos and outcome_neg:
            conflicting.append(
                {
                    "claim": "Reported gains are not uniform; some studies report limited or non-significant effects.",
                    "evidence_positive": outcome_pos[:6],
                    "evidence_negative": outcome_neg[:6],
                }
            )

        abstract_ratio = with_abstract / max(1, len(papers))
        confidence = min(1.0, 0.45 + 0.35 * abstract_ratio + 0.2 * min(1.0, len(core_themes) / 5.0))

        return {
            "core_themes": core_themes,
            "methods": {
                "stimulation_types": dict(stim_counts),
                "recording_modalities": dict(rec_counts),
            },
            "converging_findings": converging,
            "conflicting_findings": conflicting,
            "coverage": {"papers_used": len(papers), "with_abstract": with_abstract},
            "confidence": round(confidence, 3),
            "topic": topic,
        }

    def _llm_synthesis(self, papers: List[Paper], topic: str) -> Dict[str, object] | None:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            return None
        evidence = [
            {
                "paper_id": p.paper_id,
                "title": p.title,
                "abstract": p.abstract,
                "year": p.year,
                "citation_count": p.citation_count,
                "source": p.source,
            }
            for p in papers
        ]
        prompt = (
            "You are a careful scientific synthesis system. Use only the provided evidence JSON. "
            "Do not infer facts not present in title/abstract metadata. "
            "Return strict JSON with keys: core_themes, methods, converging_findings, conflicting_findings.\n"
            f"Topic: {topic}\nEvidence JSON:\n{json.dumps(evidence)[:180000]}"
        )
        body = {
            "model": "gpt-4.1-mini",
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
            "temperature": 0.1,
        }
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as res:
                payload = json.loads(res.read().decode("utf-8"))
            content = payload["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            return parsed
        except Exception:
            return None

    def _validate_llm_result(self, result: Dict[str, object], valid_ids: set[str]) -> bool:
        text = json.dumps(result)
        ids_in_output = set(re.findall(r"[A-Za-z0-9_\-:\.]{8,}", text))
        # Soft validation: ensure at least one valid paper reference exists when IDs are available.
        return not valid_ids or bool(valid_ids.intersection(ids_in_output))

    @staticmethod
    def _paper_ref(paper: Paper) -> Dict[str, object]:
        return {
            "paper_id": paper.paper_id,
            "title": paper.title,
            "year": paper.year,
            "source": paper.source,
        }
