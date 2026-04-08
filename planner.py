from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Set


@dataclass
class Plan:
    refined_question: str
    subtopics: List[str]
    alternative_phrasings: List[str]
    related_concepts: List[str]
    refined_queries: List[str]

    def to_dict(self) -> Dict[str, List[str] | str]:
        return {
            "refined_question": self.refined_question,
            "subtopics": self.subtopics,
            "alternative_phrasings": self.alternative_phrasings,
            "related_concepts": self.related_concepts,
            "refined_queries": self.refined_queries,
        }


class Planner:
    DOMAIN_PRIORS: Dict[str, List[str]] = {
        "closed-loop": ["adaptive stimulation", "feedback control", "real-time decoding"],
        "writing": ["neural state induction", "information insertion", "activity pattern sculpting"],
        "representations": ["population code", "latent manifold", "task-relevant neural dynamics"],
        "bci": ["brain-computer interface", "motor cortex decoding", "bidirectional interface"],
        "causal": ["perturbation", "stimulation causal inference", "counterfactual control"],
    }

    def _normalize(self, text: str) -> str:
        return re.sub(r"\s+", " ", text.strip())

    def _keyword_set(self, topic: str) -> Set[str]:
        tokens = re.findall(r"[a-zA-Z0-9\-]+", topic.lower())
        return set(tokens)

    def create_plan(self, topic: str, n_queries: int = 5) -> Plan:
        topic_norm = self._normalize(topic)
        keywords = self._keyword_set(topic_norm)

        subtopics = [
            "Closed-loop stimulation architectures for online control",
            "Neural representation writing and targeted manifold shaping",
            "Causal perturbation experiments in circuit-level coding",
            "Bidirectional BCI and cognitive prosthetic implementations",
            "Recording modality constraints for closed-loop adaptation",
        ]

        alternatives = [
            f"adaptive neural stimulation for {topic_norm}",
            f"causal neural intervention for {topic_norm}",
            f"bidirectional BCI approaches to {topic_norm}",
            f"real-time neural decoding and stimulation for {topic_norm}",
        ]

        related: Set[str] = set()
        for key, expansions in self.DOMAIN_PRIORS.items():
            if key in keywords or key.replace("-", "") in keywords:
                related.update(expansions)

        if not related:
            for expansions in self.DOMAIN_PRIORS.values():
                related.update(expansions[:1])

        candidates = [
            "closed-loop neural stimulation representation writing motor cortex",
            "causal perturbation closed-loop brain stimulation neural coding",
            "bidirectional BCI intracortical stimulation neural state induction",
            "cognitive prosthetic closed-loop decoding microstimulation",
            "adaptive stimulation latent manifold neural representations",
            "closed-loop deep brain stimulation cortical representation",
            "optogenetic closed-loop causal neural circuit intervention",
        ]

        for alt in alternatives:
            candidates.append(alt)
        for concept in sorted(related):
            candidates.append(f"{topic_norm} {concept}")

        refined_queries = self._dedupe_keep_order(candidates)[: max(3, min(5, n_queries))]

        refined_question = (
            "How can closed-loop neural stimulation systems causally write or reshape neural "
            "representations relevant for behavior, especially in bidirectional BCI and cognitive prosthetics?"
        )

        return Plan(
            refined_question=refined_question,
            subtopics=subtopics,
            alternative_phrasings=alternatives,
            related_concepts=sorted(related),
            refined_queries=refined_queries,
        )

    def refine_queries(
        self,
        topic: str,
        critique_feedback: Dict[str, object],
        previous_queries: List[str],
        target_count: int = 5,
    ) -> List[str]:
        missing = critique_feedback.get("missing_perspectives", []) or []
        weaknesses = critique_feedback.get("weaknesses", []) or []

        additions: List[str] = []
        for item in missing:
            additions.append(f"{item} closed-loop neural stimulation")
        for item in weaknesses:
            additions.append(f"{item} neural representation stimulation")

        # Add method-diverse rescue queries to reduce bias in later iterations.
        rescue = [
            "randomized sham-controlled closed-loop neural stimulation",
            "optogenetic causal perturbation neural representation writing",
            "human intracranial bidirectional BCI stimulation trial",
            "non-invasive TMS EEG closed-loop neural decoding",
            "manifold-targeted cortical microstimulation",
        ]
        additions.extend(rescue)

        merged = self._dedupe_keep_order(previous_queries + additions)
        return merged[: max(3, target_count)]

    @staticmethod
    def _dedupe_keep_order(items: List[str]) -> List[str]:
        seen: Set[str] = set()
        out: List[str] = []
        for item in items:
            norm = item.strip().lower()
            if not norm or norm in seen:
                continue
            seen.add(norm)
            out.append(item.strip())
        return out
