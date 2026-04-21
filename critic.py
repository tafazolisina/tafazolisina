from __future__ import annotations

from collections import Counter
from typing import Dict, List

from models import Paper


class Critic:
    def critique(self, papers: List[Paper], synthesis: Dict[str, object]) -> Dict[str, object]:
        weaknesses: List[str] = []
        missing_perspectives: List[str] = []
        issues: List[Dict[str, object]] = []

        methods = synthesis.get("methods", {}) if isinstance(synthesis, dict) else {}
        stim = methods.get("stimulation_types", {}) if isinstance(methods, dict) else {}
        rec = methods.get("recording_modalities", {}) if isinstance(methods, dict) else {}

        if not stim or len(stim) < 2:
            missing_perspectives.append("diverse stimulation modalities")
            issues.append(
                {
                    "severity": "high",
                    "issue": "Method bias toward limited stimulation modalities.",
                    "why_it_matters": "Bias weakens generality across circuit interventions.",
                }
            )

        if not rec or len(rec) < 2:
            missing_perspectives.append("diverse recording modalities")
            issues.append(
                {
                    "severity": "medium",
                    "issue": "Recording modalities are narrow.",
                    "why_it_matters": "Representation claims may not transfer across readouts.",
                }
            )

        causal_keywords = [
            "causal",
            "randomized",
            "sham",
            "perturb",
            "lesion",
            "optogenetic",
            "counterfactual",
        ]
        causal_hits = 0
        for p in papers:
            text = f"{p.title} {p.abstract}".lower()
            if any(k in text for k in causal_keywords):
                causal_hits += 1
        causal_ratio = causal_hits / max(1, len(papers))
        if causal_ratio < 0.2:
            weaknesses.append("limited causal evidence")
            issues.append(
                {
                    "severity": "high",
                    "issue": "Most papers do not provide explicit causal intervention evidence.",
                    "why_it_matters": "Closed-loop writing claims risk being correlational.",
                }
            )

        if not synthesis.get("conflicting_findings"):
            weaknesses.append("insufficient treatment of conflicting findings")
            issues.append(
                {
                    "severity": "medium",
                    "issue": "Synthesis lacks negative or mixed outcomes.",
                    "why_it_matters": "Overly optimistic narrative can hide reproducibility risk.",
                }
            )

        if len(papers) < 25:
            weaknesses.append("small evidence base")
            issues.append(
                {
                    "severity": "medium",
                    "issue": "Limited paper set after retrieval and deduplication.",
                    "why_it_matters": "Broader search likely needed for robust conclusions.",
                }
            )

        confidence = synthesis.get("confidence", 0.0)
        if isinstance(confidence, (int, float)) and confidence < 0.6:
            weaknesses.append("low synthesis confidence")

        topic_specific_terms = [
            "representation",
            "manifold",
            "population code",
            "encoding",
            "decode",
            "state induction",
            "write",
            "writing",
        ]
        topic_specific_hits = 0
        for p in papers:
            text = f"{p.title} {p.abstract}".lower()
            if any(term in text for term in topic_specific_terms):
                topic_specific_hits += 1
        topic_specific_ratio = topic_specific_hits / max(1, len(papers))
        if topic_specific_ratio < 0.35:
            weaknesses.append("limited representation-specific evidence")
            missing_perspectives.append("explicit neural representation writing evidence")
            issues.append(
                {
                    "severity": "high",
                    "issue": "Only a minority of papers directly discuss representation writing/encoding mechanisms.",
                    "why_it_matters": "The synthesis may overgeneralize from broader closed-loop stimulation studies.",
                }
            )

        domain_terms = (
            "closed-loop",
            "stimulation",
            "neural",
            "brain",
            "cortex",
            "bci",
            "prosthetic",
            "electrode",
            "decoding",
            "encoding",
        )
        off_domain_ratio = 0.0
        if papers:
            off_domain = 0
            for p in papers:
                text = f"{p.title} {p.abstract}".lower()
                if not any(term in text for term in domain_terms):
                    off_domain += 1
            off_domain_ratio = off_domain / len(papers)
            if off_domain_ratio > 0.2:
                weaknesses.append("off-domain retrieval contamination")
                issues.append(
                    {
                        "severity": "high",
                        "issue": "A sizable fraction of retrieved papers are weakly related to neural stimulation/BCI.",
                        "why_it_matters": "Topic drift can distort synthesis and reduce actionable insight quality.",
                    }
                )

        severity_map = {"low": 1, "medium": 2, "high": 3}
        criticality = sum(severity_map.get(i["severity"], 1) for i in issues) / max(1, len(issues))
        needs_more_search = criticality >= 2.0 or len(weaknesses) >= 2

        return {
            "issues": issues,
            "missing_perspectives": missing_perspectives,
            "weaknesses": weaknesses,
            "causal_evidence_ratio": round(causal_ratio, 3),
            "off_domain_ratio": round(off_domain_ratio, 3),
            "representation_specific_ratio": round(topic_specific_ratio, 3),
            "needs_more_search": needs_more_search,
            "criticality_score": round(criticality, 3),
        }


class GapDetector:
    def detect_gaps(self, papers: List[Paper], synthesis: Dict[str, object], critique: Dict[str, object]) -> List[Dict[str, object]]:
        gaps: List[Dict[str, object]] = []

        text_blob = " ".join((p.title + " " + p.abstract).lower() for p in papers)

        if "sham" not in text_blob and "randomized" not in text_blob:
            gaps.append(
                {
                    "gap_id": "G1",
                    "gap": "Underrepresentation of randomized or sham-controlled causal studies.",
                    "implication": "Causal claims about representation writing may be overstated.",
                }
            )
        if "human" not in text_blob and "patient" not in text_blob:
            gaps.append(
                {
                    "gap_id": "G2",
                    "gap": "Sparse human translational evidence for representation-targeted stimulation.",
                    "implication": "Unknown generalization from animal/canonical task settings.",
                }
            )
        if "manifold" not in text_blob and "latent" not in text_blob:
            gaps.append(
                {
                    "gap_id": "G3",
                    "gap": "Few studies explicitly optimize neural manifold geometry under stimulation.",
                    "implication": "Mechanistic link to representation writing remains underspecified.",
                }
            )
        if "longitudinal" not in text_blob and "chronic" not in text_blob:
            gaps.append(
                {
                    "gap_id": "G4",
                    "gap": "Limited longitudinal studies of stability and drift in closed-loop writing paradigms.",
                    "implication": "Durability of induced representations is unclear.",
                }
            )
        if "manifold" not in text_blob and "representation" not in text_blob and "encoding" not in text_blob:
            gaps.append(
                {
                    "gap_id": "G6",
                    "gap": "Insufficient direct measurement of representation geometry changes under stimulation.",
                    "implication": "Mechanistic claims about writing neural codes remain weakly grounded.",
                }
            )

        method_counts = Counter((p.source for p in papers))
        if method_counts.get("arxiv", 0) > method_counts.get("semantic_scholar", 0):
            gaps.append(
                {
                    "gap_id": "G5",
                    "gap": "Evidence may be skewed toward preprints with lower citation maturity.",
                    "implication": "Conclusions require stronger peer-reviewed support.",
                }
            )

        # Integrate explicit critique guidance as synthetic gaps.
        for idx, missing in enumerate(critique.get("missing_perspectives", []), start=10):
            gaps.append(
                {
                    "gap_id": f"G{idx}",
                    "gap": f"Missing perspective: {missing}.",
                    "implication": "Current synthesis may be method-biased.",
                }
            )

        return gaps[:8]


class ExperimentGenerator:
    def generate(self, topic: str, gaps: List[Dict[str, object]], k: int = 5) -> List[Dict[str, object]]:
        templates = [
            {
                "name": "Sham-controlled manifold writing trial",
                "hypothesis": "Closed-loop stimulation targeting latent manifold coordinates causally improves write-in of task-specific neural representations compared with sham stimulation.",
                "method": "In non-human primate motor cortex, fit online latent-space decoder from intracortical recordings; deliver phase-locked microstimulation toward target manifold states; include randomized sham blocks and blinded decoding metrics.",
                "expected_outcome": "Targeted blocks show stronger alignment to desired representation axes and improved behavioral readout versus sham.",
            },
            {
                "name": "Cross-modality feedback robustness test",
                "hypothesis": "Representation writing efficacy depends on recording modality and temporal fidelity.",
                "method": "Compare intracortical, ECoG, and EEG-driven closed-loop controllers in matched tasks; keep stimulation policy class fixed and evaluate transfer/generalization.",
                "expected_outcome": "Higher-fidelity recordings yield tighter control, but robust low-dimensional targets may transfer to less invasive modalities.",
            },
            {
                "name": "Causal circuit specificity perturbation",
                "hypothesis": "Closed-loop effects on neural representations are circuit-specific rather than global arousal effects.",
                "method": "Combine optogenetic perturbation of candidate pathways with adaptive electrical stimulation in rodents performing cognitive tasks; include counterbalanced pathway targeting and causal mediation analysis.",
                "expected_outcome": "Representation changes localize to targeted pathways with predictable downstream behavioral shifts.",
            },
            {
                "name": "Longitudinal drift compensation study",
                "hypothesis": "Adaptive controller updates can preserve written representations over chronic implantation periods.",
                "method": "Chronic bidirectional BCI over months; compare static versus adaptive controllers for maintaining target representational geometry and task performance.",
                "expected_outcome": "Adaptive controller reduces representational drift and preserves behavioral benefit.",
            },
            {
                "name": "Human translational pilot",
                "hypothesis": "Closed-loop representation-focused stimulation can enhance cognitive prosthetic function in human participants with implanted devices.",
                "method": "Small intracranial clinical pilot with within-subject crossover between standard control and representation-writing policy; include safety, decoding stability, and causal task metrics.",
                "expected_outcome": "Feasible safety profile and measurable gains in target cognitive/motor representations.",
            },
        ]

        experiments: List[Dict[str, object]] = []
        gap_tags = [g["gap_id"] for g in gaps]
        for i, t in enumerate(templates[:k]):
            experiments.append(
                {
                    "experiment_id": f"E{i+1}",
                    "topic": topic,
                    "hypothesis": t["hypothesis"],
                    "method": t["method"],
                    "gap_alignment": gap_tags[i % len(gap_tags)] if gap_tags else "general",
                    "why_it_fills_gap": (
                        "Directly targets a missing causal/translation/robustness dimension identified by the critic."
                    ),
                    "expected_outcome": t["expected_outcome"],
                }
            )
        return experiments
