from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

from critic import Critic, ExperimentGenerator, GapDetector
from models import IterationRecord, Paper
from planner import Planner
from rank import Ranker
from search import SearchEngine
from synthesize import Synthesizer


class AutonomousLiteratureAgent:
    def __init__(
        self,
        output_dir: str = "outputs",
        cache_dir: str = ".cache",
        iterations: int = 3,
        min_papers_per_iteration: int = 25,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.cache_dir = Path(cache_dir)
        self.iterations = iterations
        self.min_papers_per_iteration = min_papers_per_iteration

        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "intermediate").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "logs").mkdir(parents=True, exist_ok=True)

        self.logger = self._setup_logger(self.output_dir / "logs" / "agent.log")
        self.planner = Planner()
        self.search = SearchEngine(cache_dir=str(self.cache_dir), citation_chaining=True)
        self.ranker = Ranker()
        self.synthesizer = Synthesizer(prefer_llm=True)
        self.critic = Critic()
        self.gap_detector = GapDetector()
        self.experiment_generator = ExperimentGenerator()

    def run(self, topic: str) -> Dict[str, object]:
        self.logger.info("Starting autonomous literature workflow")
        self.logger.info("Topic: %s", topic)
        self.logger.info("Configured iterations: %d", self.iterations)

        plan = self.planner.create_plan(topic)
        self.logger.info("Initial plan created with %d refined queries", len(plan.refined_queries))
        self.logger.info("Refined question: %s", plan.refined_question)

        all_papers: Dict[str, Paper] = {}
        iteration_records: List[IterationRecord] = []
        current_queries = plan.refined_queries
        previous_confidence = 0.0
        previous_criticality = 3.0
        forced_min_iters = min(3, self.iterations)

        for iteration in range(1, self.iterations + 1):
            self.logger.info("=== Iteration %d ===", iteration)
            self.logger.info("Queries: %s", current_queries)

            papers = self.search.search_queries(current_queries)
            papers = self._filter_domain_papers(papers)
            self.logger.info("Retrieved %d papers before weak-result checks", len(papers))

            if len(papers) < self.min_papers_per_iteration:
                self.logger.warning(
                    "Weak retrieval (%d papers). Triggering immediate query expansion.",
                    len(papers),
                )
                expansion_feedback = {
                    "missing_perspectives": [
                        "clinical translation",
                        "causal sham-controlled validation",
                        "multimodal recording",
                    ],
                    "weaknesses": ["small evidence base"],
                }
                expanded_queries = self.planner.refine_queries(topic, expansion_feedback, current_queries, target_count=8)
                self.logger.info("Expanded queries: %s", expanded_queries)
                papers = self.search.search_queries(expanded_queries)
                papers = self._filter_domain_papers(papers)
                current_queries = expanded_queries
                self.logger.info("Retrieved %d papers after expansion", len(papers))

            ranked = self.ranker.rank(papers, topic=topic, queries=current_queries)
            top = ranked[:30]
            synthesis = self.synthesizer.synthesize(top, topic=topic, top_n=25)
            critique = self.critic.critique(top, synthesis)
            gaps = self.gap_detector.detect_gaps(top, synthesis, critique)
            experiments = self.experiment_generator.generate(topic=topic, gaps=gaps, k=5)

            for paper in ranked:
                all_papers[paper.paper_id] = paper

            confidence = self._confidence(synthesis, critique)
            top_ids = [p.paper_id for p in ranked[:10]]
            record = IterationRecord(
                iteration=iteration,
                queries=list(current_queries),
                paper_count=len(ranked),
                top_paper_ids=top_ids,
                synthesis=synthesis,
                critique=critique,
                gaps=gaps,
                experiments=experiments,
                confidence=confidence,
            )
            iteration_records.append(record)
            self._save_intermediate(record)

            self.logger.info(
                "Iteration %d summary: papers=%d, confidence=%.3f, criticality=%.3f",
                iteration,
                len(ranked),
                confidence,
                critique.get("criticality_score", 0.0),
            )

            plateau = self._plateau_detected(
                confidence,
                previous_confidence,
                critique.get("criticality_score", 0.0),
                previous_criticality,
            )
            need_more = bool(critique.get("needs_more_search", False))
            self.logger.info("Need more search: %s | Plateau detected: %s", need_more, plateau)

            previous_confidence = confidence
            previous_criticality = float(critique.get("criticality_score", 0.0))

            if iteration >= forced_min_iters and plateau and not need_more:
                self.logger.info("Stopping early due to plateau with adequate criticality reduction.")
                break
            if iteration == self.iterations:
                break

            current_queries = self.planner.refine_queries(topic, critique, current_queries, target_count=6)
            self.logger.info("Refined next-iteration queries: %s", current_queries)

        final_ranked = sorted(all_papers.values(), key=lambda p: p.score, reverse=True)
        final_synthesis = iteration_records[-1].synthesis if iteration_records else {}
        final_critique = iteration_records[-1].critique if iteration_records else {}
        final_gaps = iteration_records[-1].gaps if iteration_records else []
        final_experiments = iteration_records[-1].experiments if iteration_records else []

        report = self._build_markdown_report(
            topic=topic,
            plan=plan.to_dict(),
            papers=final_ranked[:20],
            synthesis=final_synthesis,
            critique=final_critique,
            gaps=final_gaps,
            experiments=final_experiments,
            iterations=iteration_records,
        )
        report_path = self.output_dir / "report.md"
        report_path.write_text(report, encoding="utf-8")
        self.logger.info("Wrote report to %s", report_path)

        papers_payload = {
            "topic": topic,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "plan": plan.to_dict(),
            "papers": [p.to_dict() for p in final_ranked],
            "iterations": [it.to_dict() for it in iteration_records],
        }
        papers_path = self.output_dir / "papers.json"
        papers_path.write_text(json.dumps(papers_payload, indent=2), encoding="utf-8")
        self.logger.info("Wrote machine-readable paper corpus to %s", papers_path)

        return {
            "report_path": str(report_path),
            "papers_json_path": str(papers_path),
            "paper_count": len(final_ranked),
            "iterations": len(iteration_records),
        }

    @staticmethod
    def _filter_domain_papers(papers: List[Paper]) -> List[Paper]:
        # Keep papers with at least minimal neuroscience/BCI/stimulation lexical support.
        must_have = (
            "neural",
            "brain",
            "cortex",
            "stimulation",
            "electrode",
            "eeg",
            "ecog",
            "dbs",
            "bci",
            "prosthetic",
            "encoding",
            "decoding",
        )
        filtered: List[Paper] = []
        for p in papers:
            text = f"{p.title} {p.abstract}".lower()
            if any(token in text for token in must_have):
                filtered.append(p)
        return filtered

    def _save_intermediate(self, record: IterationRecord) -> None:
        path = self.output_dir / "intermediate" / f"iteration_{record.iteration}.json"
        path.write_text(json.dumps(record.to_dict(), indent=2), encoding="utf-8")
        self.logger.info("Saved intermediate record to %s", path)

    def _confidence(self, synthesis: Dict[str, object], critique: Dict[str, object]) -> float:
        synth_conf = float(synthesis.get("confidence", 0.0) or 0.0)
        criticality = float(critique.get("criticality_score", 3.0) or 3.0)
        critic_component = max(0.0, 1.0 - min(1.0, criticality / 3.0))
        return round(0.65 * synth_conf + 0.35 * critic_component, 3)

    @staticmethod
    def _plateau_detected(
        confidence: float,
        prev_confidence: float,
        criticality: float,
        prev_criticality: float,
    ) -> bool:
        delta_conf = abs(confidence - prev_confidence)
        delta_crit = abs(criticality - prev_criticality)
        return delta_conf < 0.04 and delta_crit < 0.15

    def _build_markdown_report(
        self,
        topic: str,
        plan: Dict[str, object],
        papers: List[Paper],
        synthesis: Dict[str, object],
        critique: Dict[str, object],
        gaps: List[Dict[str, object]],
        experiments: List[Dict[str, object]],
        iterations: List[IterationRecord],
    ) -> str:
        lines: List[str] = []
        lines.append(f"# Autonomous Literature Review Report\n")
        lines.append(f"Generated: {datetime.now(timezone.utc).isoformat()}\n")
        lines.append("## Refined research question")
        lines.append(plan.get("refined_question", topic))
        lines.append("")
        lines.append("### Decomposed subtopics")
        for s in plan.get("subtopics", []):
            lines.append(f"- {s}")
        lines.append("")
        lines.append("### Search queries used")
        for q in iterations[-1].queries if iterations else plan.get("refined_queries", []):
            lines.append(f"- `{q}`")
        lines.append("")

        lines.append("## Key papers (ranked, with links)")
        for idx, p in enumerate(papers, start=1):
            url = p.url or "N/A"
            year = p.year if p.year else "n/a"
            lines.append(
                f"{idx}. **{p.title}** ({year}) | score={p.score:.3f} | citations={p.citation_count} | source={p.source} | [link]({url})"
            )
        lines.append("")

        lines.append("## Thematic synthesis")
        for theme in synthesis.get("core_themes", []):
            lines.append(
                f"- **{theme.get('theme')}** (support={theme.get('support_count')}): "
                f"{len(theme.get('evidence', []))} cited evidence items."
            )
        lines.append("")
        methods = synthesis.get("methods", {})
        lines.append("### Methods observed")
        lines.append(f"- Stimulation types: {json.dumps(methods.get('stimulation_types', {}))}")
        lines.append(f"- Recording modalities: {json.dumps(methods.get('recording_modalities', {}))}")
        lines.append("")
        lines.append("### Converging findings")
        for c in synthesis.get("converging_findings", []):
            lines.append(f"- {c.get('claim')}")
        lines.append("")
        lines.append("### Conflicting findings")
        if synthesis.get("conflicting_findings"):
            for c in synthesis.get("conflicting_findings", []):
                lines.append(f"- {c.get('claim')}")
        else:
            lines.append("- No strong conflict signal detected in retrieved abstracts.")
        lines.append("")

        lines.append("## Critical analysis")
        for issue in critique.get("issues", []):
            lines.append(
                f"- **[{issue.get('severity', 'medium').upper()}]** {issue.get('issue')} "
                f"Why it matters: {issue.get('why_it_matters')}"
            )
        lines.append(f"- Causal evidence ratio: {critique.get('causal_evidence_ratio')}")
        lines.append(f"- Off-domain retrieval ratio: {critique.get('off_domain_ratio', 0.0)}")
        lines.append(f"- Criticality score: {critique.get('criticality_score')}")
        lines.append("")

        lines.append("## Gaps in literature")
        for g in gaps:
            lines.append(f"- **{g.get('gap_id')}**: {g.get('gap')} _Implication:_ {g.get('implication')}")
        lines.append("")

        lines.append("## Proposed experiments")
        for e in experiments:
            lines.append(f"### {e.get('experiment_id')}: {e.get('hypothesis')}")
            lines.append(f"- Method: {e.get('method')}")
            lines.append(f"- Gap alignment: {e.get('gap_alignment')}")
            lines.append(f"- Why this fills a gap: {e.get('why_it_fills_gap')}")
            lines.append(f"- Expected outcome: {e.get('expected_outcome')}")
            lines.append("")

        lines.append("## Iterative improvement trace")
        for it in iterations:
            lines.append(
                f"- Iteration {it.iteration}: papers={it.paper_count}, confidence={it.confidence}, "
                f"criticality={it.critique.get('criticality_score')}, queries={len(it.queries)}"
            )
        lines.append("")

        lines.append(
            "_Constraint note: synthesis and critique claims are generated strictly from retrieved metadata/abstract content._"
        )
        return "\n".join(lines).strip() + "\n"

    @staticmethod
    def _setup_logger(path: Path) -> logging.Logger:
        logger = logging.getLogger("autonomous_lit_agent")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()

        fh = logging.FileHandler(path, encoding="utf-8")
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(sh)
        return logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Autonomous neuroscience literature agent")
    parser.add_argument(
        "--topic",
        type=str,
        default="closed-loop stimulation for writing neural representations",
        help="High-level research topic",
    )
    parser.add_argument("--iterations", type=int, default=3, help="Maximum iterations")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Output directory")
    parser.add_argument("--cache-dir", type=str, default=".cache", help="Cache directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    agent = AutonomousLiteratureAgent(
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        iterations=max(2, args.iterations),
    )
    result = agent.run(args.topic)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
