"""
agent/state.py — GEPA-inspired Pareto state for structllm_v2 optimization.

Tracks all evaluated ForceParams candidates across rounds, maintains a
case-aware Pareto frontier, and supports JSON checkpointing.

Each candidate is represented by one real structure selected with the active
case objective profile. Pareto coordinates always come from that same row.

n_valid is a participation gate, not a Pareto objective.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


@dataclass
class StructureRecord:
    """One AF3 structure (one eval.csv row) with its 4 Pareto objectives."""
    sample: str            # e.g. "seed-1_sample-0"
    tag: str               # candidate tag that produced this
    round_num: int
    params: dict[str, float]
    rank_score: float
    crit_score: float
    epitope_recall: float
    clash_low: float       # 1 - clash_atom_frac

    def dominates(self, other: "StructureRecord", use_crit_score: bool = True) -> bool:
        s = (self.rank_score, self.epitope_recall, self.clash_low)
        o = (other.rank_score, other.epitope_recall, other.clash_low)
        if use_crit_score:
            s = (self.rank_score, self.crit_score, self.epitope_recall, self.clash_low)
            o = (other.rank_score, other.crit_score, other.epitope_recall, other.clash_low)
        return all(a >= b for a, b in zip(s, o)) and any(a > b for a, b in zip(s, o))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "StructureRecord":
        d = dict(d)
        if "epitope_recall" not in d and "pocket_coverage" in d:
            d["epitope_recall"] = d.pop("pocket_coverage")
        return cls(**d)


@dataclass
class CandidateRecord:
    """One evaluated set of ForceParams and its results."""
    tag: str                        # short human-readable label, e.g. "eta25_d12"
    params: dict[str, float]        # ForceParams fields as plain dict
    summary: dict[str, Any]         # output of scoring.eval.summarize()
    round_num: int                  # optimization round that generated this
    output_dir: str                 # path to AF3 output + eval.csv

    # Convenience accessors into summary
    @property
    def representative_sample(self) -> str:
        return str(self.summary.get("representative_sample") or "")

    @property
    def representative_selection_score(self) -> float:
        return float(self.summary.get("representative_selection_score") or 0.0)

    @property
    def representative_rank_score(self) -> float:
        return float(self.summary.get("representative_rank_score") or 0.0)

    @property
    def n_valid(self) -> int:
        return int(self.summary.get("n_valid") or 0)

    @property
    def representative_crit_score(self) -> float:
        return float(self.summary.get("representative_crit_score") or 0.0)

    @property
    def n_total(self) -> int:
        return int(self.summary.get("n_total") or 100)

    @property
    def representative_epitope_recall(self) -> float:
        return float(self.summary.get("representative_epitope_recall") or 0.0)

    @property
    def representative_clash_low(self) -> float:
        return float(self.summary.get("representative_clash_low") or 0.0)

    def dominates(self, other: "CandidateRecord", use_crit_score: bool = True) -> bool:
        """Compare case-aware objectives; n_valid remains a participation gate."""
        s = (self.representative_rank_score, self.representative_epitope_recall,
             self.representative_clash_low)
        o = (other.representative_rank_score, other.representative_epitope_recall,
             other.representative_clash_low)
        if use_crit_score:
            s = (self.representative_rank_score, self.representative_crit_score,
                 self.representative_epitope_recall, self.representative_clash_low)
            o = (other.representative_rank_score, other.representative_crit_score,
                 other.representative_epitope_recall, other.representative_clash_low)
        return all(a >= b for a, b in zip(s, o)) and any(a > b for a, b in zip(s, o))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "CandidateRecord":
        d = dict(d)
        summary = dict(d.get("summary", {}))
        for suffix in ("mean", "best"):
            old = f"pocket_coverage_{suffix}"
            new = f"epitope_recall_{suffix}"
            if new not in summary and old in summary:
                summary[new] = summary.pop(old)
        if "best_epitope_recall" not in summary and "best_pocket_coverage" in summary:
            summary["best_epitope_recall"] = summary.pop("best_pocket_coverage")
        top5 = summary.get("top5", [])
        for row in top5:
            if "epitope_recall" not in row and "pocket_coverage" in row:
                row["epitope_recall"] = row.pop("pocket_coverage")
        d["summary"] = summary
        return cls(**d)

    @classmethod
    def from_result(cls, result: dict, round_num: int) -> "CandidateRecord":
        """Build from the dict returned by sub_agent.run_task()."""
        return cls(
            tag=result["tag"],
            params=result["params"],
            summary=result["summary"],
            round_num=round_num,
            output_dir=result["output_dir"],
        )


class OptState:
    """
    Full optimization state: all candidates, Pareto frontier, accumulated experience.

    Pareto frontier uses four metrics for SAR cases and automatically drops
    crit_score for cases without SAR weights.
    """

    def __init__(self, case_id: str, use_crit_score: bool = True):
        self.case_id = case_id
        self.run_input: dict | None = None
        self.use_crit_score = use_crit_score
        self.candidates: list[CandidateRecord] = []
        self.pareto_front: set[int] = set()   # indices into self.candidates
        self.experience: str = ""             # cumulative LLM findings (markdown)
        self.best_idx: int = -1              # index of best by composite_score
        self.structures: list[StructureRecord] = []     # cumulative structure pool
        self._structure_hv_cache: float | None = None

    # ------------------------------------------------------------------
    # Core update
    # ------------------------------------------------------------------

    def update(self, record: CandidateRecord) -> int:
        """Add a new candidate, recompute Pareto front, return its index."""
        idx = len(self.candidates)
        self.candidates.append(record)
        self._recompute_pareto()
        self._recompute_best()
        return idx

    def _recompute_pareto(self) -> None:
        # Only agent candidates (round_num > 0) with at least 1 valid structure participate.
        # n_valid=0 means no structures passed hard filters — nothing meaningful to compare.
        # Baseline (round_num == 0) is stored for reference only.
        indices = [i for i, c in enumerate(self.candidates)
                   if c.round_num > 0 and c.n_valid >= 1]
        front: set[int] = set()
        for i in indices:
            dominated = False
            for j in indices:
                if i == j:
                    continue
                if self.candidates[j].dominates(
                    self.candidates[i], use_crit_score=self.use_crit_score
                ):
                    dominated = True
                    break
            if not dominated:
                front.add(i)
        self.pareto_front = front

    def _recompute_best(self) -> None:
        if not self.candidates:
            self.best_idx = -1
            return
        self.best_idx = max(range(len(self.candidates)),
                            key=lambda i: self.composite_score(self.candidates[i]))

    # ------------------------------------------------------------------
    # Structure pool (cumulative AF3 structure-level Pareto tracking)
    # ------------------------------------------------------------------

    def add_structures(self, records: list[StructureRecord]) -> None:
        # Always use this method — direct .append() on self.structures bypasses cache invalidation.
        self.structures.extend(records)
        self._structure_hv_cache = None

    def refresh_candidate_representatives(self) -> None:
        """Rebuild coherent candidate vectors from the persisted structure pool."""
        from scoring.score_fn import structure_selection_score

        by_candidate: dict[tuple[int, str], list[StructureRecord]] = {}
        for structure in self.structures:
            by_candidate.setdefault((structure.round_num, structure.tag), []).append(structure)

        for candidate in self.candidates:
            structures = by_candidate.get((candidate.round_num, candidate.tag), [])
            if not structures:
                continue

            def selection_key(structure: StructureRecord) -> tuple:
                score = structure_selection_score(
                    rank=structure.rank_score,
                    epitope_recall=structure.epitope_recall,
                    clash_low=structure.clash_low,
                    crit_score=structure.crit_score,
                    use_crit_score=self.use_crit_score,
                )
                return (
                    score,
                    structure.rank_score,
                    structure.epitope_recall,
                    structure.clash_low,
                    structure.sample,
                )

            representative = max(structures, key=selection_key)
            score = structure_selection_score(
                rank=representative.rank_score,
                epitope_recall=representative.epitope_recall,
                clash_low=representative.clash_low,
                crit_score=representative.crit_score,
                use_crit_score=self.use_crit_score,
            )
            candidate.summary.update({
                "representative_sample": representative.sample,
                "representative_selection_score": score,
                "representative_rank_score": representative.rank_score,
                "representative_crit_score": representative.crit_score,
                "representative_epitope_recall": representative.epitope_recall,
                "representative_clash_low": representative.clash_low,
            })

    def structure_pareto_front(self) -> list[StructureRecord]:
        structs = self.structures
        if not structs:
            return []
        front = []
        for i, si in enumerate(structs):
            if not any(
                structs[j].dominates(si, use_crit_score=self.use_crit_score)
                for j in range(len(structs)) if j != i
            ):
                front.append(si)
        front.sort(key=lambda s: s.rank_score, reverse=True)
        return front

    def structure_hypervolume(self, ref: tuple | None = None) -> float:
        dimensions = 4 if self.use_crit_score else 3
        ref = ref or (0.0,) * dimensions
        assert ref == (0.0,) * dimensions, "ref must be the all-zero default"
        if self._structure_hv_cache is not None:
            return self._structure_hv_cache
        front = self.structure_pareto_front()
        if not front:
            self._structure_hv_cache = 0.0
            return 0.0
        import numpy as np
        if self.use_crit_score:
            pts = np.array([(s.rank_score-ref[0], s.crit_score-ref[1],
                             s.epitope_recall-ref[2], s.clash_low-ref[3]) for s in front])
        else:
            pts = np.array([(s.rank_score-ref[0], s.epitope_recall-ref[1],
                             s.clash_low-ref[2]) for s in front])
        pts = pts[np.all(pts > 0, axis=1)]
        if len(pts) == 0:
            self._structure_hv_cache = 0.0
            return 0.0
        # Bounding box is the front's own max — HV is relative to the front shape,
        # not a fixed unit hypercube. This makes it a diversity/spread metric rather
        # than an absolute volume. Consistent across calls as long as ref is fixed.
        hi = pts.max(axis=0)
        rng = np.random.default_rng(42)
        samples = rng.uniform(np.zeros(dimensions), hi, size=(40_000, dimensions))
        covered = np.zeros(40_000, dtype=bool)
        for p in pts:
            covered |= np.all(samples <= p, axis=1)
        hv = float(np.prod(hi) * covered.mean())
        self._structure_hv_cache = hv
        return hv

    def tag_front_contributions(self) -> dict[str, int]:
        from collections import Counter
        return dict(Counter(s.tag for s in self.structure_pareto_front()))

    # ------------------------------------------------------------------
    # Scoring & selection
    # ------------------------------------------------------------------

    def composite_score(self, record: CandidateRecord) -> float:
        """Scalar tiebreaker for Pareto front ordering (used only for display / parent selection).
        n_valid is intentionally excluded — it's a hard-filter gate, not a trade-off objective.
        """
        if not self.use_crit_score:
            return (
                0.35 * record.representative_rank_score
                + 0.50 * record.representative_epitope_recall
                + 0.15 * record.representative_clash_low
            )
        return (
            0.3 * record.representative_rank_score
            + 0.3 * record.representative_epitope_recall
            + 0.3 * record.representative_crit_score
            + 0.1 * record.representative_clash_low
        )

    def pareto_candidates(self) -> list[CandidateRecord]:
        """Return candidates on the current Pareto front, sorted by composite_score desc."""
        front = [self.candidates[i] for i in self.pareto_front]
        front.sort(key=self.composite_score, reverse=True)
        return front

    def best_candidate(self) -> CandidateRecord | None:
        if self.best_idx < 0:
            return None
        return self.candidates[self.best_idx]

    def select_parent(self, rng: random.Random | None = None) -> CandidateRecord | None:
        """
        Select a parent candidate from the Pareto front for mutation.
        Weighted by composite_score so better candidates are selected more often,
        but all front members get a chance (GEPA ParetoCandidateSelector pattern).
        """
        front = self.pareto_candidates()
        if not front:
            return None
        if rng is None:
            rng = random.Random()
        scores = [max(self.composite_score(c), 1e-9) for c in front]
        total = sum(scores)
        weights = [s / total for s in scores]
        return rng.choices(front, weights=weights, k=1)[0]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "case_id": self.case_id,
            "run_input": self.run_input,
            "use_crit_score": self.use_crit_score,
            "candidates": [c.to_dict() for c in self.candidates],
            "pareto_front": sorted(self.pareto_front),
            "experience": self.experience,
            "best_idx": self.best_idx,
            "structures": [s.to_dict() for s in self.structures],
        }
        path.write_text(json.dumps(data, indent=2, default=str))

    @classmethod
    def load(cls, path: str | Path) -> "OptState":
        data = json.loads(Path(path).read_text())
        state = cls(
            case_id=data["case_id"],
            use_crit_score=data.get("use_crit_score", True),
        )
        state.run_input = data.get("run_input")
        state.candidates = [CandidateRecord.from_dict(d) for d in data["candidates"]]
        state.pareto_front = set(data["pareto_front"])
        state.experience = data.get("experience", "")
        state.best_idx = data.get("best_idx", -1)
        state.structures = [StructureRecord.from_dict(d) for d in data.get("structures", [])]
        state.refresh_candidate_representatives()
        state._recompute_pareto()
        state._recompute_best()
        state._structure_hv_cache = None
        return state

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def summary_str(self) -> str:
        """One-line summary of current state."""
        best = self.best_candidate()
        if best is None:
            return f"[OptState] case={self.case_id} candidates=0"
        return (
            f"[OptState] case={self.case_id}  "
            f"candidates={len(self.candidates)}  "
            f"pareto_size={len(self.pareto_front)}  "
            f"best={best.tag}  "
            f"representative={best.representative_sample}  "
            f"rank={best.representative_rank_score:.4f}  "
            f"n_valid={best.n_valid}  "
            f"crit={best.representative_crit_score:.3f}  "
            f"epitope_recall={best.representative_epitope_recall:.3f}  "
            f"clash_low={best.representative_clash_low:.3f}"
        )

    def round_table(self) -> str:
        """Markdown table of all candidates sorted by round then composite_score."""
        if not self.candidates:
            return "No candidates yet."
        lines = [
            "| round | tag | representative | n_valid | rank | crit | epitope_recall | clash_low | score | pareto |",
            "|-------|-----|----------------|---------|------|------|-----------------|-----------|-------|--------|",
        ]
        for i, c in enumerate(self.candidates):
            on_front = "✓" if i in self.pareto_front else ""
            lines.append(
                f"| {c.round_num} | {c.tag} "
                f"| {c.representative_sample} | {c.n_valid} "
                f"| {c.representative_rank_score:.4f} "
                f"| {c.representative_crit_score:.3f} "
                f"| {c.representative_epitope_recall:.3f} "
                f"| {c.representative_clash_low:.3f} "
                f"| {self.composite_score(c):.4f} | {on_front} |"
            )
        return "\n".join(lines)
