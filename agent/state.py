"""
agent/state.py — GEPA-inspired Pareto state for structllm_v2 optimization.

Tracks all evaluated ForceParams candidates across rounds, maintains a
5-objective Pareto frontier, and supports JSON checkpointing.

Five optimization objectives (all higher = better):
  - rank_best:            best 0.5*iptm + 0.5*pae_score among valid structures
  - n_valid:              number of structures passing all hard filters (0–100)
  - crit_score_best:      best SAR critical-residue coverage score (0–1)
  - pocket_coverage_best: best fraction of predicted interface in input pocket (0–1)
  - clash_low_best:       1 - clash_atom_frac_best  (lower atom clash fraction = better)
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
    pocket_coverage: float
    clash_low: float       # 1 - clash_atom_frac

    def dominates(self, other: "StructureRecord") -> bool:
        s = (self.rank_score, self.crit_score, self.pocket_coverage, self.clash_low)
        o = (other.rank_score, other.crit_score, other.pocket_coverage, other.clash_low)
        return all(a >= b for a, b in zip(s, o)) and any(a > b for a, b in zip(s, o))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "StructureRecord":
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
    def rank_best(self) -> float:
        return float(self.summary.get("rank_best") or 0.0)

    @property
    def n_valid(self) -> int:
        return int(self.summary.get("n_valid") or 0)

    @property
    def crit_score_best(self) -> float:
        return float(self.summary.get("crit_score_best") or 0.0)

    @property
    def n_total(self) -> int:
        return int(self.summary.get("n_total") or 100)

    @property
    def pocket_coverage_best(self) -> float:
        return float(self.summary.get("pocket_coverage_best") or 0.0)

    @property
    def clash_low_best(self) -> float:
        """1 - clash_atom_frac_best: higher = less atomic clash (better)."""
        v = self.summary.get("clash_atom_frac_best")
        if v is None:
            return 1.0
        return 1.0 - float(v)

    def dominates(self, other: "CandidateRecord") -> bool:
        """True if self Pareto-dominates other on 4 objectives (n_valid excluded — it's a hard-filter
        count, not a trade-off objective; kept in context for LLM but not in the Pareto comparison)."""
        s = (self.rank_best,  self.crit_score_best,  self.pocket_coverage_best,  self.clash_low_best)
        o = (other.rank_best, other.crit_score_best, other.pocket_coverage_best, other.clash_low_best)
        return all(a >= b for a, b in zip(s, o)) and any(a > b for a, b in zip(s, o))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "CandidateRecord":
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

    Pareto frontier is maintained over 4 metrics:
      rank_best, n_valid, crit_score_best, pocket_coverage_best  (all higher = better)
    """

    def __init__(self, case_id: str):
        self.case_id = case_id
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
                if self.candidates[j].dominates(self.candidates[i]):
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

    def structure_pareto_front(self) -> list[StructureRecord]:
        structs = self.structures
        if not structs:
            return []
        front = []
        for i, si in enumerate(structs):
            if not any(structs[j].dominates(si) for j in range(len(structs)) if j != i):
                front.append(si)
        front.sort(key=lambda s: s.rank_score, reverse=True)
        return front

    def structure_hypervolume(self, ref: tuple = (0.0, 0.0, 0.0, 0.0)) -> float:
        assert ref == (0.0, 0.0, 0.0, 0.0), "ref must be the default (0,0,0,0) — cache assumes fixed ref"
        if self._structure_hv_cache is not None:
            return self._structure_hv_cache
        front = self.structure_pareto_front()
        if not front:
            self._structure_hv_cache = 0.0
            return 0.0
        import numpy as np
        pts = np.array([(s.rank_score-ref[0], s.crit_score-ref[1],
                         s.pocket_coverage-ref[2], s.clash_low-ref[3]) for s in front])
        pts = pts[np.all(pts > 0, axis=1)]
        if len(pts) == 0:
            self._structure_hv_cache = 0.0
            return 0.0
        # Bounding box is the front's own max — HV is relative to the front shape,
        # not a fixed unit hypercube. This makes it a diversity/spread metric rather
        # than an absolute volume. Consistent across calls as long as ref is fixed.
        hi = pts.max(axis=0)
        rng = np.random.default_rng(42)
        samples = rng.uniform(np.zeros(4), hi, size=(40_000, 4))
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
        return (
            0.3 * record.rank_best
            + 0.3 * record.pocket_coverage_best
            + 0.3 * record.crit_score_best
            + 0.1 * record.clash_low_best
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
        state = cls(case_id=data["case_id"])
        state.candidates = [CandidateRecord.from_dict(d) for d in data["candidates"]]
        state.pareto_front = set(data["pareto_front"])
        state.experience = data.get("experience", "")
        state.best_idx = data.get("best_idx", -1)
        state.structures = [StructureRecord.from_dict(d) for d in data.get("structures", [])]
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
            f"rank_best={best.rank_best:.4f}  "
            f"n_valid={best.n_valid}  "
            f"crit={best.crit_score_best:.3f}  "
            f"pocket_cov={best.pocket_coverage_best:.3f}  "
            f"clash_low={best.clash_low_best:.3f}"
        )

    def round_table(self) -> str:
        """Markdown table of all candidates sorted by round then composite_score."""
        if not self.candidates:
            return "No candidates yet."
        lines = [
            "| round | tag | rank_best | n_valid | crit_best | pocket_cov | clash_low | composite | pareto |",
            "|-------|-----|-----------|---------|-----------|------------|-----------|-----------|--------|",
        ]
        for i, c in enumerate(self.candidates):
            on_front = "✓" if i in self.pareto_front else ""
            lines.append(
                f"| {c.round_num} | {c.tag} "
                f"| {c.rank_best:.4f} | {c.n_valid} "
                f"| {c.crit_score_best:.3f} "
                f"| {c.pocket_coverage_best:.3f} "
                f"| {c.clash_low_best:.3f} "
                f"| {self.composite_score(c):.4f} | {on_front} |"
            )
        return "\n".join(lines)
