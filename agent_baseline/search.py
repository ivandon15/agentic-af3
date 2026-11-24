"""Decision-space sampling and numpy-only NSGA-III operators."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from agent.state import CandidateRecord
from cases.schema import CaseConfig, ParamBound


def stable_rng(
    case_id: str,
    round_num: int,
    search_seed: int,
    stream: str = "proposals",
) -> np.random.Generator:
    payload = f"{case_id}\0{round_num}\0{search_seed}\0{stream}".encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    return np.random.default_rng(seed)


@dataclass(frozen=True)
class Variable:
    name: str
    minimum: float
    maximum: float
    kind: str


class DecisionSpace:
    """Typed, bounded view of ``CaseConfig.param_space``."""

    def __init__(self, param_space: dict[str, ParamBound]):
        if not param_space:
            raise ValueError("case.param_space must not be empty")
        variables = []
        for name, bound in param_space.items():
            if bound.type not in {"float", "int"}:
                raise ValueError(f"unsupported type for {name}: {bound.type!r}")
            if not math.isfinite(bound.min) or not math.isfinite(bound.max):
                raise ValueError(f"non-finite bounds for {name}")
            if bound.min > bound.max:
                raise ValueError(f"invalid bounds for {name}: {bound.min} > {bound.max}")
            if bound.type == "int" and math.ceil(bound.min) > math.floor(bound.max):
                raise ValueError(f"no integer is feasible for {name}")
            variables.append(Variable(name, float(bound.min), float(bound.max), bound.type))
        self.variables = tuple(variables)
        self.names = tuple(variable.name for variable in self.variables)
        if "eta" in self.names and "wclash" in self.names:
            eta = self.variables[self.names.index("eta")]
            wclash = self.variables[self.names.index("wclash")]
            max_wclash = (
                math.floor(wclash.maximum)
                if wclash.kind == "int"
                else wclash.maximum
            )
            if eta.minimum > max_wclash:
                raise ValueError("param_space cannot satisfy wclash >= eta")

    def metadata(self) -> list[dict]:
        return [
            {
                "name": variable.name,
                "min": variable.minimum,
                "max": variable.maximum,
                "type": variable.kind,
            }
            for variable in self.variables
        ]

    def decode(self, vector: Sequence[float]) -> dict[str, float | int]:
        if len(vector) != len(self.variables):
            raise ValueError("decision vector has the wrong dimension")
        params: dict[str, float | int] = {}
        for value, variable in zip(vector, self.variables):
            value = float(np.clip(value, 0.0, 1.0))
            raw = variable.minimum + value * (variable.maximum - variable.minimum)
            if variable.kind == "int":
                raw = int(np.clip(round(raw), math.ceil(variable.minimum), math.floor(variable.maximum)))
            else:
                raw = float(raw)
            params[variable.name] = raw
        return self.repair(params)

    def encode(self, params: dict[str, float | int]) -> np.ndarray:
        repaired = self.repair(params)
        values = []
        for variable in self.variables:
            width = variable.maximum - variable.minimum
            if width == 0:
                values.append(0.0)
            else:
                values.append((float(repaired[variable.name]) - variable.minimum) / width)
        return np.asarray(values, dtype=float)

    def repair(self, params: dict[str, float | int]) -> dict[str, float | int]:
        missing = [name for name in self.names if name not in params]
        if missing:
            raise ValueError(f"decision vector is missing parameters: {missing}")
        out: dict[str, float | int] = {}
        for variable in self.variables:
            value = float(params[variable.name])
            if not math.isfinite(value):
                raise ValueError(f"{variable.name} must be finite")
            if variable.kind == "int":
                value = int(np.clip(round(value), math.ceil(variable.minimum), math.floor(variable.maximum)))
            else:
                value = float(np.clip(value, variable.minimum, variable.maximum))
            out[variable.name] = value

        if "eta" in out and "wclash" in out and float(out["wclash"]) < float(out["eta"]):
            wvar = self.variables[self.names.index("wclash")]
            evar = self.variables[self.names.index("eta")]
            needed = math.ceil(float(out["eta"])) if wvar.kind == "int" else float(out["eta"])
            if needed <= wvar.maximum:
                out["wclash"] = int(needed) if wvar.kind == "int" else float(needed)
            else:
                max_wclash = (
                    math.floor(wvar.maximum)
                    if wvar.kind == "int"
                    else wvar.maximum
                )
                eta_cap = (
                    math.floor(max_wclash)
                    if evar.kind == "int"
                    else max_wclash
                )
                out["eta"] = int(eta_cap) if evar.kind == "int" else float(eta_cap)
                out["wclash"] = (
                    int(max_wclash)
                    if wvar.kind == "int"
                    else float(max_wclash)
                )
        return out

    def uniform(self, population: int, rng: np.random.Generator) -> list[dict]:
        proposals = []
        for _ in range(population):
            while True:
                params = {}
                for variable in self.variables:
                    if variable.kind == "int":
                        params[variable.name] = int(
                            rng.integers(
                                math.ceil(variable.minimum),
                                math.floor(variable.maximum) + 1,
                            )
                        )
                    else:
                        params[variable.name] = float(
                            rng.uniform(variable.minimum, variable.maximum)
                        )
                if (
                    "eta" not in params
                    or "wclash" not in params
                    or float(params["wclash"]) >= float(params["eta"])
                ):
                    proposals.append(self.repair(params))
                    break
        return proposals

    def latin_hypercube(self, population: int, rng: np.random.Generator) -> list[dict]:
        latent = np.empty((population, len(self.variables)), dtype=float)
        for column in range(len(self.variables)):
            latent[:, column] = (
                rng.permutation(population) + rng.random(population)
            ) / population

        proposals = []
        eta_index = self.names.index("eta") if "eta" in self.names else None
        wclash_index = (
            self.names.index("wclash") if "wclash" in self.names else None
        )
        for row in latent:
            params: dict[str, float | int] = {}
            for index, variable in enumerate(self.variables):
                if index == wclash_index and eta_index is not None:
                    continue
                maximum = variable.maximum
                if index == eta_index and wclash_index is not None:
                    wclash_var = self.variables[wclash_index]
                    maximum = min(
                        maximum,
                        math.floor(wclash_var.maximum)
                        if wclash_var.kind == "int"
                        else wclash_var.maximum,
                    )
                raw = variable.minimum + row[index] * (
                    maximum - variable.minimum
                )
                params[variable.name] = (
                    int(np.clip(round(raw), math.ceil(variable.minimum), math.floor(maximum)))
                    if variable.kind == "int"
                    else float(raw)
                )
            if wclash_index is not None and eta_index is not None:
                variable = self.variables[wclash_index]
                minimum = max(variable.minimum, float(params["eta"]))
                raw = minimum + row[wclash_index] * (variable.maximum - minimum)
                params["wclash"] = (
                    int(np.clip(round(raw), math.ceil(minimum), math.floor(variable.maximum)))
                    if variable.kind == "int"
                    else float(raw)
                )
            proposals.append(self.repair(params))
        return proposals


def _dominates(left: np.ndarray, right: np.ndarray) -> bool:
    return bool(np.all(left >= right) and np.any(left > right))


def nondominated_sort(
    objectives: Sequence[Sequence[float]] | np.ndarray,
    valid: Sequence[bool] | np.ndarray | None = None,
) -> list[list[int]]:
    """Return Pareto fronts for maximization, with invalid rows in the last front."""
    values = np.asarray(objectives, dtype=float)
    if values.ndim != 2:
        raise ValueError("objectives must be a two-dimensional array")
    n_rows = len(values)
    valid_mask = np.all(np.isfinite(values), axis=1)
    if valid is not None:
        supplied = np.asarray(valid, dtype=bool)
        if supplied.shape != (n_rows,):
            raise ValueError("valid mask has the wrong shape")
        valid_mask &= supplied

    valid_indices = np.flatnonzero(valid_mask).tolist()
    dominated_count = {index: 0 for index in valid_indices}
    dominates = {index: [] for index in valid_indices}
    for offset, left in enumerate(valid_indices):
        for right in valid_indices[offset + 1 :]:
            if _dominates(values[left], values[right]):
                dominates[left].append(right)
                dominated_count[right] += 1
            elif _dominates(values[right], values[left]):
                dominates[right].append(left)
                dominated_count[left] += 1

    fronts: list[list[int]] = []
    current = [index for index in valid_indices if dominated_count[index] == 0]
    while current:
        current.sort()
        fronts.append(current)
        following = []
        for left in current:
            for right in dominates[left]:
                dominated_count[right] -= 1
                if dominated_count[right] == 0:
                    following.append(right)
        current = following

    invalid_indices = np.flatnonzero(~valid_mask).tolist()
    if invalid_indices:
        fronts.append(invalid_indices)
    return fronts


def das_dennis_reference_directions(n_objectives: int, minimum_count: int) -> np.ndarray:
    """Generate the smallest single-layer Das-Dennis lattice covering the population."""
    if n_objectives < 2 or minimum_count < 1:
        raise ValueError("n_objectives must be >= 2 and minimum_count must be >= 1")
    divisions = 1
    while math.comb(divisions + n_objectives - 1, n_objectives - 1) < minimum_count:
        divisions += 1

    points: list[list[int]] = []

    def visit(prefix: list[int], remaining: int, dimensions_left: int) -> None:
        if dimensions_left == 1:
            points.append(prefix + [remaining])
            return
        for value in range(remaining + 1):
            visit(prefix + [value], remaining - value, dimensions_left - 1)

    visit([], divisions, n_objectives)
    return np.asarray(points, dtype=float) / divisions


def _normalize_for_nsga3(values: np.ndarray) -> np.ndarray:
    costs = -np.asarray(values, dtype=float)
    shifted = costs - costs.min(axis=0)
    n_objectives = shifted.shape[1]
    extreme_indices = []
    for objective in range(n_objectives):
        weights = np.full(n_objectives, 1e-6)
        weights[objective] = 1.0
        extreme_indices.append(int(np.argmin(np.max(shifted / weights, axis=1))))
    extreme = shifted[extreme_indices]
    nadir = shifted.max(axis=0)
    try:
        plane = np.linalg.solve(extreme, np.ones(n_objectives))
        intercepts = 1.0 / plane
        if (
            not np.allclose(extreme @ plane, np.ones(n_objectives))
            or np.any(~np.isfinite(intercepts))
            or np.any(intercepts <= 1e-12)
            or np.any(intercepts > nadir + 1e-10)
        ):
            raise np.linalg.LinAlgError
    except np.linalg.LinAlgError:
        intercepts = nadir
    intercepts = np.where(intercepts > 1e-12, intercepts, 1.0)
    return shifted / intercepts


def _associate(values: np.ndarray, directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    normalized = _normalize_for_nsga3(values)
    unit = directions / np.linalg.norm(directions, axis=1, keepdims=True)
    projections = normalized @ unit.T
    residual = normalized[:, None, :] - projections[:, :, None] * unit[None, :, :]
    distances = np.linalg.norm(residual, axis=2)
    niches = np.argmin(distances, axis=1)
    return niches, distances[np.arange(len(values)), niches]


def nsga3_environmental_selection(
    objectives: Sequence[Sequence[float]] | np.ndarray,
    n_select: int,
    reference_directions: np.ndarray | None = None,
    valid: Sequence[bool] | np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> list[int]:
    """Select maximization rows using NSGA-III front filling and reference niching."""
    values = np.asarray(objectives, dtype=float)
    if values.ndim != 2 or len(values) < n_select or n_select < 1:
        raise ValueError("selection requires a 2D population with n_select feasible rows")
    if rng is None:
        rng = np.random.default_rng(0)
    valid_mask = np.all(np.isfinite(values), axis=1)
    if valid is not None:
        valid_mask &= np.asarray(valid, dtype=bool)
    valid_count = int(valid_mask.sum())
    target_valid = min(n_select, valid_count)
    directions = (
        das_dennis_reference_directions(values.shape[1], n_select)
        if reference_directions is None
        else np.asarray(reference_directions, dtype=float)
    )

    selected: list[int] = []
    split_front: list[int] = []
    for front in nondominated_sort(values, valid_mask):
        front = [index for index in front if valid_mask[index]]
        if not front:
            continue
        if len(selected) + len(front) <= target_valid:
            selected.extend(front)
        else:
            split_front = front
            break

    if len(selected) < target_valid and split_front:
        participating = np.asarray(selected + split_front, dtype=int)
        niches, distances = _associate(values[participating], directions)
        local_by_global = {
            int(global_index): local
            for local, global_index in enumerate(participating)
        }
        niche_count = np.zeros(len(directions), dtype=int)
        for index in selected:
            niche_count[niches[local_by_global[index]]] += 1
        remaining = set(split_front)
        while len(selected) < target_valid:
            available_niches = sorted(
                {int(niches[local_by_global[index]]) for index in remaining}
            )
            minimum = min(niche_count[niche] for niche in available_niches)
            tied = [niche for niche in available_niches if niche_count[niche] == minimum]
            niche = int(rng.choice(tied))
            candidates = [
                index
                for index in sorted(remaining)
                if int(niches[local_by_global[index]]) == niche
            ]
            if niche_count[niche] == 0:
                choice = min(
                    candidates,
                    key=lambda index: (distances[local_by_global[index]], index),
                )
            else:
                choice = int(rng.choice(candidates))
            selected.append(choice)
            remaining.remove(choice)
            niche_count[niche] += 1

    if len(selected) < n_select:
        invalid_indices = np.flatnonzero(~valid_mask)
        selected.extend(int(index) for index in invalid_indices[: n_select - len(selected)])
    return selected


def candidate_objectives(
    candidates: Sequence[CandidateRecord],
    use_crit_score: bool,
) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    valid = []
    for candidate in candidates:
        row = [candidate.representative_rank_score]
        if use_crit_score:
            row.append(candidate.representative_crit_score)
        row.extend(
            [
                candidate.representative_epitope_recall,
                candidate.representative_clash_low,
            ]
        )
        rows.append(row)
        valid.append(candidate.n_valid > 0)
    return np.asarray(rows, dtype=float), np.asarray(valid, dtype=bool)


def nsga3_survivor_population(
    candidates: Sequence[CandidateRecord],
    population: int,
    use_crit_score: bool,
    case_id: str,
    search_seed: int,
) -> list[CandidateRecord]:
    """Reconstruct the current generational population from full history."""
    by_round: dict[int, list[CandidateRecord]] = {}
    for candidate in candidates:
        if candidate.round_num > 0:
            by_round.setdefault(candidate.round_num, []).append(candidate)
    if not by_round:
        return []
    rounds = sorted(by_round)
    if rounds != list(range(1, rounds[-1] + 1)):
        raise ValueError("NSGA-III history has non-contiguous rounds")
    if any(len(by_round[round_num]) != population for round_num in rounds):
        raise ValueError("NSGA-III history contains an incomplete generation")

    survivors = list(by_round[1])
    for round_num in rounds[1:]:
        combined = survivors + by_round[round_num]
        objectives, valid = candidate_objectives(combined, use_crit_score)
        selected = nsga3_environmental_selection(
            objectives,
            population,
            das_dennis_reference_directions(objectives.shape[1], population),
            valid,
            stable_rng(case_id, round_num, search_seed, stream="survival"),
        )
        survivors = [combined[index] for index in selected]
    return survivors


def _sbx_pair(
    first: np.ndarray,
    second: np.ndarray,
    rng: np.random.Generator,
    distribution_index: float = 15.0,
) -> tuple[np.ndarray, np.ndarray]:
    child_a = first.copy()
    child_b = second.copy()
    for index in range(len(first)):
        if rng.random() > 0.5 or abs(first[index] - second[index]) < 1e-14:
            continue
        low, high = sorted((first[index], second[index]))
        random_value = rng.random()
        beta = 1.0 + 2.0 * low / (high - low)
        alpha = 2.0 - beta ** -(distribution_index + 1.0)
        if random_value <= 1.0 / alpha:
            beta_q = (random_value * alpha) ** (1.0 / (distribution_index + 1.0))
        else:
            beta_q = (1.0 / (2.0 - random_value * alpha)) ** (
                1.0 / (distribution_index + 1.0)
            )
        left = 0.5 * ((low + high) - beta_q * (high - low))
        beta = 1.0 + 2.0 * (1.0 - high) / (high - low)
        alpha = 2.0 - beta ** -(distribution_index + 1.0)
        if random_value <= 1.0 / alpha:
            beta_q = (random_value * alpha) ** (1.0 / (distribution_index + 1.0))
        else:
            beta_q = (1.0 / (2.0 - random_value * alpha)) ** (
                1.0 / (distribution_index + 1.0)
            )
        right = 0.5 * ((low + high) + beta_q * (high - low))
        if rng.random() <= 0.5:
            left, right = right, left
        child_a[index] = np.clip(left, 0.0, 1.0)
        child_b[index] = np.clip(right, 0.0, 1.0)
    return child_a, child_b


def _polynomial_mutation(
    vector: np.ndarray,
    rng: np.random.Generator,
    distribution_index: float = 20.0,
) -> np.ndarray:
    child = vector.copy()
    probability = 1.0 / len(child)
    for index, value in enumerate(child):
        if rng.random() > probability:
            continue
        random_value = rng.random()
        if random_value < 0.5:
            delta = 2.0 * random_value + (1.0 - 2.0 * random_value) * (
                1.0 - value
            ) ** (distribution_index + 1.0)
            delta_q = delta ** (1.0 / (distribution_index + 1.0)) - 1.0
        else:
            delta = 2.0 * (1.0 - random_value) + 2.0 * (
                random_value - 0.5
            ) * value ** (distribution_index + 1.0)
            delta_q = 1.0 - delta ** (1.0 / (distribution_index + 1.0))
        child[index] = np.clip(value + delta_q, 0.0, 1.0)
    return child


def nsga3_offspring(
    space: DecisionSpace,
    candidates: Sequence[CandidateRecord],
    population: int,
    use_crit_score: bool,
    rng: np.random.Generator,
) -> list[dict]:
    if not candidates:
        raise ValueError("NSGA-III offspring require prior evaluated candidates")
    objectives, valid = candidate_objectives(candidates, use_crit_score)
    directions = das_dennis_reference_directions(objectives.shape[1], population)
    selected = nsga3_environmental_selection(
        objectives,
        min(population, len(candidates)),
        directions,
        valid,
        rng,
    )
    parents = [space.encode(candidates[index].params) for index in selected]
    offspring = []
    while len(offspring) < population:
        parent_indices = rng.choice(len(parents), size=2, replace=len(parents) < 2)
        first, second = _sbx_pair(
            parents[int(parent_indices[0])],
            parents[int(parent_indices[1])],
            rng,
        )
        offspring.append(space.decode(_polynomial_mutation(first, rng)))
        if len(offspring) < population:
            offspring.append(space.decode(_polynomial_mutation(second, rng)))
    return offspring


def propose_round(
    algorithm: str,
    case: CaseConfig,
    round_num: int,
    population: int,
    search_seed: int,
    prior_candidates: Sequence[CandidateRecord] = (),
) -> list[dict]:
    if algorithm not in {"random", "nsga3"}:
        raise ValueError(f"unsupported algorithm: {algorithm}")
    if round_num < 1 or population < 1:
        raise ValueError("round_num and population must be positive")
    space = DecisionSpace(case.param_space)
    rng = stable_rng(case.case_id, round_num, search_seed)
    if algorithm == "random":
        return space.uniform(population, rng)
    if round_num == 1:
        return space.latin_hypercube(population, rng)
    parents = nsga3_survivor_population(
        prior_candidates,
        population,
        bool(case.sar_weights),
        case.case_id,
        search_seed,
    )
    return nsga3_offspring(
        space,
        parents,
        population,
        bool(case.sar_weights),
        rng,
    )
