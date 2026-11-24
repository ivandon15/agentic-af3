"""Round execution, compatible state checkpointing, and resume validation."""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

from agent.state import CandidateRecord, OptState, StructureRecord
from af3_epitope.params import validate_normal_mode
from cases.schema import CaseConfig

from agent_baseline.search import DecisionSpace, propose_round


CONFIG_VERSION = 1


def _case_fingerprint(case: CaseConfig) -> str:
    digest = hashlib.sha256()
    payload = json.dumps(
        dataclasses.asdict(case),
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    digest.update(payload)
    af3_input = Path(case.af3_json)
    if af3_input.is_file():
        digest.update(af3_input.read_bytes())
    return digest.hexdigest()


def baseline_config(
    case: CaseConfig,
    algorithm: str,
    rounds: int,
    population: int,
    agent_seeds: int,
    agent_samples: int,
    steps: int,
    search_seed: int,
    normal_mode: str,
    gpus: list[int],
) -> dict:
    objectives = ["representative_rank_score"]
    if case.sar_weights:
        objectives.append("representative_crit_score")
    objectives.extend(["representative_epitope_recall", "representative_clash_low"])
    return {
        "format_version": CONFIG_VERSION,
        "algorithm": algorithm,
        "case_id": case.case_id,
        "case_fingerprint": _case_fingerprint(case),
        "protocol": {
            "rounds": rounds,
            "population": population,
            "agent_seeds": agent_seeds,
            "agent_samples": agent_samples,
            "default_steps": steps,
            "normal_mode": normal_mode,
            "search_seed": search_seed,
            "skip_vanilla": True,
        },
        "objectives": objectives,
        "decision_space": DecisionSpace(case.param_space).metadata(),
        "runtime": {"gpus": gpus},
    }


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _validate_resume_config(path: Path, expected: dict) -> None:
    if not path.exists():
        raise ValueError(f"--resume requires {path}")
    actual = json.loads(path.read_text(encoding="utf-8"))
    comparable = (
        "format_version",
        "algorithm",
        "case_id",
        "case_fingerprint",
        "protocol",
        "objectives",
        "decision_space",
    )
    mismatches = [key for key in comparable if actual.get(key) != expected.get(key)]
    if mismatches:
        raise ValueError(
            "resume configuration mismatch in: " + ", ".join(mismatches)
        )


def _completed_rounds(state: OptState, population: int) -> int:
    counts = Counter(
        candidate.round_num
        for candidate in state.candidates
        if candidate.round_num > 0
    )
    if any(candidate.round_num <= 0 for candidate in state.candidates):
        raise ValueError("baseline state must not contain vanilla or round-zero candidates")
    if not counts:
        return 0
    maximum = max(counts)
    expected = set(range(1, maximum + 1))
    if set(counts) != expected:
        raise ValueError("state.json has non-contiguous completed rounds")
    wrong = {round_num: count for round_num, count in counts.items() if count != population}
    if wrong:
        raise ValueError(f"state.json has incomplete rounds: {wrong}")
    return maximum


def _proposal_rows(round_num: int, proposals: list[dict]) -> list[dict]:
    return [
        {"tag": f"r{round_num:02d}_c{index:03d}", "params": params}
        for index, params in enumerate(proposals)
    ]


def _load_completed_result(
    output_dir: Path,
    proposal: dict,
    case: CaseConfig,
    expected_structures: int,
) -> dict | None:
    result_path = output_dir / "result.json"
    eval_path = output_dir / "eval.csv"
    if not result_path.is_file() or not eval_path.is_file():
        return None
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if (
            result.get("tag") != proposal["tag"]
            or result.get("params") != proposal["params"]
            or int(result.get("rc", 0)) != 0
            or int(result.get("summary", {}).get("n_total", 0))
            != expected_structures
        ):
            return None
        structures = []
        with eval_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if str(row.get("filter_pass", "")).strip().lower() != "true":
                    continue
                clash = float(row.get("clash_atom_frac") or 0.0)
                structures.append(
                    StructureRecord(
                        sample=str(row.get("sample", "")),
                        tag=proposal["tag"],
                        round_num=0,
                        params=proposal["params"],
                        rank_score=float(row.get("rank_score") or 0.0),
                        crit_score=float(row.get("crit_score") or 0.0),
                        epitope_recall=float(row.get("epitope_recall") or 0.0),
                        clash_low=1.0 - clash,
                    )
                )
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None
    result["output_dir"] = str(output_dir)
    result["structures"] = structures
    return result


def _execute_round(
    case: CaseConfig,
    runs_dir: Path,
    round_num: int,
    proposal_rows: list[dict],
    gpus: list[int],
    seeds: list[int],
    samples: int,
    default_steps: int,
    normal_mode: str,
    task_runner: Callable[[dict], dict] | None,
) -> list[dict]:
    if task_runner is None:
        from agent.sub_agent import run_task

        task_runner = run_task

    assignments: list[list[tuple[int, dict]]] = [[] for _ in gpus]
    for index, proposal in enumerate(proposal_rows):
        assignments[index % len(gpus)].append((index, proposal))

    def run_gpu_batch(gpu: int, batch: list[tuple[int, dict]]) -> list[tuple[int, dict]]:
        completed = []
        for index, proposal in batch:
            params = proposal["params"]
            output_dir = runs_dir / f"round{round_num:02d}" / proposal["tag"]
            existing = _load_completed_result(
                output_dir,
                proposal,
                case,
                len(seeds) * samples,
            )
            if existing is not None:
                print(f"[baseline] reusing completed candidate: {proposal['tag']}")
                completed.append((index, existing))
                continue
            if output_dir.exists():
                shutil.rmtree(output_dir)
            task = {
                "tag": proposal["tag"],
                "params": params,
                "output_dir": str(output_dir),
                "case": case,
                "seeds": seeds,
                "samples": samples,
                "gpu": gpu,
                "steps": int(params.get("num_diffusion_steps", default_steps)),
                "normal_mode": normal_mode,
            }
            completed.append((index, task_runner(task)))
        return completed

    indexed_results: list[tuple[int, dict]] = []
    failures = []
    with ThreadPoolExecutor(max_workers=len(gpus)) as executor:
        futures = {
            executor.submit(run_gpu_batch, gpu, batch): gpu
            for gpu, batch in zip(gpus, assignments)
            if batch
        }
        for future in as_completed(futures):
            gpu = futures[future]
            try:
                indexed_results.extend(future.result())
            except Exception as error:
                failures.append((gpu, error))
    if failures:
        details = "; ".join(f"gpu {gpu}: {error}" for gpu, error in failures)
        raise RuntimeError(f"round {round_num} failed; state not checkpointed: {details}")
    indexed_results.sort(key=lambda item: item[0])
    if len(indexed_results) != len(proposal_rows):
        raise RuntimeError(f"round {round_num} returned an incomplete population")
    expected_structures = len(seeds) * samples
    invalid_results = []
    for index, result in indexed_results:
        rc = int(result.get("rc", 0))
        n_total = int(result.get("summary", {}).get("n_total", 0))
        if rc != 0 or n_total != expected_structures:
            invalid_results.append(
                f"{proposal_rows[index]['tag']}(rc={rc}, "
                f"n_total={n_total}, expected={expected_structures})"
            )
    if invalid_results:
        raise RuntimeError(
            f"round {round_num} has failed or incomplete candidates; "
            "state not checkpointed: " + ", ".join(invalid_results)
        )
    return [result for _, result in indexed_results]


def run_baseline(
    case: CaseConfig,
    algorithm: str,
    rounds: int,
    population: int,
    agent_seeds: int,
    agent_samples: int,
    steps: int,
    gpus: list[int],
    search_seed: int,
    normal_mode: str,
    runs_dir: Path,
    resume: bool = False,
    dry_run: bool = False,
    task_runner: Callable[[dict], dict] | None = None,
) -> OptState:
    if algorithm not in {"random", "nsga3"}:
        raise ValueError("algorithm must be random or nsga3")
    if min(rounds, population, agent_seeds, agent_samples, steps) < 1:
        raise ValueError("rounds, population, seeds, samples, and steps must be positive")
    if not gpus or any(gpu < 0 for gpu in gpus):
        raise ValueError("at least one non-negative GPU ID is required")
    if len(set(gpus)) != len(gpus):
        raise ValueError("GPU IDs must be unique")
    validate_normal_mode(normal_mode)
    DecisionSpace(case.param_space)

    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    config_path = runs_dir / "baseline_config.json"
    state_path = runs_dir / "state.json"
    config = baseline_config(
        case,
        algorithm,
        rounds,
        population,
        agent_seeds,
        agent_samples,
        steps,
        search_seed,
        normal_mode,
        gpus,
    )
    if resume:
        _validate_resume_config(config_path, config)
        if not state_path.exists():
            raise ValueError(f"--resume requires {state_path}")
        state = OptState.load(state_path)
        if state.case_id != case.case_id:
            raise ValueError("state.json case_id does not match the requested case")
        state.use_crit_score = bool(case.sar_weights)
        state.refresh_candidate_representatives()
        state._recompute_pareto()
        state._recompute_best()
        completed = _completed_rounds(state, population)
    else:
        if config_path.exists() or state_path.exists():
            raise ValueError(f"{runs_dir} already contains a baseline run; use --resume")
        _write_json(config_path, config)
        state = OptState(case.case_id, use_crit_score=bool(case.sar_weights))
        completed = 0
        state.save(state_path)

    if dry_run:
        if completed:
            raise ValueError("--dry-run only writes round-1 proposals for a new run")
        proposals = propose_round(algorithm, case, 1, population, search_seed)
        rows = _proposal_rows(1, proposals)
        proposal_path = runs_dir / "round01" / "proposals.json"
        _write_json(proposal_path, rows)
        print(json.dumps(rows, indent=2))
        print(f"[baseline] dry-run proposals: {proposal_path}")
        return state

    seeds = list(range(1, agent_seeds + 1))
    print(
        f"[baseline] case={case.case_id} algorithm={algorithm} "
        f"rounds={rounds} population={population} gpus={gpus}"
    )
    for round_num in range(completed + 1, rounds + 1):
        proposals = propose_round(
            algorithm,
            case,
            round_num,
            population,
            search_seed,
            state.candidates,
        )
        rows = _proposal_rows(round_num, proposals)
        _write_json(runs_dir / f"round{round_num:02d}" / "proposals.json", rows)
        print(f"[baseline] round {round_num}/{rounds}: evaluating {population} candidates")
        results = _execute_round(
            case,
            runs_dir,
            round_num,
            rows,
            gpus,
            seeds,
            agent_samples,
            steps,
            normal_mode,
            task_runner,
        )
        for result in results:
            record = CandidateRecord.from_result(result, round_num)
            state.update(record)
            structures = result.get("structures", [])
            for structure in structures:
                structure.round_num = round_num
            if structures:
                state.add_structures(structures)
        state.refresh_candidate_representatives()
        state._recompute_pareto()
        state._recompute_best()
        if sum(candidate.round_num == round_num for candidate in state.candidates) != population:
            raise RuntimeError("completed round does not contain exactly population candidates")
        state.save(state_path)
        valid = sum(candidate.n_valid > 0 for candidate in state.candidates if candidate.round_num == round_num)
        print(f"[baseline] round {round_num} complete: valid_candidates={valid}/{population}")
    print(f"[baseline] complete: {state_path}")
    return state
