"""
agent/orchestrator.py — GEPA-style Pareto optimization loop for structllm_v2.

Key difference from structllm v1:
  - Tracks a case-aware Pareto frontier over rank, epitope recall, clash, and optional SAR
  - Meta-reviewer sees all Pareto-front candidates, not just the single best
  - State is checkpointed as JSON after every round (resume-safe)
  - Multi-GPU parallel execution via ThreadPoolExecutor

Usage:
    python -m agent.orchestrator \\
        --case /path/to/case.json \\
        --rounds 8 \\
        --agent-seeds 2 \\
        --gpu 0 1 2 \\
        --runs-dir runs/example

    # Skip baseline (already run):
    python -m agent.orchestrator --case /path/to/case.json --rounds 5 --gpu 0 --skip-baseline

    # Dry-run (LLM only, no AF3):
    python -m agent.orchestrator --case /path/to/case.json --rounds 2 --gpu 0 --dry-run
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from agent.llm_client import make_client, default_model, TokenUsage
from agent.meta_reviewer import EVIDENCE_PROFILES, propose_tasks, update_experience
from agent.state import CandidateRecord, OptState
from agent.sub_agent import run_task, _normalize_params
from cases.schema import (
    CaseConfig, af3_input_sha256, load_case, read_af3_input, validate_af3_chain_mapping,
)
from af3_epitope.params import VANILLA, NORMAL_MODES, validate_normal_mode

from af3_epitope.runner import init_case


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

class _Logger:
    def __init__(self, log_path: Path):
        self._fh = open(log_path, "a", encoding="utf-8", buffering=1)

    def __call__(self, msg: str) -> None:
        print(msg, flush=True)
        self._fh.write(msg + "\n")

    def close(self) -> None:
        self._fh.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_seeds(n: int) -> list[int]:
    """Fixed seeds 1..N every round for reproducible comparison."""
    return list(range(1, n + 1))


def _round_dir(runs_dir: Path, round_num: int) -> Path:
    return runs_dir / f"round{round_num:02d}"


def _assign_output_dirs(tasks: list[dict], runs_dir: Path, round_num: int) -> None:
    """Fill in output_dir for each task in-place."""
    for t in tasks:
        t["output_dir"] = str(_round_dir(runs_dir, round_num) / t["tag"])


def _print_round_summary(log, round_num: int, results: list[dict], state: OptState) -> None:
    log(f"\n[orchestrator] Round {round_num} results:")
    for r in results:
        s = r.get("summary", {})
        log(
            f"  {r['tag']:30}  "
            f"n_valid={s.get('n_valid')}/{s.get('n_total')}  "
            f"representative={s.get('representative_sample')}  "
            f"rank={s.get('representative_rank_score')}  "
            f"crit={s.get('representative_crit_score')}  "
            f"epitope_recall={s.get('representative_epitope_recall')}  "
            f"com_dist={s.get('com_dist_best')}  "
            f"approach_angle={s.get('approach_angle_best')}°  "
            f"signed_depth={s.get('signed_depth_best')}Å  "
            f"elapsed={r.get('elapsed')}s  rc={r.get('rc')}"
        )
    log(f"\n[orchestrator] {state.summary_str()}")
    log(f"\n[orchestrator] Pareto front ({len(state.pareto_front)} candidates):")
    for c in state.pareto_candidates():
        log(
            f"  {c.tag:30}  "
            f"representative={c.representative_sample}  "
            f"rank={c.representative_rank_score:.4f}  n_valid={c.n_valid}  "
            f"crit={c.representative_crit_score:.3f}  "
            f"epitope_recall={c.representative_epitope_recall:.3f}  "
            f"clash_low={c.representative_clash_low:.3f}"
        )


# ---------------------------------------------------------------------------
# Baseline evaluation
# ---------------------------------------------------------------------------

def run_baseline(
    case: CaseConfig,
    seeds: list[int],
    gpus: list[int],
    runs_dir: Path,
    steps: int,
    vanilla_samples: int,
    normal_mode: str,
    log,
) -> CandidateRecord:
    """Evaluate VANILLA (no guidance) as the baseline for comparison.

    Uses ForceParams with eta=whs=wclash=0 so the agent can measure improvement
    over unguided AF3.
    """
    import dataclasses
    vanilla_params = dataclasses.asdict(VANILLA)

    task = {
        "tag":        "baseline_vanilla",
        "params":     vanilla_params,
        "case":       case,
        "seeds":      seeds,
        "gpu":        gpus[0],
        "steps":      steps,
        "samples":    vanilla_samples,
        "output_dir": str(runs_dir / "round00" / "baseline_vanilla"),
        "normal_mode": normal_mode,
    }
    log("[orchestrator] Running vanilla baseline (no guidance forces)...")
    result = run_task(task)
    log(f"[orchestrator] Baseline done: {result.get('summary', {})}")
    return CandidateRecord.from_result(result, round_num=0)


# ---------------------------------------------------------------------------
# Final report generation
# ---------------------------------------------------------------------------

def generate_final_report(state: OptState, case: CaseConfig,
                           runs_dir: Path, usage: TokenUsage) -> str:
    """Generate a markdown report summarizing the full optimization run."""
    client = make_client()
    model  = default_model()

    exp_path = runs_dir / "experience.md"
    experience = exp_path.read_text(encoding="utf-8")[:3000] if exp_path.exists() else ""
    best = state.best_candidate()

    system = (
        "You are summarizing results from a structllm_v2 AF3 epitope-guidance "
        "parameter optimization experiment. Write in clean markdown."
    )
    user = (
        f"## Case: {case.case_id}\n{case.description}\n\n"
        f"## Optimization summary\n{state.round_table()}\n\n"
        f"## Best candidate: {best.tag if best else 'none'}\n"
        + (f"params: {json.dumps(best.params, indent=2)}\n"
           f"representative={best.representative_sample}  "
           f"rank={best.representative_rank_score:.4f}  n_valid={best.n_valid}  "
           f"crit={best.representative_crit_score:.3f}  "
           f"epitope_recall={best.representative_epitope_recall:.3f}  "
           f"clash_low={best.representative_clash_low:.3f}\n" if best else "")
        + f"\n## Accumulated experience:\n{experience}\n\n"
        "Write a concise experiment report with sections:\n"
        "1. Executive Summary (3-5 sentences)\n"
        "2. Key Findings (bullets with specific numbers)\n"
        "3. Best Parameter Configuration (the params to use for future runs)\n"
        "4. Limitations & Next Steps\n"
    )

    from agent.llm_client import run_loop
    report_max = int(os.getenv("AGENT_REPORT_MAX_TOKENS", "8192"))
    text = run_loop(
        client=client, model=model, system=system, tools=[],
        messages=[{"role": "user", "content": user}],
        on_tool_call=lambda n, i: "{}",
        max_tokens=report_max, usage=usage,
    )
    return f"# structllm_v2 Experiment Report — {case.case_id}\n\n{text}\n\n{state.round_table()}"


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def _run_input(case: CaseConfig, af3_input: dict) -> dict:
    return {
        "pocket": [list(pair) for pair in sorted({tuple(pair) for pair in case.epitope_residues})],
        "receptor_chains": sorted(case.rec_chains),
        "site_chains": sorted(set(case.epi_asym_ids)),
        "peptide_chain": case.pep_asym_id,
        "af3_sha256": af3_input_sha256(af3_input),
    }


def _validate_resume_input(state_path: Path, case_id: str, run_input: dict) -> None:
    checkpoint = json.loads(state_path.read_text())
    if checkpoint.get("case_id") != case_id:
        raise ValueError("Resume case_id differs from the checkpoint. Use a new run directory.")
    previous = checkpoint.get("run_input")
    if not isinstance(previous, dict):
        raise ValueError("This older checkpoint has no input fingerprint. Start a new run to verify inputs.")
    if previous.get("af3_sha256") != run_input["af3_sha256"]:
        raise ValueError("AF3 input differs from the checkpoint. Use a new run directory.")
    if previous != run_input:
        raise ValueError("Pocket or chain mapping differs from the checkpoint. Use a new run directory.")


def run(
    case: CaseConfig,
    n_rounds: int,
    agent_seeds: list[int],
    vanilla_seeds: list[int],
    gpus: list[int],
    runs_dir: Path,
    steps: int = 200,
    agent_samples: int = 1,
    vanilla_samples: int = 10,
    dry_run: bool = False,
    skip_baseline: bool = False,
    resume: bool = False,
    n_optimization: int = 3,
    n_exploration: int = 2,
    explore_first_percent: float = 0.0,
    normal_mode: str = "pca",
    evidence_profile: str = "ground_truth",
    run_input: dict | None = None,
) -> OptState:
    runs_dir.mkdir(parents=True, exist_ok=True)
    validate_normal_mode(normal_mode)
    if evidence_profile not in EVIDENCE_PROFILES:
        raise ValueError(
            f"evidence_profile must be one of {EVIDENCE_PROFILES}; "
            f"got {evidence_profile!r}"
        )
    log = _Logger(runs_dir / "orchestrator.log")
    usage = TokenUsage()

    log(f"\n{'='*60}")
    log(f"[orchestrator] structllm_v2 GEPA optimization")
    log(f"[orchestrator] case={case.case_id}  rounds={n_rounds}")
    log(f"[orchestrator] agent_seeds={len(agent_seeds)}×{agent_samples}  vanilla_seeds={len(vanilla_seeds)}×{vanilla_samples}")
    if not 0.0 <= explore_first_percent <= 100.0:
        raise ValueError("explore_first_percent must be between 0 and 100")
    explore_heavy_rounds = (
        math.ceil(n_rounds * explore_first_percent / 100.0)
        if explore_first_percent > 0 else 0
    )
    log(f"[orchestrator] gpus={gpus}  steps={steps}  normal_mode={normal_mode}  "
        f"evidence_profile={evidence_profile}  dry_run={dry_run}  "
        f"n_optimization={n_optimization}  n_exploration={n_exploration}  "
        f"explore_first_percent={explore_first_percent:g}")
    log(f"{'='*60}\n")

    # Load or init state
    state_path = runs_dir / "state.json"
    use_crit_score = bool(case.sar_weights)
    if resume and state_path.exists():
        state = OptState.load(state_path)
        # The case configuration is authoritative for legacy checkpoints that
        # predate case-aware Pareto objectives.
        state.use_crit_score = use_crit_score
        state.refresh_candidate_representatives()
        state._recompute_pareto()
        state._recompute_best()
        state._structure_hv_cache = None
        log(f"[orchestrator] Resumed state: {state.summary_str()}")
        start_round = (max(c.round_num for c in state.candidates) + 1) if state.candidates else 1
    else:
        state = OptState(case_id=case.case_id, use_crit_score=use_crit_score)
        state.run_input = run_input
        start_round = 1

        # Round 0: baseline — stored for reference but NOT added to Pareto front
        if not skip_baseline and not dry_run:
            baseline_rec = run_baseline(
                case, vanilla_seeds, gpus, runs_dir, steps, vanilla_samples,
                normal_mode, log,
            )
            # Store in candidates list without updating Pareto front
            state.candidates.append(baseline_rec)
            state.save(state_path)
            s = baseline_rec.summary
            log(
                f"[orchestrator] Baseline recorded (reference only, not in Pareto):  "
                f"representative={s.get('representative_sample')}  "
                f"rank={s.get('representative_rank_score')}  n_valid={s.get('n_valid')}/{s.get('n_total')}  "
                f"crit={s.get('representative_crit_score')}  "
                f"epitope_recall={s.get('representative_epitope_recall')}  "
                f"com_dist={s.get('com_dist_best')}  "
                f"approach_angle={s.get('approach_angle_best')}°  signed_depth={s.get('signed_depth_best')}Å"
            )

    pareto_objectives = "rank,epitope_recall,clash_low"
    if state.use_crit_score:
        pareto_objectives = "rank,crit_score,epitope_recall,clash_low"
    log(f"[orchestrator] Pareto objectives: {pareto_objectives}")

    # Optimization rounds
    # ``n_rounds`` is the target total, including rounds already present in a
    # resumed state. This prevents ``--resume --rounds 5`` from accidentally
    # appending five more rounds to a partially or fully completed five-round run.
    for round_num in range(start_round, n_rounds + 1):
        log(f"\n{'─'*50}")
        log(f"[orchestrator] Round {round_num}/{n_rounds}  "
            f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        round_n_optimization = n_optimization
        round_n_exploration = n_exploration
        phase = "static"
        if explore_first_percent > 0:
            if round_num <= explore_heavy_rounds:
                round_n_optimization, round_n_exploration = 1, 4
                phase = "explore-heavy"
            else:
                round_n_optimization, round_n_exploration = 4, 1
                phase = "exploit-heavy"
        log(
            f"[orchestrator] Task mix: phase={phase}  "
            f"exploitation={round_n_optimization}  exploration={round_n_exploration}"
        )

        # Meta-reviewer: propose tasks from Pareto front
        log("[orchestrator] Running meta-reviewer...")
        tasks = propose_tasks(
            state=state,
            case=case,
            round_num=round_num,
            seeds=agent_seeds,
            gpus=gpus,
            usage=usage,
            runs_dir=runs_dir,
            n_optimization=round_n_optimization,
            n_exploration=round_n_exploration,
            samples_per_seed=agent_samples,
            normal_mode=normal_mode,
            evidence_profile=evidence_profile,
        )
        actual_mix = {
            "optimization": sum(t.get("type") == "optimization" for t in tasks),
            "exploration": sum(t.get("type") == "exploration" for t in tasks),
        }
        expected_mix = {
            "optimization": round_n_optimization,
            "exploration": round_n_exploration,
        }
        if actual_mix != expected_mix or len(tasks) != sum(expected_mix.values()):
            raise RuntimeError(
                f"Round {round_num} task budget mismatch: "
                f"expected={expected_mix}, actual={actual_mix}, total={len(tasks)}"
            )
        _assign_output_dirs(tasks, runs_dir, round_num)
        for t in tasks:
            t.setdefault("samples", agent_samples)
            t.setdefault("steps", steps)
            t["normal_mode"] = normal_mode

        log(f"[orchestrator] {len(tasks)} task(s) proposed:")
        for t in tasks:
            log(f"  - {t['tag']}: {t.get('rationale', '')[:80]}")

        if dry_run:
            log("[orchestrator] Dry-run: skipping AF3 execution.")
            continue

        # Execute tasks in parallel (one GPU per task)
        results: list[dict] = []

        def _run_one(t: dict) -> tuple[str, dict]:
            return t["tag"], run_task(t)

        with ThreadPoolExecutor(max_workers=len(gpus)) as ex:
            futures = {ex.submit(_run_one, t): t["tag"] for t in tasks}
            for fut in as_completed(futures):
                tag = futures[fut]
                try:
                    _, result = fut.result()
                    results.append(result)
                    s = result.get("summary", {})
                    log(
                        f"[orchestrator] ✓ {tag}: "
                        f"n_valid={s.get('n_valid')}/{s.get('n_total')}  "
                        f"representative={s.get('representative_sample')}  "
                        f"rank={s.get('representative_rank_score')}  "
                        f"crit={s.get('representative_crit_score')}  "
                        f"epitope_recall={s.get('representative_epitope_recall')}  "
                        f"com_dist={s.get('com_dist_best')}  "
                        f"approach_angle={s.get('approach_angle_best')}°  "
                        f"signed_depth={s.get('signed_depth_best')}Å"
                    )
                except Exception as e:
                    log(f"[orchestrator] ✗ ERROR in task {tag}: {e}")

        if os.environ.get("AGENT_STRICT_AF3") == "1" and len(results) != len(tasks):
            raise RuntimeError(
                f"Round {round_num} incomplete: {len(results)}/{len(tasks)} tasks; "
                "not advancing the search or checkpoint"
            )

        # Update Pareto state (candidate-level) + structure pool (structure-level)
        for r in results:
            rec = CandidateRecord.from_result(r, round_num)
            state.update(rec)
            structs = r.get("structures", [])
            for s in structs:
                s.round_num = round_num
            if structs:
                state.add_structures(structs)

        # Candidate Pareto coordinates must come from one persisted real
        # structure, never from independently aggregated per-metric maxima.
        state.refresh_candidate_representatives()
        state._recompute_pareto()
        state._recompute_best()

        # Update experience (safe fallback if propose call missed it)
        state.experience = update_experience(
            state, results, round_num, runs_dir, usage
        )

        # Checkpoint
        state.save(state_path)
        _print_round_summary(log, round_num, results, state)
        hv = state.structure_hypervolume()
        log(f"[orchestrator] Structure pool: {len(state.structures)} valid structures  "
            f"front_size={len(state.structure_pareto_front())}  HV={hv:.6f}")

    log(f"\n[orchestrator] All {n_rounds} rounds complete.")
    log(f"[orchestrator] Token usage: {usage}")

    # Final report
    if not dry_run:
        log("[orchestrator] Generating final report...")
        try:
            report = generate_final_report(state, case, runs_dir, usage)
            report_path = runs_dir / "final_report.md"
            report_path.write_text(report, encoding="utf-8")
            log(f"[orchestrator] Final report → {report_path}")
        except Exception as e:
            log(f"[orchestrator] Report generation failed: {e}")

    log.close()
    return state


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="structllm_v2: GEPA-style Pareto optimization of AF3 epitope-guidance params"
    )
    parser.add_argument("--case",           required=True,
                        help="Path to case.json or case directory")
    parser.add_argument("--rounds",          type=int,  default=5,
                        help="Target total number of optimization rounds")
    parser.add_argument("--agent-seeds",    type=int,  default=2,
                        help="Number of AF3 seeds per agent optimization task (default 2)")
    parser.add_argument("--vanilla-seeds",  type=int,  default=6,
                        help="Number of AF3 seeds for vanilla baseline (default 6)")
    parser.add_argument("--gpu",            type=int,  nargs="+", default=[1],
                        help="GPU device ID(s); multiple = parallel tasks (e.g. --gpu 0 1 2)")
    parser.add_argument("--runs-dir",       type=str,  default=None,
                        help="Output directory (default: runs/<case_id>)")
    parser.add_argument("--steps",          type=int,  default=200,
                        help="num_diffusion_steps for AF3")
    parser.add_argument("--n-optimization", type=int,  default=3,
                        help="Number of exploitation (optimization) tasks per round (default 3)")
    parser.add_argument("--n-exploration",  type=int,  default=2,
                        help="Number of exploration tasks per round (default 2)")
    parser.add_argument(
        "--explore-first-percent", type=float, default=0.0,
        help=("Front-loaded exploration percentage: early rounds use 4 exploration + "
              "1 exploitation, remaining rounds use 1 exploration + 4 exploitation; "
              "0 keeps the static --n-* task mix"),
    )
    parser.add_argument("--agent-samples",  type=int,  default=1,
                        help="num_diffusion_samples per seed for agent optimization tasks (default 1)")
    parser.add_argument(
        "--normal-mode",
        choices=NORMAL_MODES,
        default="pca",
        help="Run-level force-normal definition (default: pca)",
    )
    parser.add_argument(
        "--evidence-profile",
        choices=EVIDENCE_PROFILES,
        default="ground_truth",
        help="LLM evidence semantics (default: ground_truth)",
    )
    parser.add_argument("--vanilla-samples", type=int, default=5,
                        help="num_diffusion_samples per seed for vanilla baseline (default 5)")
    parser.add_argument("--dry-run",        action="store_true",
                        help="Run meta-reviewer only; skip AF3 execution")
    parser.add_argument("--skip-baseline",  action="store_true",
                        help="Skip round-0 baseline evaluation")
    parser.add_argument("--resume",         action="store_true",
                        help="Resume from existing state.json in runs-dir")
    parser.add_argument("--structures-per-round", type=int,
                        help="Total structures per round, split evenly across seeds and proposals")
    parser.add_argument("--run-config", type=Path,
                        help="JSON file with paper sampling settings")
    parser.add_argument("--strict-af3", action="store_true",
                        help="Fail the round if any predicted sample is missing")
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--run-config", type=Path)
    config_args, _ = config_parser.parse_known_args()
    if config_args.run_config:
        try:
            config = json.loads(config_args.run_config.read_text())
            int_keys = {"rounds", "agent_seeds", "agent_samples", "n_optimization", "n_exploration", "steps"}
            bool_keys = {"skip_baseline", "strict_af3"}
            if not isinstance(config, dict) or (
                set(config) - int_keys - bool_keys - {"normal_mode", "evidence_profile"}
            ):
                raise ValueError("Unknown key or invalid JSON object in run config")
            if any(type(config[k]) is not int for k in int_keys & config.keys()):
                raise ValueError("Sampling settings in run config must be integers")
            if any(type(config[k]) is not bool for k in bool_keys & config.keys()):
                raise ValueError("skip_baseline and strict_af3 must be booleans")
            if config.get("normal_mode", "pca") not in NORMAL_MODES:
                raise ValueError("Invalid normal_mode in run config")
            if config.get("evidence_profile", "ground_truth") not in EVIDENCE_PROFILES:
                raise ValueError("Invalid evidence_profile in run config")
            parser.set_defaults(**config)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    args = parser.parse_args()
    if args.strict_af3:
        os.environ["AGENT_STRICT_AF3"] = "1"

    if args.rounds < 1:
        parser.error("--rounds must be at least 1")
    if args.agent_seeds < 1 or args.agent_samples < 1:
        parser.error("--agent-seeds and --agent-samples must be at least 1")
    if args.structures_per_round is not None:
        settings, remainder = divmod(args.structures_per_round, args.agent_seeds * args.agent_samples)
        if settings < 1 or remainder:
            parser.error("--structures-per-round must be a positive multiple of seeds × samples per setting")
        if args.explore_first_percent:
            parser.error("--structures-per-round requires a constant task split")
        args.n_optimization = (settings + 1) // 2
        args.n_exploration = settings // 2
    if args.n_optimization < 0 or args.n_exploration < 0:
        parser.error("--n-optimization and --n-exploration must be non-negative")
    if args.n_optimization + args.n_exploration < 1:
        parser.error("at least one optimization or exploration task is required")

    try:
        case = load_case(args.case)
        input_path, af3_input = read_af3_input(case)
        validate_af3_chain_mapping(case, af3_input, input_path)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))

    if args.runs_dir:
        runs_dir = Path(args.runs_dir)
    else:
        runs_dir = ROOT / "runs" / case.case_id

    try:
        run_input = _run_input(case, af3_input)
        state_path = runs_dir / "state.json"
        if args.resume and state_path.is_file():
            _validate_resume_input(state_path, case.case_id, run_input)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    if not args.dry_run and (case.rg is None or case.epi_sasa is None):
        case_path = Path(args.case)
        if case_path.is_dir():
            case_path = case_path / "case.json"
        try:
            init_case(case, runs_dir / "preparation", gpu=args.gpu[0], case_json_path=case_path,
                      seeds=(1, 2), num_diffusion_samples=5)
            case = load_case(case_path)
        except (OSError, RuntimeError, ValueError) as exc:
            parser.exit(1, f"Case preparation failed: {exc}\n")

    agent_seeds   = _make_seeds(args.agent_seeds)
    vanilla_seeds = _make_seeds(args.vanilla_seeds)
    gpus  = args.gpu

    final_state = run(
        case=case,
        n_rounds=args.rounds,
        agent_seeds=agent_seeds,
        vanilla_seeds=vanilla_seeds,
        gpus=gpus,
        runs_dir=runs_dir,
        steps=args.steps,
        agent_samples=args.agent_samples,
        vanilla_samples=args.vanilla_samples,
        dry_run=args.dry_run,
        skip_baseline=args.skip_baseline,
        resume=args.resume,
        n_optimization=args.n_optimization,
        n_exploration=args.n_exploration,
        explore_first_percent=args.explore_first_percent,
        normal_mode=args.normal_mode,
        evidence_profile=args.evidence_profile,
        run_input=run_input,
    )

    print(f"\nDone. Final state:\n{final_state.round_table()}")
