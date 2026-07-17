"""
agent/orchestrator.py — GEPA-style Pareto optimization loop for structllm_v2.

Key difference from structllm v1:
  - Tracks a 4-objective Pareto frontier (rank_best, n_valid, crit_score_best, pocket_coverage_best)
  - Meta-reviewer sees all Pareto-front candidates, not just the single best
  - State is checkpointed as JSON after every round (resume-safe)
  - Multi-GPU parallel execution via ThreadPoolExecutor

Usage:
    python agent/orchestrator.py \\
        --case cases/7wmc/case.json \\
        --rounds 8 \\
        --seeds 20 \\
        --gpu 0 1 2 \\
        --runs-dir runs/7wmc_gepa_v1

    # Skip baseline (already run):
    python agent/orchestrator.py --case cases/7wmc --rounds 5 --gpu 0 --skip-baseline

    # Dry-run (LLM only, no AF3):
    python agent/orchestrator.py --case cases/7wmc --rounds 2 --gpu 0 --dry-run
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from agent.llm_client import make_client, default_model, TokenUsage
from agent.meta_reviewer import propose_tasks, update_experience
from agent.state import CandidateRecord, OptState
from agent.sub_agent import run_task, _normalize_params
from cases.schema import CaseConfig, load_case
from af3_epitope.params import VANILLA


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
            f"rank_best={s.get('rank_best')}  "
            f"crit_best={s.get('crit_score_best')}  "
            f"pocket_cov={s.get('pocket_coverage_best')}  "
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
            f"rank={c.rank_best:.4f}  n_valid={c.n_valid}  "
            f"crit={c.crit_score_best:.3f}  pocket_cov={c.pocket_coverage_best:.3f}  "
            f"clash_low={c.clash_low_best:.3f}"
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
           f"rank_best={best.rank_best:.4f}  n_valid={best.n_valid}  "
           f"crit_best={best.crit_score_best:.3f}  "
           f"pocket_coverage_best={best.pocket_coverage_best:.3f}  "
           f"clash_low_best={best.clash_low_best:.3f}\n" if best else "")
        + f"\n## Accumulated experience:\n{experience}\n\n"
        "Write a concise experiment report with sections:\n"
        "1. Executive Summary (3-5 sentences)\n"
        "2. Key Findings (bullets with specific numbers)\n"
        "3. Best Parameter Configuration (the params to use for future runs)\n"
        "4. Limitations & Next Steps\n"
    )

    from agent.llm_client import run_loop
    text = run_loop(
        client=client, model=model, system=system, tools=[],
        messages=[{"role": "user", "content": user}],
        on_tool_call=lambda n, i: "{}",
        max_tokens=4096, usage=usage,
    )
    return f"# structllm_v2 Experiment Report — {case.case_id}\n\n{text}\n\n{state.round_table()}"


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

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
    n_optimization: int = 4,
    n_exploration: int = 1,
) -> OptState:
    runs_dir.mkdir(parents=True, exist_ok=True)
    log = _Logger(runs_dir / "orchestrator.log")
    usage = TokenUsage()

    log(f"\n{'='*60}")
    log(f"[orchestrator] structllm_v2 GEPA optimization")
    log(f"[orchestrator] case={case.case_id}  rounds={n_rounds}")
    log(f"[orchestrator] agent_seeds={len(agent_seeds)}×{agent_samples}  vanilla_seeds={len(vanilla_seeds)}×{vanilla_samples}")
    log(f"[orchestrator] gpus={gpus}  steps={steps}  dry_run={dry_run}  "
        f"n_optimization={n_optimization}  n_exploration={n_exploration}")
    log(f"{'='*60}\n")

    # Load or init state
    state_path = runs_dir / "state.json"
    if resume and state_path.exists():
        state = OptState.load(state_path)
        log(f"[orchestrator] Resumed state: {state.summary_str()}")
        start_round = (max(c.round_num for c in state.candidates) + 1) if state.candidates else 1
    else:
        state = OptState(case_id=case.case_id)
        start_round = 1

        # Round 0: baseline — stored for reference but NOT added to Pareto front
        if not skip_baseline and not dry_run:
            baseline_rec = run_baseline(case, vanilla_seeds, gpus, runs_dir, steps, vanilla_samples, log)
            # Store in candidates list without updating Pareto front
            state.candidates.append(baseline_rec)
            state.save(state_path)
            s = baseline_rec.summary
            log(
                f"[orchestrator] Baseline recorded (reference only, not in Pareto):  "
                f"rank_best={s.get('rank_best')}  n_valid={s.get('n_valid')}/{s.get('n_total')}  "
                f"crit_best={s.get('crit_score_best')}  pocket_cov={s.get('pocket_coverage_best')}  "
                f"com_dist={s.get('com_dist_best')}  "
                f"approach_angle={s.get('approach_angle_best')}°  signed_depth={s.get('signed_depth_best')}Å"
            )

    # Optimization rounds
    for round_num in range(start_round, start_round + n_rounds):
        log(f"\n{'─'*50}")
        log(f"[orchestrator] Round {round_num}/{start_round + n_rounds - 1}  "
            f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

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
            n_optimization=n_optimization,
            n_exploration=n_exploration,
        )
        _assign_output_dirs(tasks, runs_dir, round_num)
        for t in tasks:
            t.setdefault("samples", agent_samples)
            t.setdefault("steps", steps)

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
                        f"rank_best={s.get('rank_best')}  "
                        f"crit_best={s.get('crit_score_best')}  "
                        f"pocket_cov={s.get('pocket_coverage_best')}  "
                        f"com_dist={s.get('com_dist_best')}  "
                        f"approach_angle={s.get('approach_angle_best')}°  "
                        f"signed_depth={s.get('signed_depth_best')}Å"
                    )
                except Exception as e:
                    log(f"[orchestrator] ✗ ERROR in task {tag}: {e}")

        # Update Pareto state (candidate-level) + structure pool (structure-level)
        for r in results:
            rec = CandidateRecord.from_result(r, round_num)
            state.update(rec)
            structs = r.get("structures", [])
            for s in structs:
                s.round_num = round_num
            if structs:
                state.add_structures(structs)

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
                        help="Number of optimization rounds")
    parser.add_argument("--agent-seeds",    type=int,  default=2,
                        help="Number of AF3 seeds per agent optimization task (default 1)")
    parser.add_argument("--vanilla-seeds",  type=int,  default=6,
                        help="Number of AF3 seeds for vanilla baseline (default 3)")
    parser.add_argument("--gpu",            type=int,  nargs="+", default=[1],
                        help="GPU device ID(s); multiple = parallel tasks (e.g. --gpu 0 1 2)")
    parser.add_argument("--runs-dir",       type=str,  default=None,
                        help="Output directory (default: runs/<case_id>)")
    parser.add_argument("--steps",          type=int,  default=200,
                        help="num_diffusion_steps for AF3")
    parser.add_argument("--n-optimization", type=int,  default=4,
                        help="Number of exploitation (optimization) tasks per round (default 4)")
    parser.add_argument("--n-exploration",  type=int,  default=1,
                        help="Number of exploration tasks per round (default 1)")
    parser.add_argument("--agent-samples",  type=int,  default=1,
                        help="num_diffusion_samples per seed for agent optimization tasks (default 1)")
    parser.add_argument("--vanilla-samples", type=int, default=5,
                        help="num_diffusion_samples per seed for vanilla baseline (default 5)")
    parser.add_argument("--dry-run",        action="store_true",
                        help="Run meta-reviewer only; skip AF3 execution")
    parser.add_argument("--skip-baseline",  action="store_true",
                        help="Skip round-0 baseline evaluation")
    parser.add_argument("--resume",         action="store_true",
                        help="Resume from existing state.json in runs-dir")
    args = parser.parse_args()

    case = load_case(args.case)

    if args.runs_dir:
        runs_dir = Path(args.runs_dir)
    else:
        runs_dir = ROOT / "runs" / case.case_id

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
    )

    print(f"\nDone. Final state:\n{final_state.round_table()}")
