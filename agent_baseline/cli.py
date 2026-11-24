"""Single-case command-line interface for Random and NSGA-III."""

from __future__ import annotations

import argparse
from pathlib import Path

from af3_epitope.params import NORMAL_MODES
from cases.schema import load_case

from agent_baseline.runner import run_baseline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Random control or numpy-only NSGA-III for one case"
    )
    parser.add_argument("--algorithm", required=True, choices=("random", "nsga3"))
    parser.add_argument("--case", required=True, help="Path to case.json or case directory")
    parser.add_argument("--runs-dir", required=True, help="Output directory for this case")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--population", type=int, default=8)
    parser.add_argument("--agent-seeds", type=int, default=2)
    parser.add_argument("--agent-samples", type=int, default=1)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--gpu", type=int, nargs="+", default=[0], help="GPU ID(s)")
    parser.add_argument("--search-seed", type=int, default=0)
    parser.add_argument("--normal-mode", choices=NORMAL_MODES, default="pca")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    for name in ("rounds", "population", "agent_seeds", "agent_samples", "steps"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    if not args.gpu or any(gpu < 0 for gpu in args.gpu):
        parser.error("--gpu requires one or more non-negative IDs")
    if len(set(args.gpu)) != len(args.gpu):
        parser.error("--gpu IDs must be unique")
    case = load_case(args.case)
    run_baseline(
        case=case,
        algorithm=args.algorithm,
        rounds=args.rounds,
        population=args.population,
        agent_seeds=args.agent_seeds,
        agent_samples=args.agent_samples,
        steps=args.steps,
        gpus=args.gpu,
        search_seed=args.search_seed,
        normal_mode=args.normal_mode,
        runs_dir=Path(args.runs_dir),
        resume=args.resume,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
