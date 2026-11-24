"""
af3_epitope/runner.py — Run AF3 with comwell_hs epitope guidance.

Library usage:
    from af3_epitope.runner import run_guided_af3
    out_dir, rc = run_guided_af3(case, params, seeds=[1,2,3],
                                  output_dir=Path("/tmp/run"),
                                  num_diffusion_steps=200, gpu=1)

CLI usage (manual parameter testing):
    python -m af3_epitope.runner \\
        --case /path/to/case.json \\
        --eta 20 --d_approach 10 --whs 10 --margin 0 \\
        --rclash 2.5 --wclash 50 --clash_tmin 20 \\
        --steps 200 --seeds 1,2,3 --output_dir /tmp/test --gpu 1

    # Vanilla AF3 (no guidance):
    python -m af3_epitope.runner --case /path/to/case.json --vanilla \\
        --steps 200 --seeds 1 --output_dir /tmp/vanilla --gpu 1
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

# Allow running as script from repo root
sys.path.insert(0, str(Path(__file__).parent.parent))

from af3_epitope.params import ForceParams, VANILLA, NORMAL_MODES, validate_normal_mode
from cases.schema import CaseConfig, load_case, read_af3_input, validate_af3_chain_mapping


def _asym_to_chain(asym_id: int) -> str:
    """Convert 1-based asym_id to chain letter (1→A, 2→B, ...)."""
    return chr(64 + asym_id)


def _case_default_d0(case: CaseConfig) -> float:
    """Return the benchmark default while allowing explicit params to override it."""
    return float(case.rg) if case.is_cyclic and case.rg is not None else 5.0


def table_s3_parameters(case: CaseConfig) -> tuple[str, ForceParams]:
    """Resolve the fixed protocol from Supplementary Table S3."""
    if case.epi_sasa is None or (case.is_cyclic and case.rg is None):
        raise ValueError("Table S3 requires prepared site SASA and cyclic-peptide Rg")
    low_sasa = case.epi_sasa < 40.0
    topology = "cyclic" if case.is_cyclic else "linear"
    branch = f"{topology}_{'low_sasa' if low_sasa else 'exposed'}"
    buried_cyclic = case.is_cyclic and low_sasa
    return branch, ForceParams(
        eta=25.0 if case.is_cyclic else 20.0,
        d0=case.rg if case.is_cyclic else 5.0,
        d_approach=0.0 if buried_cyclic else (15.0 if case.is_cyclic else 10.0),
        whs=0.0 if buried_cyclic else 10.0,
        margin=-5.0 if low_sasa else 0.0,
        tmin=3.0, rclash=2.5, wclash=50.0 if case.is_cyclic else 80.0, clash_tmin=40.0,
    )


def run_guided_af3(
    case: CaseConfig,
    params: ForceParams,
    seeds: list[int],
    output_dir: Path,
    num_diffusion_steps: int = 200,
    num_diffusion_samples: int = 5,
    gpu: int = 1,
    normal_mode: str = "pca",
) -> tuple[Path, int]:
    """Run AF3 with epitope guidance for a given set of seeds.

    Args:
        case:                   case configuration
        params:                 force function parameters
        seeds:                  list of random seeds (one AF3 run per seed)
        output_dir:             directory to write AF3 outputs into
        num_diffusion_steps:    denoising trajectory length
        num_diffusion_samples:  number of samples per seed (default 5)
        gpu:                    CUDA device index

    Returns:
        (output_dir, returncode)
    """
    params.validate()
    validate_normal_mode(normal_mode)
    af3_json_path, d = read_af3_input(case)
    validate_af3_chain_mapping(case, d, af3_json_path, require_site=params.eta != 0)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    d["modelSeeds"] = seeds

    tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w")
    json.dump(d, tmp)
    tmp.close()

    # Build environment
    # Format: "asym_id:resid,asym_id:resid,..."
    epi_res = ",".join(f"{r[0]}:{r[1]}" for r in case.epitope_residues)
    env = os.environ.copy()
    env.pop('LD_LIBRARY_PATH', None)
    # Match the benchmark defaults while keeping explicit agent proposals free:
    # cyclic peptides use their measured Rg; linear peptides use 5 A.
    default_d0 = _case_default_d0(case)
    env.update(params.to_env_dict(default_d0=default_d0, normal_mode=normal_mode))
    env.update({
        "AF3_EPITOPE_RESIDUES":   epi_res,
        "AF3_EPITOPE_PEP_CHAIN":  str(case.pep_asym_id),
        "AF3_EPITOPE_EPI_CHAIN":  ",".join(str(x) for x in case.epi_asym_ids),
        "AF3_EPITOPE_REC_CHAINS": ",".join(str(x) for x in case.rec_chains),
        "CUDA_VISIBLE_DEVICES":   str(gpu),
    })

    af3_env = os.environ.get("AF3_ENV", case.af3_env)
    af3_path = os.environ.get("AF3_PATH", case.af3_path)
    cmd = [
        "conda", "run", "-n", af3_env, "--no-capture-output",
        "python", str(af3_path), f"--json_path={tmp.name}",
        f"--output_dir={output_dir}", "--run_data_pipeline=False",
        "--run_inference=True", f"--num_diffusion_steps={num_diffusion_steps}",
        f"--num_diffusion_samples={num_diffusion_samples}",
    ]
    print(
        f"[run_guided_af3] eta={params.eta} d_approach={params.d_approach} "
        f"whs={params.whs} rclash={params.rclash} wclash={params.wclash} "
        f"clash_tmin={params.clash_tmin} steps={num_diffusion_steps} "
        f"samples={num_diffusion_samples} n_seeds={len(seeds)} "
        f"normal_mode={normal_mode} rg={case.rg}"
    )

    try:
        result = subprocess.run(cmd, env=env)
    finally:
        os.unlink(tmp.name)

    if result.returncode != 0:
        print(f"[run_guided_af3] WARNING: AF3 exited with code {result.returncode}")

    return output_dir, result.returncode


def run_vanilla_complex(
    case: CaseConfig,
    output_dir: Path,
    gpu: int = 1,
    num_diffusion_steps: int = 200,
    *,
    seeds: tuple[int, ...] = (1, 2, 3),
    num_diffusion_samples: int = 5,
) -> tuple[Path, int]:
    """Run unguided AF3 on the complex to prepare the reference features."""
    return run_guided_af3(
        case, VANILLA, seeds=list(seeds), output_dir=output_dir,
        num_diffusion_steps=num_diffusion_steps,
        num_diffusion_samples=num_diffusion_samples,
        gpu=gpu,
    )


def _compute_epi_sasa(cif_path: str, rec_chain_ids: set[str],
                      epi_residues_by_chain: dict[str, set[int]]) -> float:
    """Mean SASA (Å²) of epitope residues on the isolated receptor structure."""
    from Bio.PDB import MMCIFParser
    from Bio.PDB.SASA import ShrakeRupley
    import numpy as np

    parser = MMCIFParser(QUIET=True)
    struct = parser.get_structure("s", cif_path)
    model = struct[0]

    for cid in [c.id for c in model if c.id not in rec_chain_ids]:
        model.detach_child(cid)

    ShrakeRupley().compute(struct, level="R")

    vals = []
    for chain in model:
        if chain.id not in epi_residues_by_chain:
            continue
        for res in chain:
            if res.id[1] in epi_residues_by_chain[chain.id]:
                vals.append(res.sasa)
    if len(vals) != sum(len(residues) for residues in epi_residues_by_chain.values()):
        raise ValueError(f"Vanilla AF3 reference is missing supplied-site residues: {cif_path}")
    return float(np.mean(vals))


def init_case(
    case: CaseConfig,
    init_output_dir: Path,
    gpu: int = 1,
    case_json_path: Path | None = None,
    *,
    seeds: tuple[int, ...] = (1, 2, 3),
    num_diffusion_steps: int = 200,
    num_diffusion_samples: int = 5,
) -> CaseConfig:
    """Write peptide Rg and receptor-site SASA from the highest-ranked vanilla AF3 model."""
    from scoring.metrics import compute_rg

    init_output_dir = Path(init_output_dir)
    init_output_dir.mkdir(parents=True, exist_ok=True)
    # Each attempt gets a fresh directory so a failed run cannot reuse stale output.
    attempt = Path(tempfile.mkdtemp(prefix="init-", dir=init_output_dir))
    out_dir, rc = run_vanilla_complex(
        case, attempt, gpu=gpu, seeds=seeds,
        num_diffusion_steps=num_diffusion_steps,
        num_diffusion_samples=num_diffusion_samples,
    )
    if rc != 0:
        raise RuntimeError(f"Vanilla AF3 initialization failed with exit code {rc}: {out_dir}")

    # AF3 v3.0.3 writes its highest-ranked model next to the ranking table,
    # outside the individual seed/sample directories.
    rankings = list(out_dir.rglob("*_ranking_scores.csv"))
    if len(rankings) != 1:
        raise RuntimeError(f"Expected one AF3 ranking table, found {len(rankings)} in {out_dir}")
    ranking = rankings[0]
    cif = ranking.with_name(f"{ranking.name.removesuffix('_ranking_scores.csv')}_model.cif")
    if not cif.is_file() or not cif.stat().st_size:
        raise RuntimeError(f"AF3 initialization did not produce a Top-1 model: {cif}")

    pep_chain = chr(64 + case.pep_asym_id)
    rec_chain_ids = {chr(64 + i) for i in case.rec_chains}

    rg = compute_rg(str(cif), pep_chain)

    # Build epitope lookup: chain letter → set of resids
    epi_by_chain: dict[str, set[int]] = {}
    for asym_id, resid in case.epitope_residues:
        ch = chr(64 + asym_id)
        epi_by_chain.setdefault(ch, set()).add(resid)
    epi_sasa = _compute_epi_sasa(str(cif), rec_chain_ids, epi_by_chain)

    default_d0 = rg if case.is_cyclic else 5.0
    print(f"[init_case] Rg = {rg:.2f} A  ->  default d0 = {default_d0:.2f} A")
    print(
        f"[init_case] mean epitope SASA = {epi_sasa:.1f} Å²  "
        f"({'pocket' if epi_sasa < 40 else 'surface'} binder)"
    )

    updated = dataclasses.replace(case, rg=rg, epi_sasa=epi_sasa)

    if case_json_path is not None:
        p = Path(case_json_path)
        raw = json.loads(p.read_text())
        raw.update(rg=round(rg, 4), epi_sasa=round(epi_sasa, 2))
        handle = tempfile.NamedTemporaryFile(dir=p.parent, mode="w", encoding="utf-8", delete=False)
        temp_case_path = Path(handle.name)
        try:
            with handle:
                json.dump(raw, handle, indent=2, ensure_ascii=False)
                handle.write("\n")
            temp_case_path.chmod(p.stat().st_mode & 0o777)
            temp_case_path.replace(p)
        finally:
            temp_case_path.unlink(missing_ok=True)
        print(f"[init_case] Wrote rg={rg:.4f}, epi_sasa={epi_sasa:.2f} → {p}")

    return updated


# ── CLI entry point ────────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run AF3 with epitope guidance (standalone test entry point)"
    )
    p.add_argument("--case", required=True, help="Path to case JSON")
    p.add_argument("--output_dir", required=True, help="Output directory")
    p.add_argument("--seeds", default="1",
                   help="Comma-separated seed list, e.g. '1,2,3' (default: 1)")
    p.add_argument("--steps", type=int, default=200, help="num_diffusion_steps (default: 200)")
    p.add_argument("--samples", type=int, default=5,
                   help="num_diffusion_samples per seed (default: 5)")
    p.add_argument("--gpu", type=int, default=1, help="CUDA device index (default: 1)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--vanilla", action="store_true",
                      help="Run vanilla AF3 with no guidance forces")
    mode.add_argument("--prepare-only", action="store_true",
                      help="Fill missing Rg and site SASA in case.json, then exit")
    mode.add_argument("--protocol", choices=["table-s3"],
                      help="Use the fixed paper protocol and sampling budget")
    p.add_argument("--pocket", action="store_true",
                   help="Pocket-binder mode: whs=0, d_approach=0, margin=-5 "
                        "(applies when case.epi_sasa < 40 Å²)")
    # Force parameters
    p.add_argument("--eta",        type=float, default=20.0)
    p.add_argument("--d_approach", type=float, default=10.0)
    p.add_argument("--whs",        type=float, default=10.0)
    p.add_argument("--margin",     type=float, default=0.0)
    p.add_argument("--rclash",     type=float, default=2.5)
    p.add_argument("--wclash",     type=float, default=50.0)
    p.add_argument("--clash_tmin", type=float, default=20.0)
    p.add_argument("--tmin",       type=float, default=1.0,
                   help="noise level below which epitope pull force turns OFF (bias_tmin, default 1.0)")
    p.add_argument("--d0",         type=float, default=None,
                   help="Dead zone radius (A); omit for cyclic=Rg, linear=5 A")
    p.add_argument(
        "--normal-mode",
        choices=NORMAL_MODES,
        default="pca",
        help="Run-level force-normal definition (default: pca)",
    )
    return p


if __name__ == "__main__":
    parser = _build_parser()
    args = parser.parse_args()
    if args.protocol:
        args.seeds, args.samples, args.steps, args.normal_mode = "1,2", 5, 200, "pca"

    try:
        case = load_case(args.case)
        input_path, af3_input = read_af3_input(case)
        require_site = args.prepare_only or bool(args.protocol) or (not args.vanilla and args.eta != 0)
        validate_af3_chain_mapping(case, af3_input, input_path, require_site=require_site)
        seeds = [int(s.strip()) for s in args.seeds.split(",")]
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))

    output_dir = Path(args.output_dir)
    case_path = Path(args.case)
    case_json_path = case_path / "case.json" if case_path.is_dir() else case_path
    if (case.rg is None or case.epi_sasa is None) and case.epitope_residues:
        print("[runner] Rg or SASA missing. Preparing the case with vanilla AF3.")
        init_settings = {}
        if args.prepare_only or args.protocol:
            init_settings = {
                "seeds": tuple(seeds),
                "num_diffusion_steps": args.steps,
                "num_diffusion_samples": args.samples,
            }
        try:
            case = init_case(case, output_dir / "vanilla", gpu=args.gpu,
                             case_json_path=case_json_path, **init_settings)
        except (OSError, RuntimeError, ValueError) as exc:
            parser.exit(1, f"[runner] Case preparation failed: {exc}\n")
    elif case.rg is not None and case.epi_sasa is not None:
        print(f"[runner] Reusing case values: Rg={case.rg:.2f} Å, SASA={case.epi_sasa:.1f} Å².")

    if args.prepare_only:
        sys.exit(0)

    if args.protocol:
        branch, params = table_s3_parameters(case)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "fixed_protocol.json").write_text(json.dumps({
            "protocol": args.protocol, "branch": branch,
            "settings": dataclasses.asdict(params), "seeds": seeds,
            "samples_per_seed": args.samples, "diffusion_steps": args.steps,
            "normal_mode": args.normal_mode,
        }, indent=2) + "\n")
        print(f"[runner] Applying Table S3 branch: {branch}")
    elif args.vanilla:
        params = VANILLA
    else:
        # pocket mode: only when --pocket flag is set AND epi_sasa < 40
        is_pocket = False
        if args.pocket:
            if case.epi_sasa is not None and case.epi_sasa < 40.0:
                is_pocket = True
                print(f"[runner] pocket-binder mode (epi_sasa={case.epi_sasa:.1f} Å² < 40): "
                      f"whs=0, d_approach=0, margin=-5")
            else:
                sasa_str = f"{case.epi_sasa:.1f} Å²" if case.epi_sasa is not None else "unknown"
                print(f"[runner] --pocket flag set but epi_sasa={sasa_str} >= 40 (or unknown), "
                      f"using CLI params as-is")
        params = ForceParams(
            eta=args.eta,
            d_approach=0.0    if is_pocket else args.d_approach,
            whs=0.0           if is_pocket else args.whs,
            margin=-5.0       if is_pocket else args.margin,
            rclash=args.rclash,
            wclash=args.wclash,
            clash_tmin=args.clash_tmin,
            tmin=args.tmin,
            d0=args.d0,
        )

    out_dir, rc = run_guided_af3(
        case, params, seeds,
        output_dir=Path(args.output_dir),
        num_diffusion_steps=args.steps,
        num_diffusion_samples=args.samples,
        gpu=args.gpu,
        normal_mode=args.normal_mode,
    )
    print(f"[done] output_dir={out_dir}  returncode={rc}")
    sys.exit(rc)
