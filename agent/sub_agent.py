"""
agent/sub_agent.py — Execute one structllm_v2 optimization task.

Called by orchestrator with a task dict:
{
  "tag":        "eta25_d12",
  "params":     {"eta": 25.0, "d_approach": 12.0, ...},   # ForceParams fields
  "output_dir": "runs/7wmc/round1/eta25_d12",
  "case":       <CaseConfig>,
  "seeds":      [1, 2, ..., 20],
  "gpu":        1,
  "steps":      200   # optional, default 200
}

The original af3_epitope and scoring modules are NOT modified — this is a
pure wrapper that calls run_guided_af3() then eval_ensemble()/summarize().
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from af3_epitope.params import ForceParams
from af3_epitope.runner import run_guided_af3
from scoring.eval import eval_ensemble, summarize

# Mapping from env-var style keys (used in case.baseline["params"]) to ForceParams fields
_ENV_TO_FIELD: dict[str, str] = {
    "AF3_EPITOPE_ETA":        "eta",
    "AF3_EPITOPE_D_APPROACH": "d_approach",
    "AF3_EPITOPE_D0":         "d0",
    "AF3_EPITOPE_TMIN":       "tmin",
    "AF3_EPITOPE_WHS":        "whs",
    "AF3_EPITOPE_MARGIN":     "margin",
    "AF3_EPITOPE_RCLASH":     "rclash",
    "AF3_EPITOPE_WCLASH":     "wclash",
    "AF3_EPITOPE_CLASH_TMIN": "clash_tmin",
}


def _normalize_params(params_d: dict) -> dict:
    """Accept either ForceParams field names or AF3_EPITOPE_* env-var names.

    case.baseline["params"] stores AF3_EPITOPE_* keys; meta_reviewer proposals
    use ForceParams field names. Both formats are accepted here.
    Non-ForceParams keys (e.g. num_diffusion_steps) are silently dropped.
    """
    out: dict = {}
    for k, v in params_d.items():
        field = _ENV_TO_FIELD.get(k, k)   # translate if needed, else keep as-is
        from dataclasses import fields as _fields
        _force_fields = {f.name for f in _fields(ForceParams)}
        if field in _force_fields:
            out[field] = v
    return out


def run_task(task: dict) -> dict:
    """
    Run AF3 with the given ForceParams and evaluate the output ensemble.

    Args:
        task: dict with keys tag, params, output_dir, case, seeds, gpu, steps (opt)

    Returns:
        result dict with keys: tag, params, summary, output_dir, elapsed, rc
        Also writes:
          <output_dir>/eval.csv    — per-structure metrics DataFrame
          <output_dir>/result.json — this result dict
    """
    tag        = task["tag"]
    params_d   = task["params"]
    output_dir = Path(task["output_dir"])
    case       = task["case"]
    seeds      = task["seeds"]
    gpu        = task.get("gpu", 1)
    steps      = task.get("steps", 200)
    samples    = task.get("samples", 5)
    normal_mode = task.get("normal_mode", "pca")

    print(f"\n[sub_agent] ── Task: {tag} ──")
    print(f"[sub_agent] params: {json.dumps(params_d, indent=2)}")
    print(f"[sub_agent] seeds={len(seeds)}  samples={samples}  gpu={gpu}  steps={steps}")

    t0 = datetime.now()

    # Step 1: build ForceParams and run AF3
    params = ForceParams(**_normalize_params(params_d))
    predictor = run_guided_af3
    if os.environ.get("AGENT_STRICT_AF3") == "1":
        from agent.prediction_integrity import run_complete_af3
        predictor = run_complete_af3
    out_dir, rc = predictor(
        case, params, seeds, output_dir,
        num_diffusion_steps=steps,
        num_diffusion_samples=samples,
        gpu=gpu,
        normal_mode=normal_mode,
    )
    if rc != 0:
        print(f"[sub_agent] WARNING: AF3 returned exit code {rc}")

    # Step 2: evaluate the ensemble
    df = eval_ensemble(out_dir, case, normal_mode=normal_mode)
    if os.environ.get("AGENT_STRICT_AF3") == "1" and len(df) != len(seeds) * samples:
        raise RuntimeError(f"Incomplete AF3 evaluation for {tag}: {len(df)} rows")
    stats = summarize(df, use_crit_score=bool(case.sar_weights))

    elapsed = round((datetime.now() - t0).total_seconds(), 1)

    # Build StructureRecord list from valid structures (in-memory only — not serialised)
    from agent.state import StructureRecord
    valid_rows = df[df["filter_pass"] == True].copy() if "filter_pass" in df.columns else pd.DataFrame()
    structure_records = []
    for _, row in valid_rows.iterrows():
        clash_v = row.get("clash_atom_frac", 0.0)
        if pd.isna(clash_v):
            clash_v = 0.0
        structure_records.append(StructureRecord(
            sample=str(row.get("sample", "")),
            tag=tag,
            round_num=0,          # stamped with correct round_num by orchestrator
            params=params_d,
            rank_score=0.0 if pd.isna(row.get("rank_score")) else float(row.get("rank_score")),
            crit_score=0.0 if pd.isna(row.get("crit_score")) else float(row.get("crit_score")),
            epitope_recall=0.0 if pd.isna(row.get("epitope_recall")) else float(row.get("epitope_recall")),
            clash_low=1.0 - float(clash_v),
        ))

    result = {
        "tag":        tag,
        "params":     params_d,
        "summary":    stats,
        "output_dir": str(out_dir),
        "elapsed":    elapsed,
        "rc":         rc,
        "normal_mode": normal_mode,
    }
    # in-memory only — StructureRecord objects are not JSON-serialisable
    result["structures"] = structure_records

    # Persist artefacts (JSON-safe copy only — exclude structures)
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / "eval.csv", index=False)
    json_safe = {k: v for k, v in result.items() if k != "structures"}
    (output_dir / "result.json").write_text(
        json.dumps(json_safe, indent=2, default=str)
    )

    print(
        f"[sub_agent] done  n_valid={stats.get('n_valid')}/{stats.get('n_total')}  "
        f"representative={stats.get('representative_sample')}  "
        f"rank={stats.get('representative_rank_score')}  "
        f"crit={stats.get('representative_crit_score')}  "
        f"elapsed={elapsed}s"
    )
    return result


if __name__ == "__main__":
    import argparse
    from cases.schema import load_case

    parser = argparse.ArgumentParser(description="Run a single structllm_v2 task")
    parser.add_argument("--task-file", required=True,
                        help="JSON file with task dict (case field should be a path string)")
    args = parser.parse_args()

    raw = json.loads(Path(args.task_file).read_text())
    # Allow case to be either a pre-loaded dict or a path to case.json
    if isinstance(raw.get("case"), str):
        raw["case"] = load_case(raw["case"])

    result = run_task(raw)
    print(json.dumps(result, indent=2, default=str))
