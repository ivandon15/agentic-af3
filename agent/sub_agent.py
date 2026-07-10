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
import sys
from datetime import datetime
from pathlib import Path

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

    print(f"\n[sub_agent] ── Task: {tag} ──")
    print(f"[sub_agent] params: {json.dumps(params_d, indent=2)}")
    print(f"[sub_agent] seeds={len(seeds)}  samples={samples}  gpu={gpu}  steps={steps}")

    t0 = datetime.now()

    # Step 1: build ForceParams and run AF3
    params = ForceParams(**_normalize_params(params_d))
    out_dir, rc = run_guided_af3(case, params, seeds, output_dir,
                                 num_diffusion_steps=steps,
                                 num_diffusion_samples=samples,
                                 gpu=gpu)
    if rc != 0:
        print(f"[sub_agent] WARNING: AF3 returned exit code {rc}")

    # Step 2: evaluate the ensemble
    df = eval_ensemble(out_dir, case)
    stats = summarize(df)

    elapsed = round((datetime.now() - t0).total_seconds(), 1)

    result = {
        "tag":        tag,
        "params":     params_d,
        "summary":    stats,
        "output_dir": str(out_dir),
        "elapsed":    elapsed,
        "rc":         rc,
    }

    # Persist artefacts
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / "eval.csv", index=False)
    (output_dir / "result.json").write_text(
        json.dumps(result, indent=2, default=str)
    )

    print(
        f"[sub_agent] done  n_valid={stats.get('n_valid')}/{stats.get('n_total')}  "
        f"rank_best={stats.get('rank_best')}  "
        f"crit_best={stats.get('crit_score_best')}  "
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
