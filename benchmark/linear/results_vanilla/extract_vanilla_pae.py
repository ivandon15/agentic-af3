"""
extract_vanilla_pae.py
Extract pae_inter (min off-diagonal chain_pair_pae_min) from vanilla
summary_confidences.json for seed 1-3 samples.

Output: results_vanilla/vanilla_pae.csv  (case_id, sample, pae_inter)
"""

import json
from pathlib import Path
import pandas as pd

VANILLA_DIR = Path("/data/kelsey/code/agent/structllm_v2/benchmark/linear/pure_af3_epi/output")
RES_DIR     = Path("/data/kelsey/code/agent/structllm_v2/benchmark/linear/results_vanilla")
MAX_SEED    = 3

rows = []
for case_dir in sorted(VANILLA_DIR.iterdir()):
    if not case_dir.is_dir():
        continue
    case_id = case_dir.name
    inner_dirs = [d for d in case_dir.iterdir() if d.is_dir() and d.name != "logs"]
    if not inner_dirs:
        continue
    inner = inner_dirs[0]
    for sd in sorted(inner.iterdir()):
        if not sd.is_dir() or not sd.name.startswith("seed-"):
            continue
        seed_num = int(sd.name.split("_")[0].replace("seed-", ""))
        if seed_num > MAX_SEED:
            continue
        conf_path = sd / "summary_confidences.json"
        if not conf_path.exists():
            continue
        try:
            d = json.loads(conf_path.read_text())
            cpm = d.get("chain_pair_pae_min", [])
            # off-diagonal minimum
            vals = []
            for i, row_vals in enumerate(cpm):
                for j, v in enumerate(row_vals):
                    if i != j and v is not None:
                        vals.append(float(v))
            pae_inter = min(vals) if vals else float("nan")
            rows.append({"case_id": case_id, "sample": sd.name, "pae_inter": pae_inter})
        except Exception:
            rows.append({"case_id": case_id, "sample": sd.name, "pae_inter": float("nan")})

df = pd.DataFrame(rows)
out = RES_DIR / "vanilla_pae.csv"
df.to_csv(out, index=False)
print(f"Saved {len(df)} rows → {out}")
print(df["pae_inter"].describe())
