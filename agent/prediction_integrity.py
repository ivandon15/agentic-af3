"""Opt-in AF3 retries with complete seed/sample validation."""
from __future__ import annotations

import os
from pathlib import Path
import re
import time

from af3_epitope.runner import run_guided_af3


def prediction_complete(output_dir: Path, seeds: list[int], samples: int) -> bool:
    expected = {(seed, sample) for seed in seeds for sample in range(samples)}
    observed = []
    for path in Path(output_dir).glob("*/seed-*_sample-*"):
        match = re.fullmatch(r"seed-(\d+)_sample-(\d+)", path.name)
        if not match:
            continue
        models = list(path.glob("*_model.cif")) or list(path.glob("model.cif"))
        if len(models) != 1:
            return False
        model = models[0]
        prefix = model.name.removesuffix("model.cif")
        required = [model, path / f"{prefix}confidences.json", path / f"{prefix}summary_confidences.json"]
        if not all(p.is_file() and p.stat().st_size > 0 for p in required):
            return False
        observed.append(tuple(map(int, match.groups())))
    return len(observed) == len(expected) and set(observed) == expected


def run_complete_af3(case, params, seeds, output_dir, **kwargs):
    output_dir = Path(output_dir)
    attempts = int(os.environ.get("AGENT_AF3_MAX_ATTEMPTS", "3"))
    delay = float(os.environ.get("AGENT_AF3_RETRY_DELAY", "30"))
    if attempts < 1 or delay < 0:
        raise ValueError("Invalid AF3 retry configuration")
    samples = kwargs.get("num_diffusion_samples", 5)
    for attempt in range(1, attempts + 1):
        # Preserve failed/old outputs outside the accepted candidate directory.
        if output_dir.exists() and any(output_dir.iterdir()):
            archive = output_dir.parent / ".failed_attempts" / f"{output_dir.name}_{time.time_ns()}"
            archive.parent.mkdir(parents=True, exist_ok=True)
            output_dir.rename(archive)
            print(f"[AF3 integrity] archived previous attempt: {archive}", flush=True)
        print(f"[AF3 integrity] attempt {attempt}/{attempts}: {output_dir.name}", flush=True)
        out_dir, rc = run_guided_af3(case, params, seeds, output_dir, **kwargs)
        if rc == 0 and prediction_complete(out_dir, seeds, samples):
            return out_dir, rc
        print(f"[AF3 integrity] rejected attempt {attempt}: rc={rc}, expected {len(seeds)*samples} complete samples", flush=True)
        if attempt < attempts:
            time.sleep(delay * attempt)
    raise RuntimeError(f"AF3 prediction incomplete after {attempts} attempts: {output_dir}")
