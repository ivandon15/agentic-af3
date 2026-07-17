"""
agent/meta_reviewer.py — Two-call LLM pipeline for ForceParams proposal.

Adapted from structllm/agent/meta_reviewer.py with GEPA-inspired additions:
  - build_reflective_context(): structures failure analysis from Pareto front state
  - Component-grouped mutation: params presented by physical group in prompts
  - update_experience(): cheap third LLM call to append round findings
  - Pareto-aware parent selection instead of single best

Call 1 (Diagnose): plain-text bottleneck analysis, no JSON.
Call 2 (Propose): JSON list of 6 tasks with component-group labels and hypothesis checks.
Call 3 (Experience): cheap call to summarise round findings (~500 tokens).
"""
from __future__ import annotations

import json
import os
import re
import random
import sys
from dataclasses import fields as dc_fields
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from agent.llm_client import make_client, default_model, TokenUsage
from agent.experiment_context import build_experiment_context
from agent.state import CandidateRecord, OptState
from cases.schema import CaseConfig
from af3_epitope.params import ForceParams

# ---------------------------------------------------------------------------
# Load system prompts
# ---------------------------------------------------------------------------

_PROMPT_DIR = Path(__file__).parent / "prompts"


def _load_prompt(name: str) -> str:
    p = _PROMPT_DIR / name
    return p.read_text(encoding="utf-8") if p.exists() else ""


DIAGNOSE_SYSTEM = _load_prompt("meta_reviewer_diagnose.md")
PROPOSE_SYSTEM  = _load_prompt("meta_reviewer_propose.md")

# ---------------------------------------------------------------------------
# ForceParams field names (for validation)
# ---------------------------------------------------------------------------

_FORCE_PARAM_FIELDS = {f.name for f in dc_fields(ForceParams)}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_pocket(case: CaseConfig) -> bool:
    return (case.epi_sasa is not None) and (case.epi_sasa < 40.0)


def _is_high_uaa(case: CaseConfig) -> bool:
    return case.uaa_fraction > 0.5


def _extract_json(text: str) -> str:
    """Extract the first {...} JSON block from LLM output."""
    text = text.strip()
    if text.startswith("{"):
        return text
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        return fence.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        return text[start:end + 1]
    return text


def _simple_call(client, model: str, system: str, user: str,
                 max_tokens: int, usage: TokenUsage | None) -> str:
    """Single-turn LLM call (no tool use). Returns assistant text."""
    messages = [{"role": "user", "content": user}]
    # Use streaming Anthropic path directly for simplicity (run_loop handles all backends)
    from agent.llm_client import run_loop
    return run_loop(
        client=client,
        model=model,
        system=system,
        tools=[],
        messages=messages,
        on_tool_call=lambda name, inp: "{}",
        max_tokens=max_tokens,
        usage=usage,
    )

# ---------------------------------------------------------------------------
# Reflective context builder (GEPA make_reflective_dataset analogue)
# ---------------------------------------------------------------------------

def build_reflective_context(state: OptState, case: CaseConfig) -> str:
    """
    Build a structured context string from the Pareto front for the diagnose call.

    For each Pareto-front candidate shows:
    - params used (grouped by force component)
    - filter breakdown (n_com_fail, n_clash_fail, n_crit_fail inferred from filter_counts)
    - best scores (rank_best, crit_score_best, n_valid)
    - com_dist_best (indicator of COM-well effectiveness)
    """
    lines: list[str] = []

    # Case metadata
    mode = "pocket" if _is_pocket(case) else "surface"
    uaa_note = " [HIGH-UAA: iptm/pae less reliable, prefer crit_score]" if _is_high_uaa(case) else ""
    lines.append(f"## Case: {case.case_id}  mode={mode}{uaa_note}")
    lines.append(f"uaa_fraction={case.uaa_fraction:.2f}  "
                 f"rg={case.rg}Å  epi_sasa={case.epi_sasa}Å²")
    lines.append("")

    # SAR weights summary
    sar_w = case.sar_weights
    critical = sorted([r for r, w in sar_w.items() if w >= 2.3], key=lambda x: int(x))
    lines.append(f"## SAR: critical residues (w≥2.3): {critical}")
    must_c = case.scoring.must_contact
    must_nc = case.scoring.must_not_contact
    if must_c:
        lines.append(f"must_contact: {must_c}")
    if must_nc:
        lines.append(f"must_not_contact: {must_nc}")
    lines.append("")

    experiment_context = build_experiment_context(case)
    if experiment_context:
        lines.append("## Optional experiment/structure context")
        lines.append(
            "The following context was loaded from optional case experiment "
            "metadata. Use it to interpret structure and experimental evidence; "
            "do not treat it as a hard filter unless the same requirement is "
            "encoded in case.json scoring fields."
        )
        lines.append("")
        lines.append(experiment_context)
        lines.append("")

    # Param space bounds
    lines.append("## Param space bounds")
    for name, b in case.param_space.items():
        lines.append(f"  {name}: [{b.min}, {b.max}]  default={b.default}")
    lines.append("")

    # All history (brief, one line per candidate)
    if state.candidates:
        lines.append("## All candidates history")
        lines.append("| round | tag | rank_best | n_valid | crit_best | pocket_cov_best | clash_low_best | filter_counts | pareto |")
        lines.append("|-------|-----|-----------|---------|-----------|-----------------|----------------|---------------|--------|")
        for i, c in enumerate(state.candidates):
            s = c.summary
            fc = s.get("filter_counts", {})
            fc_str = " ".join(f"{k}={v}" for k, v in fc.items()) or "—"
            on_front = "✓" if i in state.pareto_front else ""
            lines.append(
                f"| {c.round_num} | {c.tag} "
                f"| {c.rank_best:.4f} | {c.n_valid} "
                f"| {c.crit_score_best:.3f} "
                f"| {s.get('pocket_coverage_best', '?')} "
                f"| {c.clash_low_best:.3f} "
                f"| {fc_str} | {on_front} |"
            )
        lines.append("")

    # ── Structure-level Pareto front ──────────────────────────────────────────
    struct_front  = state.structure_pareto_front()
    hv_current    = state.structure_hypervolume()
    contributions = state.tag_front_contributions()

    if struct_front:
        lines.append(
            f"## Structure-level Pareto front  "
            f"({len(struct_front)} structures from {len(state.structures)} total valid)  "
            f"HV={hv_current:.6f}"
        )
        lines.append("")
        lines.append("These are real non-dominated AF3 structures — not aggregated summaries.")
        lines.append("Propose mutations that push into gaps in this front.")
        lines.append("")
        lines.append("| rank | crit | pocket | clash_low | tag (round) | eta | d_approach | tmin | wclash |")
        lines.append("|------|------|--------|-----------|-------------|-----|------------|------|--------|")
        for s in struct_front[:10]:
            p = s.params
            lines.append(
                f"| {s.rank_score:.4f} | {s.crit_score:.3f} | {s.pocket_coverage:.3f} "
                f"| {s.clash_low:.3f} | {s.tag} (r{s.round_num}) "
                f"| {p.get('eta','?')} | {p.get('d_approach','?')} "
                f"| {p.get('tmin','?')} | {p.get('wclash','?')} |"
            )
        lines.append("")
        lines.append("## Tag stability (front contributions — higher = more reliable direction)")
        for tag_name, count in sorted(contributions.items(), key=lambda x: -x[1]):
            lines.append(f"  {tag_name}: {count} structure(s) on front")
        lines.append("")
        ranks   = [s.rank_score      for s in struct_front]
        crits   = [s.crit_score      for s in struct_front]
        pockets = [s.pocket_coverage for s in struct_front]
        lines.append("## Front coverage (gaps = where HV can still grow)")
        lines.append(f"  rank:   [{min(ranks):.3f}, {max(ranks):.3f}]  "
                     f"{'→ room to improve' if max(ranks) < 0.7 else '→ near ceiling'}")
        lines.append(f"  crit:   [{min(crits):.3f}, {max(crits):.3f}]  "
                     f"{'→ room to improve' if max(crits) < 0.8 else '→ near ceiling'}")
        lines.append(f"  pocket: [{min(pockets):.3f}, {max(pockets):.3f}]  "
                     f"{'→ room to improve' if max(pockets) < 0.8 else '→ near ceiling'}")
        lines.append("")
    else:
        lines.append("## Structure-level Pareto front: EMPTY")
        if state.structures:
            lines.append(f"  {len(state.structures)} structures in pool but none passed filters.")
        else:
            lines.append("  No valid structures yet — forces may be misaligned.")
        lines.append("")

    # Candidate-level Pareto front (keep for param mutation reference)
    pareto = state.pareto_candidates()
    if pareto:
        lines.append("## Candidate-level Pareto front (parameter sets — use for mutation reference)")
        for c in pareto:
            s = c.summary
            lines.append(f"\n### {c.tag}  (round {c.round_num})")
            lines.append("Params:")
            p = c.params
            lines.append(f"  COM-well:   eta={p.get('eta')}  d_approach={p.get('d_approach')}  "
                         f"d0={p.get('d0')}  tmin={p.get('tmin')}")
            lines.append(f"  Half-space: whs={p.get('whs')}  margin={p.get('margin')}")
            lines.append(f"  Anti-clash: rclash={p.get('rclash')}  wclash={p.get('wclash')}  "
                         f"clash_tmin={p.get('clash_tmin')}")
            lines.append(f"  n_valid={c.n_valid}/{c.n_total}  rank_best={c.rank_best:.4f}  "
                         f"crit_best={c.crit_score_best:.3f}  "
                         f"pocket_coverage_best={s.get('pocket_coverage_best','?')}  "
                         f"clash_low_best={c.clash_low_best:.3f}")
            fc = s.get("filter_counts", {})
            if fc:
                lines.append(f"  filter_counts: {fc}")
            # Approach geometry (surface epitopes only — unchanged logic)
            is_pocket = _is_pocket(case)
            aa_best = s.get("approach_angle_best")
            aa_mean = s.get("approach_angle_mean")
            sd_best = s.get("signed_depth_best")
            sd_mean = s.get("signed_depth_mean")
            if not is_pocket and aa_best is not None and not (isinstance(aa_best, float) and aa_best != aa_best):
                if aa_best < 45:
                    aa_interp = "peptide approaching closely along the solvent-facing surface normal — good orientation"
                elif aa_best < 90:
                    aa_interp = "peptide approaching from the solvent side but off-axis (>45° — suboptimal)"
                elif aa_best < 135:
                    aa_interp = "peptide approaching from a lateral or partially buried direction (>90° — poor)"
                else:
                    aa_interp = "peptide approaching predominantly from the protein-interior side (>135° — very poor)"
                if sd_best is not None and not (isinstance(sd_best, float) and sd_best != sd_best):
                    if sd_best > 5:
                        sd_interp = "peptide COM is well outside the epitope plane (solvent-facing)"
                    elif sd_best > 0:
                        sd_interp = "peptide COM is slightly outside the epitope plane"
                    elif sd_best > -3:
                        sd_interp = "peptide COM is at or just behind the epitope plane"
                    else:
                        sd_interp = "peptide COM is substantially behind the epitope plane"
                else:
                    sd_interp = "n/a"
                lines.append(f"  Approach geometry:")
                lines.append(f"    approach_angle: best={aa_best}°  mean={aa_mean}°  (target: <45°)")
                lines.append(f"      → {aa_interp}")
                lines.append(f"    signed_depth:   best={sd_best}Å  mean={sd_mean}Å  → {sd_interp}")
            top5 = s.get("top5", [])
            if top5:
                lines.append("  top5 structures (rank-ordered):")
                for row in top5[:3]:
                    lines.append(
                        f"    {row.get('sample','?'):25}  "
                        f"rank={row.get('rank_score',0):.4f}  "
                        f"crit={row.get('crit_score',0):.3f}  "
                        f"pocket_cov={row.get('pocket_coverage',0):.3f}  "
                        f"clash_frac={row.get('clash_frac',0):.3f}"
                    )

    # Accumulated experience
    if state.experience:
        lines.append("\n## Accumulated experience")
        lines.append(state.experience[:3000])

    return "\n".join(lines)

# ---------------------------------------------------------------------------
# Param validation
# ---------------------------------------------------------------------------

def _validate_params(params: dict, case: CaseConfig, tag: str) -> tuple[dict, int]:
    """
    Clamp params to param_space bounds and enforce hard physical constraints.
    Returns (force_params_dict, steps) where steps is extracted from num_diffusion_steps
    if the LLM proposed it, otherwise falls back to the case default or 200.
    """
    out: dict = {}
    for name in _FORCE_PARAM_FIELDS:
        if name not in params:
            continue
        val = params[name]
        if val is None:
            out[name] = None
            continue
        val = float(val)
        if name in case.param_space:
            b = case.param_space[name]
            clamped = max(b.min, min(b.max, val))
            if clamped != val:
                print(f"[meta_reviewer] CLAMP {tag}.{name}: {val} → {clamped}")
            out[name] = clamped
        else:
            out[name] = val

    # Extract num_diffusion_steps separately (not a ForceParams field)
    steps_default = 200
    if "num_diffusion_steps" in case.param_space:
        b = case.param_space["num_diffusion_steps"]
        steps_default = int(b.default) if b.default is not None else 200
    steps = steps_default
    if "num_diffusion_steps" in params and params["num_diffusion_steps"] is not None:
        raw_steps = int(float(params["num_diffusion_steps"]))
        if "num_diffusion_steps" in case.param_space:
            b = case.param_space["num_diffusion_steps"]
            clamped_steps = max(int(b.min), min(int(b.max), raw_steps))
            if clamped_steps != raw_steps:
                print(f"[meta_reviewer] CLAMP {tag}.num_diffusion_steps: {raw_steps} → {clamped_steps}")
            steps = clamped_steps
        else:
            steps = raw_steps

    # Hard constraint: wclash >= eta
    eta    = out.get("eta", 0.0) or 0.0
    wclash = out.get("wclash", 0.0) or 0.0
    if wclash < eta:
        print(f"[meta_reviewer] HARD FIX {tag}: wclash {wclash} → {eta} (must be ≥ eta)")
        out["wclash"] = eta

    # Pocket mode: force whs≈0, margin≤-5, d_approach≈0
    if _is_pocket(case):
        if out.get("whs", 0.0) != 0.0:
            print(f"[meta_reviewer] POCKET FIX {tag}: whs → 0")
            out["whs"] = 0.0
        if (out.get("d_approach") or 0.0) != 0.0:
            print(f"[meta_reviewer] POCKET FIX {tag}: d_approach → 0")
            out["d_approach"] = 0.0
        if (out.get("margin") or 0.0) > -5.0:
            print(f"[meta_reviewer] POCKET FIX {tag}: margin → -5")
            out["margin"] = -5.0

    return out, steps


def _fallback_task(state: OptState, case: CaseConfig, round_num: int,
                   rng: random.Random) -> dict:
    """Random ±15% perturbation of best Pareto candidate when all proposals fail."""
    parent = state.select_parent(rng) or state.best_candidate()
    base = parent.params if parent else {f.name: f.default for f in dc_fields(ForceParams)
                                          if f.default is not None}
    perturbed: dict = {}
    for k, v in base.items():
        if v is None:
            perturbed[k] = None
        elif isinstance(v, (int, float)):
            delta = abs(float(v)) * 0.15 or 1.0
            perturbed[k] = round(float(v) + rng.choice([-1, 1]) * delta, 3)
        else:
            perturbed[k] = v
    tag = f"fallback_r{round_num}"
    validated_params, steps = _validate_params(perturbed, case, tag)
    return {
        "tag":       tag,
        "params":    validated_params,
        "steps":     steps,
        "rationale": "all proposals failed — conservative random perturbation of best Pareto candidate",
        "type":      "exploration",
    }

# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def propose_tasks(
    state: OptState,
    case: CaseConfig,
    round_num: int,
    seeds: list[int],
    gpus: list[int],
    usage: TokenUsage | None = None,
    runs_dir: Path | None = None,
    n_optimization: int = 4,
    n_exploration: int = 1,
) -> list[dict]:
    """
    Two-call LLM pipeline. Returns list of task dicts ready for sub_agent.run_task().

    Each returned task dict has keys: tag, params, rationale, case, seeds, gpu, steps.
    """
    client = make_client()
    model  = default_model()
    rng    = random.Random(round_num)

    act_max   = int(os.getenv("AGENT_MAX_TOKENS",      "16384"))
    diag_max  = int(os.getenv("AGENT_DIAG_MAX_TOKENS", "4096"))
    exp_max   = int(os.getenv("AGENT_EXP_MAX_TOKENS",  "1024"))

    context = build_reflective_context(state, case)

    base_msg = (
        f"## Round {round_num} — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n"
        f"Each task will run {len(seeds)} seeds × {case.n_samples_per_seed} samples = "
        f"{len(seeds) * case.n_samples_per_seed} structures.\n\n"
        f"Task budget this round: {n_optimization} optimization tasks + "
        f"{n_exploration} exploration task(s) = {n_optimization + n_exploration} total.\n\n"
        + context
    )

    # ── Call 1: Diagnose ─────────────────────────────────────────────────────
    print(f"[meta_reviewer] Round {round_num}: diagnosis call...")
    diagnosis = ""
    for attempt in range(3):
        diagnosis = _simple_call(client, model, DIAGNOSE_SYSTEM, base_msg,
                                  diag_max, usage)
        if diagnosis and diagnosis.strip():
            break
        print(f"[meta_reviewer] Diagnosis empty on attempt {attempt+1}/3, retrying...")
    if not diagnosis.strip():
        diagnosis = "(diagnosis unavailable — proceeding with propose call)"
    print(f"[meta_reviewer] Diagnosis:\n{diagnosis[:600]}{'...' if len(diagnosis) > 600 else ''}\n")

    if runs_dir:
        diag_path = runs_dir / f"round{round_num}_diagnosis.md"
        diag_path.write_text(
            f"# Round {round_num} Diagnosis — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n"
            + diagnosis,
            encoding="utf-8",
        )

    # ── Call 2: Propose ───────────────────────────────────────────────────────
    propose_msg = (
        base_msg
        + f"\n\n<diagnosis>\n{diagnosis}\n</diagnosis>\n\n"
    )
    print(f"[meta_reviewer] Round {round_num}: propose call...")

    tasks: list[dict] = []
    for attempt in range(3):
        text = _simple_call(client, model, PROPOSE_SYSTEM, propose_msg,
                             act_max, usage)
        if not text or not text.strip():
            print(f"[meta_reviewer] Empty response on attempt {attempt+1}/3, retrying...")
            continue

        try:
            plan = json.loads(_extract_json(text))
        except json.JSONDecodeError as e:
            print(f"[meta_reviewer] JSON parse failed attempt {attempt+1}/3: {e}")
            propose_msg += (
                "\n\nYour previous response was not valid JSON. "
                "Output ONLY the JSON object starting with { and ending with }."
            )
            continue

        all_tasks = plan.get("tasks", [])
        print(f"[meta_reviewer] Hypothesis checks ({len(all_tasks)} tasks):")
        for t in all_tasks:
            chk     = t.get("hypothesis_check", {})
            verdict = chk.get("verdict", "pass")
            reason  = chk.get("verdict_reason", "")[:80]
            print(f"  [{verdict:6}] {t.get('tag','?')}: {reason}")

        # Filter by verdict
        passing = [t for t in all_tasks
                   if t.get("hypothesis_check", {}).get("verdict", "pass") == "pass"]

        # Hard param validation (clamp + pocket fix + wclash≥eta)
        for t in passing:
            t["params"], t["steps"] = _validate_params(t.get("params", {}), case, t.get("tag", "?"))

        # Guarantee at least one exploration task
        has_exp = any(t.get("type") == "exploration" for t in passing)
        if not has_exp:
            explorations = [t for t in all_tasks if t.get("type") == "exploration"]
            if explorations:
                rescue = explorations[0]
                rescue["params"], rescue["steps"] = _validate_params(rescue.get("params", {}), case, rescue.get("tag", "?"))
                passing.append(rescue)
                print(f"[meta_reviewer] Forced exploration rescue: {rescue.get('tag')}")

        # Build task dicts
        for i, t in enumerate(passing):
            tasks.append({
                "tag":        t["tag"],
                "params":     t["params"],
                "rationale":  t.get("rationale", ""),
                "case":       case,
                "seeds":      seeds,
                "gpu":        gpus[i % len(gpus)],
                "steps":      t.get("steps", 200),
                "output_dir": "",   # filled by orchestrator
            })

        # Save experience update
        eu = plan.get("experience_update")
        if eu and runs_dir:
            finding = eu.get("finding", str(eu)) if isinstance(eu, dict) else str(eu)
            avoid   = eu.get("avoid", "") if isinstance(eu, dict) else ""
            entry = (
                f"\n## Round {round_num} — {datetime.now().strftime('%Y-%m-%d')}\n"
                f"finding: {finding}\n"
            )
            if avoid:
                entry += f"avoid: {avoid}\n"
            exp_path = runs_dir / "experience.md"
            existing = exp_path.read_text(encoding="utf-8") if exp_path.exists() else ""
            exp_path.write_text(existing + entry, encoding="utf-8")
            print(f"[meta_reviewer] Experience updated: {finding[:100]}")

        if tasks:
            print(f"[meta_reviewer] {len(tasks)} tasks proposed for round {round_num}")
            return tasks

    # Fallback if all attempts failed or all tasks rejected
    print(f"[meta_reviewer] WARNING: no tasks survived — using fallback task")
    fb = _fallback_task(state, case, round_num, rng)
    fb.update({"case": case, "seeds": seeds, "gpu": gpus[0], "steps": fb.get("steps", 200), "output_dir": ""})
    return [fb]


def update_experience(
    state: OptState,
    round_results: list[dict],
    round_num: int,
    runs_dir: Path,
    usage: TokenUsage | None = None,
) -> str:
    """
    Cheap LLM call (~500 tokens) that appends a 2–3 line finding to state.experience.
    Returns the updated experience string.

    Mirrors GEPA's experience_update field, but as a dedicated call so it always runs
    even when the propose call's experience_update field is missing.
    """
    client = make_client()
    model  = default_model()

    # Already handled via propose call's experience_update; this is a safety fallback
    # that runs when the propose call didn't produce an experience update (e.g. fallback task).
    exp_path = runs_dir / "experience.md"
    if exp_path.exists():
        existing = exp_path.read_text(encoding="utf-8")
        # Check if we already wrote experience for this round
        if f"## Round {round_num}" in existing:
            return existing

    results_summary = []
    for r in round_results:
        s = r.get("summary", {})
        results_summary.append(
            f"tag={r.get('tag')}  n_valid={s.get('n_valid')}/{s.get('n_total')}  "
            f"rank_best={s.get('rank_best')}  crit_best={s.get('crit_score_best')}  "
            f"com_best={s.get('com_dist_best')}"
        )

    system = (
        "You are summarizing one round of AF3 epitope-guidance optimization results. "
        "Write exactly 2 sentences: (1) what the most important finding was (cite numbers), "
        "(2) what should be avoided next round. Be specific. No preamble."
    )
    user = (
        f"Round {round_num} results:\n"
        + "\n".join(results_summary)
        + f"\n\nAccumulated experience so far:\n{state.experience[-1000:]}"
    )

    try:
        finding = _simple_call(client, model, system, user, 512, usage)
        entry = (
            f"\n## Round {round_num} — {datetime.now().strftime('%Y-%m-%d')}\n"
            f"{finding.strip()}\n"
        )
        existing = exp_path.read_text(encoding="utf-8") if exp_path.exists() else ""
        new_exp = existing + entry
        exp_path.write_text(new_exp, encoding="utf-8")
        return new_exp
    except Exception as e:
        print(f"[meta_reviewer] update_experience failed: {e}")
        return state.experience
