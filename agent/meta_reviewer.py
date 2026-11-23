"""
agent/meta_reviewer.py — Two-call LLM pipeline for ForceParams proposal.

Adapted from structllm/agent/meta_reviewer.py with GEPA-inspired additions:
  - build_reflective_context(): structures failure analysis from Pareto front state
  - Component-grouped mutation: params presented by physical group in prompts
  - update_experience(): cheap third LLM call to append round findings
  - Pareto-aware parent selection instead of single best

Call 1 (Diagnose): plain-text bottleneck analysis, no JSON.
Call 2 (Propose): dynamic-budget JSON task list with component-group labels and hypothesis checks.
Call 3 (Experience): cheap call to summarise round findings (~500 tokens).
"""
from __future__ import annotations

import json
import math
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
from af3_epitope.params import ForceParams, validate_normal_mode

# ---------------------------------------------------------------------------
# Load system prompts
# ---------------------------------------------------------------------------

_PROMPT_DIR = Path(__file__).parent / "prompts"


def _load_prompt(name: str) -> str:
    p = _PROMPT_DIR / name
    return p.read_text(encoding="utf-8") if p.exists() else ""


DIAGNOSE_SYSTEM = _load_prompt("meta_reviewer_diagnose.md")
PROPOSE_SYSTEM  = _load_prompt("meta_reviewer_propose.md")
COLD_START_SYSTEM = _load_prompt("meta_reviewer_cold_start.md")
COLD_PROPOSE_SYSTEM = _load_prompt("meta_reviewer_cold_propose.md")
GT_OBJECTIVES = _load_prompt("objectives_gt_epitope_only.md")
SAR_GT_OBJECTIVES = _load_prompt("objectives_sar_gt_epitope.md")
NB_OBJECTIVES = _load_prompt("objectives_natural_binder.md")
PARAMETER_PHYSICS = _load_prompt("parameter_physics.md")

EVIDENCE_PROFILES = ("ground_truth", "natural_binder")


_NORMAL_MODE_CONTRACTS = {
    "pca": (
        "## Runtime force normal\n\n"
        "This run uses the PCA normal of epitope heavy atoms, oriented by "
        "`epitope_COM - receptor_COM`, for both the COM-well target and "
        "half-space force."
    ),
    "local_density": (
        "## Runtime force normal\n\n"
        "This run uses the local-density normal: the vector from the mean "
        "receptor atoms within 12 A of the epitope COM to that COM, oriented "
        "outward using `epitope_COM - receptor_COM`. This same local normal "
        "defines both the COM-well target and half-space force."
    ),
}


def _system_prompt(
    base: str,
    use_crit_score: bool,
    normal_mode: str = "pca",
    evidence_profile: str = "ground_truth",
) -> str:
    validate_normal_mode(normal_mode)
    if evidence_profile not in EVIDENCE_PROFILES:
        raise ValueError(
            f"evidence_profile must be one of {EVIDENCE_PROFILES}; "
            f"got {evidence_profile!r}"
        )
    objective_profile = (
        NB_OBJECTIVES
        if evidence_profile == "natural_binder"
        else (SAR_GT_OBJECTIVES if use_crit_score else GT_OBJECTIVES)
    )
    return (
        objective_profile
        + "\n\n---\n\n"
        + PARAMETER_PHYSICS
        + "\n\n---\n\n"
        + _NORMAL_MODE_CONTRACTS[normal_mode]
        + "\n\n---\n\n"
        + base
    )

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


def _finite_float(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _geometry_context_line(summary: dict, params: dict, *, is_pocket: bool) -> str | None:
    """Render a compact, runtime-aligned geometry diagnostic for one candidate."""
    normal_mode = summary.get("force_normal_mode", "pca")
    if normal_mode == "local_density":
        depth = _finite_float(summary.get("best_signed_depth"))
        angle = _finite_float(summary.get("best_approach_angle"))
        if depth is None:
            return None
        margin = _finite_float(params.get("margin"))
        violation = max((margin if margin is not None else 0.0) - depth, 0.0)
        return (
            f"  geometry: force(local-density signed_depth={depth:.2f}A, "
            f"halfspace_violation={violation:.2f}A, "
            f"approach_angle={angle:.1f}deg)"
            if angle is not None
            else f"  geometry: force(local-density signed_depth={depth:.2f}A, "
                 f"halfspace_violation={violation:.2f}A)"
        )

    pca_depth = _finite_float(summary.get("best_pca_signed_depth"))
    if pca_depth is None:
        return None
    margin = _finite_float(params.get("margin"))
    violation = max((margin if margin is not None else 0.0) - pca_depth, 0.0)
    force = (
        f"force(PCA signed_depth={pca_depth:.2f}A, "
        f"halfspace_violation={violation:.2f}A)"
    )
    if is_pocket:
        return f"  geometry: {force}; local surface diagnostic omitted for pocket case"

    normal_angle = _finite_float(summary.get("best_pca_local_normal_angle"))
    side_disagreement = bool(summary.get("best_pca_local_side_disagreement", False))
    local_depth = _finite_float(summary.get("best_local_signed_depth"))
    local_angle = _finite_float(summary.get("best_local_approach_angle"))
    local_is_favorable = (
        (local_depth is None or local_depth >= 0.0)
        and (local_angle is None or local_angle < 45.0)
    )
    if (
        not side_disagreement
        and (normal_angle is None or normal_angle < 45.0)
        and local_is_favorable
    ):
        return f"  geometry: {force}; PCA/local surface geometry consistent"

    local = (
        f"local(depth={local_depth:.2f}A, angle={local_angle:.1f}deg)"
        if local_depth is not None and local_angle is not None
        else "local(geometry unavailable)"
    )
    disagreement = []
    if normal_angle is not None:
        disagreement.append(f"normal_angle={normal_angle:.1f}deg")
    if side_disagreement:
        disagreement.append("opposite_side")
    if local_angle is not None and local_angle >= 45.0:
        disagreement.append("local_off_axis")
    if local_depth is not None and local_depth < 0.0:
        disagreement.append("local_behind_plane")
    return (
        f"  geometry: {force}; {local}; PCA/local disagreement="
        f"{','.join(disagreement) or 'unresolved'}"
    )


def build_cold_start_context(case: CaseConfig) -> str:
    """Describe the unevaluated input complex without implying a failed run."""
    input_path = Path(case.af3_json)
    data = json.loads(input_path.read_text())
    peptide_chain = chr(64 + case.pep_asym_id)
    receptor_chains = {chr(64 + asym_id) for asym_id in case.rec_chains}

    def entity_ids(entity: dict) -> list[str]:
        raw_ids = entity.get("id", [])
        return [str(value) for value in raw_ids] if isinstance(raw_ids, list) else [str(raw_ids)]

    receptor_entities = []
    peptide_entities = []
    other_entities = []
    for sequence_entry in data.get("sequences", []):
        for entity_type, entity in sequence_entry.items():
            ids = entity_ids(entity)
            record = {
                "type": entity_type,
                "ids": ids,
                "sequence": entity.get("sequence"),
                "modifications": entity.get("modifications") or [],
                "ccdCodes": entity.get("ccdCodes") or [],
            }
            if peptide_chain in ids:
                peptide_entities.append(record)
            elif receptor_chains.intersection(ids):
                receptor_entities.append(record)
            else:
                other_entities.append(record)

    mode = "pocket" if _is_pocket(case) else "surface"
    topology = "cyclic" if case.is_cyclic else "linear"
    default_d0 = case.rg if case.is_cyclic else 5.0
    lines = [
        "# Unevaluated input complex",
        "",
        "No AF3 candidate has been generated. Do not infer n_valid, clashes, filter failures, or prior-round outcomes.",
        "",
        f"case_id: {case.case_id}",
        f"peptide_topology: {topology}",
        f"peptide_asym_id: {case.pep_asym_id} (chain {peptide_chain})",
        f"receptor_asym_ids: {case.rec_chains}",
        f"epitope_asym_ids: {case.epi_asym_ids}",
        f"epitope_residue_count: {len(case.epitope_residues)}",
        f"epitope_residues: {case.epitope_residues}",
        f"rg: {case.rg} A",
        f"epi_sasa: {case.epi_sasa} A^2 ({mode} prior; threshold 40 A^2)",
        f"uaa_fraction: {case.uaa_fraction:.3f}",
        f"case_default_d0: {default_d0} A",
        "",
        "## Receptor entities",
        json.dumps(receptor_entities, indent=2),
        "",
        "## Peptide entity",
        json.dumps(peptide_entities, indent=2),
        "",
        "## Other entities",
        json.dumps(other_entities, indent=2),
        "",
        "## Explicit covalent bonds",
        json.dumps(data.get("bondedAtomPairs") or [], indent=2),
        "",
        "## Tunable parameter space",
    ]
    for name, bound in case.param_space.items():
        lines.append(f"{name}: min={bound.min}, max={bound.max}, default={bound.default}")
    return "\n".join(lines)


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
        lines.append("| round | tag | representative | rank | n_valid | crit | epitope_recall | clash_low | filter_counts | pareto |")
        lines.append("|-------|-----|----------------|------|---------|------|-----------------|-----------|---------------|--------|")
        for i, c in enumerate(state.candidates):
            s = c.summary
            fc = s.get("filter_counts", {})
            fc_str = " ".join(f"{k}={v}" for k, v in fc.items()) or "—"
            on_front = "✓" if i in state.pareto_front else ""
            lines.append(
                f"| {c.round_num} | {c.tag} "
                f"| {c.representative_sample} | {c.representative_rank_score:.4f} "
                f"| {c.n_valid} | {c.representative_crit_score:.3f} "
                f"| {c.representative_epitope_recall:.3f} "
                f"| {c.representative_clash_low:.3f} "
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
                f"| {s.rank_score:.4f} | {s.crit_score:.3f} | {s.epitope_recall:.3f} "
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
        recalls = [s.epitope_recall for s in struct_front]
        lines.append("## Front coverage (gaps = where HV can still grow)")
        lines.append(f"  rank:   [{min(ranks):.3f}, {max(ranks):.3f}]  "
                     f"{'→ room to improve' if max(ranks) < 0.7 else '→ near ceiling'}")
        lines.append(f"  crit:   [{min(crits):.3f}, {max(crits):.3f}]  "
                     f"{'→ room to improve' if max(crits) < 0.8 else '→ near ceiling'}")
        lines.append(f"  epitope recall: [{min(recalls):.3f}, {max(recalls):.3f}]  "
                     f"{'-> room to improve' if max(recalls) < 0.8 else '-> near ceiling'}")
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
            lines.append(
                f"  representative={c.representative_sample}  "
                f"n_valid={c.n_valid}/{c.n_total}  "
                f"rank={c.representative_rank_score:.4f}  "
                f"crit={c.representative_crit_score:.3f}  "
                f"epitope_recall={c.representative_epitope_recall:.3f}  "
                f"clash_low={c.representative_clash_low:.3f}"
            )
            fc = s.get("filter_counts", {})
            if fc:
                lines.append(f"  filter_counts: {fc}")
            geometry_line = _geometry_context_line(
                s, p, is_pocket=_is_pocket(case)
            )
            if geometry_line:
                lines.append(geometry_line)
            top5 = s.get("top5", [])
            if top5:
                lines.append("  top5 structures (rank-ordered):")
                for row in top5[:3]:
                    lines.append(
                        f"    {row.get('sample','?'):25}  "
                        f"rank={row.get('rank_score',0):.4f}  "
                        f"crit={row.get('crit_score',0):.3f}  "
                        f"epitope_recall={row.get('epitope_recall',0):.3f}  "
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

def _validate_params(
    params: dict,
    case: CaseConfig,
    tag: str,
    *,
    clamp: bool = False,
) -> tuple[dict, int]:
    """
    Validate params against their schema, bounds, and operational constraints.

    LLM proposals use strict validation so errors can be returned for reproposal.
    ``clamp=True`` is reserved for the local fallback generator.
    Returns (force_params_dict, steps) where steps is extracted from num_diffusion_steps
    if the LLM proposed it, otherwise falls back to the case default or 200.
    """
    if not isinstance(params, dict):
        raise ValueError(f"{tag}.params must be a JSON object; got {type(params).__name__}")

    allowed = _FORCE_PARAM_FIELDS | {"num_diffusion_steps"}
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise ValueError(f"{tag}.params contains unknown fields: {', '.join(unknown)}")

    errors: list[str] = []
    out: dict = {}
    for name in _FORCE_PARAM_FIELDS:
        if name not in params:
            continue
        val = params[name]
        if val is None:
            if name == "d0":
                out[name] = None
            else:
                errors.append(f"{tag}.{name} cannot be null; only d0 may be null")
            continue
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            errors.append(f"{tag}.{name} must be a JSON number; got {val!r}")
            continue
        val = float(val)
        if not math.isfinite(val):
            errors.append(f"{tag}.{name} must be finite; got {val!r}")
            continue
        if name in case.param_space:
            b = case.param_space[name]
            if val < b.min or val > b.max:
                if clamp:
                    clamped = max(b.min, min(b.max, val))
                    print(f"[meta_reviewer] CLAMP {tag}.{name}: {val} → {clamped}")
                    val = clamped
                else:
                    errors.append(
                        f"{tag}.{name}={val:g} is outside allowed range [{b.min:g}, {b.max:g}]"
                    )
                    continue
            out[name] = val
        else:
            out[name] = val

    # Extract num_diffusion_steps separately (not a ForceParams field)
    steps_default = 200
    if "num_diffusion_steps" in case.param_space:
        b = case.param_space["num_diffusion_steps"]
        steps_default = int(b.default) if b.default is not None else 200
    steps = steps_default
    if "num_diffusion_steps" in params:
        raw = params["num_diffusion_steps"]
        if raw is None:
            errors.append(f"{tag}.num_diffusion_steps cannot be null; omit it to use the default")
        elif isinstance(raw, bool) or not isinstance(raw, (int, float)):
            errors.append(f"{tag}.num_diffusion_steps must be an integer; got {raw!r}")
        elif not math.isfinite(float(raw)) or float(raw) != int(float(raw)):
            errors.append(f"{tag}.num_diffusion_steps must be a finite integer; got {raw!r}")
        else:
            raw_steps = int(raw)
            if "num_diffusion_steps" in case.param_space:
                b = case.param_space["num_diffusion_steps"]
                if raw_steps < b.min or raw_steps > b.max:
                    if clamp:
                        clamped_steps = max(int(b.min), min(int(b.max), raw_steps))
                        print(
                            f"[meta_reviewer] CLAMP {tag}.num_diffusion_steps: "
                            f"{raw_steps} → {clamped_steps}"
                        )
                        raw_steps = clamped_steps
                    else:
                        errors.append(
                            f"{tag}.num_diffusion_steps={raw_steps} is outside allowed range "
                            f"[{int(b.min)}, {int(b.max)}]"
                        )
            steps = raw_steps

    if errors:
        raise ValueError("; ".join(errors))

    # Operational constraint retained for compatibility: wclash >= eta.
    resolved = ForceParams(**out)
    eta = resolved.eta
    wclash = resolved.wclash
    if wclash < eta:
        if clamp:
            print(f"[meta_reviewer] HARD FIX {tag}: wclash {wclash} → {eta} (must be ≥ eta)")
            out["wclash"] = eta
        else:
            raise ValueError(
                f"{tag}.wclash ({wclash:g}) must be >= effective eta ({eta:g})"
            )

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
    validated_params, steps = _validate_params(perturbed, case, tag, clamp=True)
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
    n_optimization: int = 3,
    n_exploration: int = 2,
    samples_per_seed: int = 1,
    normal_mode: str = "pca",
    evidence_profile: str = "ground_truth",
) -> list[dict]:
    """
    Two-call LLM pipeline. Returns list of task dicts ready for sub_agent.run_task().

    Each returned task dict has keys: tag, params, rationale, case, seeds, gpu, steps.
    """
    client = make_client()
    model  = default_model()
    rng    = random.Random(round_num)
    validate_normal_mode(normal_mode)
    if evidence_profile not in EVIDENCE_PROFILES:
        raise ValueError(
            f"evidence_profile must be one of {EVIDENCE_PROFILES}; "
            f"got {evidence_profile!r}"
        )

    act_max   = int(os.getenv("AGENT_MAX_TOKENS",       "32768"))
    diag_max  = int(os.getenv("AGENT_DIAG_MAX_TOKENS",  "8192"))
    cold_max  = int(os.getenv("AGENT_COLD_MAX_TOKENS", "16384"))

    is_cold_start = not any(candidate.round_num > 0 for candidate in state.candidates)
    context = (
        build_cold_start_context(case)
        if is_cold_start
        else build_reflective_context(state, case)
    )

    base_msg = (
        f"## Round {round_num} — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n"
        f"Each task will run {len(seeds)} seeds × {samples_per_seed} samples = "
        f"{len(seeds) * samples_per_seed} structures.\n\n"
        f"Task budget this round: {n_optimization} optimization tasks + "
        f"{n_exploration} exploration task(s) = {n_optimization + n_exploration} total.\n\n"
        f"Runtime force normal mode: {normal_mode}.\n\n"
        + context
    )

    # Call 1 is an input assessment for the first round and a result diagnosis
    # thereafter. The cold-start prompt never sees an empty Pareto context.
    analysis_system = COLD_START_SYSTEM if is_cold_start else DIAGNOSE_SYSTEM
    analysis_label = "cold-start analysis" if is_cold_start else "diagnosis"
    print(f"[meta_reviewer] Round {round_num}: {analysis_label} call...")
    diagnosis = ""
    for attempt in range(3):
        diagnosis = _simple_call(client, model, _system_prompt(
            analysis_system, state.use_crit_score, normal_mode, evidence_profile
        ), base_msg,
                                  cold_max if is_cold_start else diag_max, usage)
        required_sections = (
            "## Input complex assessment",
            "## Geometry priors",
            "## Parameter implications",
            "## Cold-start exploration strategy",
        )
        cold_complete = all(section in diagnosis for section in required_sections)
        if diagnosis and diagnosis.strip() and (not is_cold_start or cold_complete):
            break
        reason = "incomplete" if diagnosis.strip() else "empty"
        print(f"[meta_reviewer] {analysis_label.title()} {reason} on attempt {attempt+1}/3, retrying...")
    if not diagnosis.strip():
        diagnosis = "(diagnosis unavailable — proceeding with propose call)"
    print(f"[meta_reviewer] {analysis_label.title()}:\n{diagnosis[:600]}{'...' if len(diagnosis) > 600 else ''}\n")

    if runs_dir:
        artifact_name = (
            f"round{round_num}_cold_start.md"
            if is_cold_start
            else f"round{round_num}_diagnosis.md"
        )
        artifact_title = (
            f"Round {round_num} Cold-Start Analysis"
            if is_cold_start
            else f"Round {round_num} Diagnosis"
        )
        diag_path = runs_dir / artifact_name
        diag_path.write_text(
            f"# {artifact_title} — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n"
            + diagnosis,
            encoding="utf-8",
        )

    # ── Call 2: Propose ───────────────────────────────────────────────────────
    analysis_tag = "cold_start_analysis" if is_cold_start else "diagnosis"
    propose_msg = base_msg + f"\n\n<{analysis_tag}>\n{diagnosis}\n</{analysis_tag}>\n\n"
    print(f"[meta_reviewer] Round {round_num}: propose call...")
    proposal_system = COLD_PROPOSE_SYSTEM if is_cold_start else PROPOSE_SYSTEM

    accepted: list[dict] = []
    accepted_tags: set[str] = set()
    pending_slots: dict[str, str] = {}
    pending_errors: dict[str, str] = {}
    initial_proposal_seen = False
    experience_update = None

    for attempt in range(3):
        call_msg = propose_msg
        if pending_slots:
            frozen = ", ".join(sorted(accepted_tags)) or "(none)"
            failures = "\n".join(
                f"- `{tag}` ({pending_slots[tag]}): {pending_errors[tag]}"
                for tag in pending_slots
            )
            call_msg += (
                "\n\n## Parameter validation failed\n"
                "The valid tasks are frozen and must not be returned or changed: "
                f"{frozen}.\nOnly replace the invalid task slots listed below:\n"
                f"{failures}\n\n"
                "Return a JSON object whose `tasks` array contains exactly one corrected "
                "replacement for each listed tag. Preserve each tag and type. Only `d0` may "
                "be null. Do not return the frozen tasks."
            )

        text = _simple_call(client, model, _system_prompt(
            proposal_system, state.use_crit_score, normal_mode, evidence_profile
        ), call_msg,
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
        if not isinstance(all_tasks, list):
            print(f"[meta_reviewer] Invalid tasks field on attempt {attempt+1}/3: expected a list")
            propose_msg += "\n\nYour previous `tasks` field was not an array. Return a JSON tasks array."
            continue

        if experience_update is None:
            experience_update = plan.get("experience_update")

        print(f"[meta_reviewer] Hypothesis checks ({len(all_tasks)} tasks):")
        for t in all_tasks:
            chk     = t.get("hypothesis_check", {})
            verdict = chk.get("verdict", "pass")
            reason  = chk.get("verdict_reason", "")[:80]
            print(f"  [{verdict:6}] {t.get('tag','?')}: {reason}")

        if initial_proposal_seen:
            candidates = [t for t in all_tasks if t.get("tag") in pending_slots]
        else:
            candidates = [
                t for t in all_tasks
                if t.get("hypothesis_check", {}).get("verdict", "pass") == "pass"
            ]
            if not any(t.get("type") == "exploration" for t in candidates):
                explorations = [t for t in all_tasks if t.get("type") == "exploration"]
                if explorations:
                    candidates.append(explorations[0])
                    print(f"[meta_reviewer] Forced exploration rescue: {explorations[0].get('tag')}")

        seen_this_attempt: set[str] = set()
        for index, task in enumerate(candidates):
            tag = task.get("tag")
            task_type = task.get("type")
            if not isinstance(tag, str) or not tag.strip():
                print(f"[meta_reviewer] REJECT task {index}: tag must be a non-empty string")
                continue
            if tag in seen_this_attempt or (not initial_proposal_seen and tag in accepted_tags):
                print(f"[meta_reviewer] REJECT duplicate task tag: {tag}")
                continue
            seen_this_attempt.add(tag)

            if initial_proposal_seen and task_type != pending_slots[tag]:
                pending_errors[tag] = (
                    f"replacement type must remain {pending_slots[tag]!r}; got {task_type!r}"
                )
                print(f"[meta_reviewer] REJECT {tag}: {pending_errors[tag]}")
                continue

            try:
                validated_params, steps = _validate_params(
                    task.get("params", {}), case, tag
                )
            except (TypeError, ValueError) as exc:
                if not initial_proposal_seen:
                    pending_slots[tag] = task_type or "optimization"
                pending_errors[tag] = str(exc)
                print(f"[meta_reviewer] REJECT {tag}: {exc}")
                continue

            task = dict(task)
            task["params"] = validated_params
            task["steps"] = steps
            accepted.append(task)
            accepted_tags.add(tag)
            pending_slots.pop(tag, None)
            pending_errors.pop(tag, None)

        initial_proposal_seen = True
        if not pending_slots and accepted:
            break
        if pending_slots:
            print(
                f"[meta_reviewer] {len(pending_slots)} invalid task(s) remain; "
                f"requesting replacements (attempt {attempt+1}/3)"
            )

    # Preserve all valid LLM tasks. Only unresolved invalid slots receive local fallbacks.
    for invalid_tag, task_type in list(pending_slots.items()):
        print(f"[meta_reviewer] WARNING: {invalid_tag} remained invalid — using fallback for this slot")
        fallback = _fallback_task(state, case, round_num, rng)
        fallback["tag"] = f"{invalid_tag}_fallback"
        fallback["type"] = task_type
        accepted.append(fallback)

    if not accepted:
        print("[meta_reviewer] WARNING: no tasks survived — using fallback task")
        accepted.append(_fallback_task(state, case, round_num, rng))

    # The LLM is instructed to honor the requested mix, but truncated or
    # malformed responses can otherwise silently reduce a round's structure
    # budget. Enforce the exact task-type counts before AF3 execution.
    requested_counts = {
        "optimization": n_optimization,
        "exploration": n_exploration,
    }
    budgeted: list[dict] = []
    accepted_counts = {name: 0 for name in requested_counts}
    for task in accepted:
        task_type = task.get("type")
        if task_type not in requested_counts:
            print(
                f"[meta_reviewer] DROP {task.get('tag', '?')}: "
                f"unknown task type {task_type!r}"
            )
            continue
        if accepted_counts[task_type] >= requested_counts[task_type]:
            print(
                f"[meta_reviewer] DROP {task.get('tag', '?')}: "
                f"extra {task_type} task beyond requested budget"
            )
            continue
        budgeted.append(task)
        accepted_counts[task_type] += 1

    existing_tags = {task.get("tag") for task in budgeted}
    for task_type, requested in requested_counts.items():
        while accepted_counts[task_type] < requested:
            slot = accepted_counts[task_type] + 1
            fallback = _fallback_task(state, case, round_num, rng)
            fallback_tag = f"budget_fill_{task_type}_r{round_num}_{slot}"
            while fallback_tag in existing_tags:
                slot += 1
                fallback_tag = f"budget_fill_{task_type}_r{round_num}_{slot}"
            fallback["tag"] = fallback_tag
            fallback["type"] = task_type
            fallback["rationale"] = (
                f"local fallback filling a missing {task_type} slot so the "
                "predeclared per-round structure budget remains exact"
            )
            budgeted.append(fallback)
            existing_tags.add(fallback_tag)
            accepted_counts[task_type] += 1
            print(f"[meta_reviewer] FILL missing {task_type} slot with {fallback_tag}")
    accepted = budgeted

    if accepted_counts != requested_counts:
        raise RuntimeError(
            f"Task budget enforcement failed: requested={requested_counts}, "
            f"accepted={accepted_counts}"
        )

    tasks: list[dict] = []
    for i, task in enumerate(accepted):
        tasks.append({
            "tag":        task["tag"],
            "params":     task["params"],
            "rationale":  task.get("rationale", ""),
            "type":       task["type"],
            "case":       case,
            "seeds":      seeds,
            "gpu":        gpus[i % len(gpus)],
            "steps":      task.get("steps", 200),
            "output_dir": "",   # filled by orchestrator
        })

    if experience_update and runs_dir:
        eu = experience_update
        finding = eu.get("finding", str(eu)) if isinstance(eu, dict) else str(eu)
        avoid = eu.get("avoid", "") if isinstance(eu, dict) else ""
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

    print(f"[meta_reviewer] {len(tasks)} tasks proposed for round {round_num}")
    return tasks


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
            f"representative={s.get('representative_sample')}  "
            f"rank={s.get('representative_rank_score')}  "
            f"crit={s.get('representative_crit_score')}  "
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
        exp_max = int(os.getenv("AGENT_EXP_MAX_TOKENS", "2048"))
        finding = _simple_call(client, model, system, user, exp_max, usage)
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
