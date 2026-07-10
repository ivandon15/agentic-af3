"""
Utilities for turning optional case-level experiment information into LLM
context.

The optimizer/scoring code remains driven by CaseConfig fields such as
epitope_residues, sar_weights, and scoring.must_contact. This module only
formats additional soft context for LLM agents.
"""
from __future__ import annotations

import json
from typing import Any

from cases.schema import CaseConfig


def _clip(text: str, max_chars: int) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n\n[context truncated]"


def _json_block(value: Any, max_chars: int = 5000) -> str:
    try:
        text = json.dumps(value, indent=2, ensure_ascii=False)
    except TypeError:
        text = str(value)
    return _clip(text, max_chars)


def _format_position_list(name: str, values: Any) -> list[str]:
    if not values:
        return []
    if isinstance(values, (list, tuple)):
        return [f"{name}: {list(values)}"]
    return [f"{name}: {values}"]


def build_experiment_context(case: CaseConfig, max_chars: int = 8000) -> str:
    """Build optional LLM context from structured experiment info.

    Preferred source is `case.experiment_info`, loaded from experiment_info.json
    or case.json. `case.prompt` is kept as a fallback for older prompt-only
    cases.
    """
    parts: list[str] = []

    info = case.experiment_info or {}
    if info:
        parts.append("## Structured Experiment Context")
        parts.append(
            "This section contains soft experimental and structural context for "
            "LLM reasoning. It does not change hard scoring filters unless the "
            "same constraints are explicitly present in case.json."
        )
        parts.append("")

        structure = info.get("structure", {})
        if structure:
            parts.append("### Structure Mapping")
            for key in (
                "case_id", "query_pdb", "found_pdb", "pocket_source",
                "protein_chains", "binder_chain", "binder_kind",
                "ligand_code", "structure_path",
            ):
                if key in structure and structure[key] not in (None, ""):
                    parts.append(f"{key}: {structure[key]}")
            parts.extend(_format_position_list("epitope_residues", structure.get("epitope_residues")))
            parts.extend(_format_position_list("pocket_residues", structure.get("pocket_residues")))
            parts.append("")

        experiment = info.get("experiment", {})
        if experiment:
            parts.append("### Experimental Evidence")
            if experiment.get("summary"):
                parts.append(str(experiment["summary"]))
            parts.extend(_format_position_list(
                "critical_positions",
                experiment.get("critical_positions"),
            ))
            parts.extend(_format_position_list(
                "tolerated_positions",
                experiment.get("tolerated_positions"),
            ))
            parts.extend(_format_position_list(
                "context_positions",
                experiment.get("context_positions"),
            ))
            records = experiment.get("records", [])
            if records:
                parts.append("evidence_records:")
                for rec in records[:20]:
                    if isinstance(rec, dict):
                        sentence = rec.get("sentence") or rec.get("description") or _json_block(rec, 600)
                        pmid = rec.get("pmid")
                        prefix = f"PMID {pmid}: " if pmid else ""
                        parts.append(f"- {prefix}{sentence}")
                    else:
                        parts.append(f"- {rec}")
            parts.append("")

        run_settings = info.get("run_settings", {})
        if run_settings:
            parts.append("### Suggested/Recorded Run Settings")
            for key, value in run_settings.items():
                parts.append(f"{key}: {value}")
            parts.append("")

        extra = {
            k: v
            for k, v in info.items()
            if k not in {"structure", "experiment", "run_settings"}
        }
        if extra:
            parts.append("### Additional Experiment Info")
            parts.append(_json_block(extra, 2500))
            parts.append("")

    elif case.prompt.strip():
        parts.append("## Free-Text Experiment Context")
        parts.append(
            "This optional prompt.md content is soft LLM context and does not "
            "override case.json scoring fields."
        )
        parts.append("")
        parts.append(case.prompt.strip())

    if not parts:
        return ""
    return _clip("\n".join(parts), max_chars)
