"""
cases/schema.py — CaseConfig dataclass and JSON loader for structllm_v2.

load_case() validates all required fields at load time and raises
ValueError with a clear message on failure.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ScoringConfig:
    clash_cutoff_aa: float
    max_clash_frac: float        # max fraction of peptide residues allowed to clash
    clash_atoms_per_res: int = 3  # min heavy atoms within cutoff to count a residue as clashing
    # Filter thresholds
    crit_recall_threshold: float = 0.5
    crit_lambda: float = 5.0
    ca_filter_dist: float = 5.0
    contact_cutoff: float = 4.0
    min_rec_atoms: int = 3
    com_filter_factor: float = 2.0
    # Must-contact / must-not-contact constraints (pep resid, 1-based)
    must_contact: list[int] = field(default_factory=list)
    must_not_contact: list[int] = field(default_factory=list)
    # Minimum epitope recall (fraction of epitope residues contacted); 0.0 = disabled
    min_epitope_recall: float = 0.0


@dataclass
class ParamBound:
    min: float
    max: float
    default: float
    type: str = "float"


_CANONICAL_AGENT_PARAM_SPACE = {
    "eta":                 (0.0, 60.0, 20.0, "float"),
    "d_approach":          (0.0, 25.0, 10.0, "float"),
    "d0":                  (2.0, 15.0, None, "float"),
    "tmin":                (1.0, 40.0, 20.0, "float"),
    "whs":                 (0.0, 30.0, 10.0, "float"),
    "margin":            (-10.0,  5.0,  0.0, "float"),
    "rclash":              (2.0,  3.5,  2.5, "float"),
    "wclash":             (20.0, 200.0, 80.0, "float"),
    "clash_tmin":          (5.0, 80.0, 40.0, "float"),
    "num_diffusion_steps": (100.0, 500.0, 200.0, "int"),
}


def _load_param_space(raw_space: dict, d0_default: float) -> dict[str, ParamBound]:
    """Load parameter bounds, upgrading legacy AF3_EPITOPE_* spaces.

    Legacy linear cases used environment-variable names and narrower ranges, so
    canonical agent proposals bypassed their declared bounds. Upgrade those cases
    to the same names and exploration ranges used by cyclic agent cases.
    """
    uses_legacy_names = any(str(name).startswith("AF3_EPITOPE_") for name in raw_space)
    if uses_legacy_names:
        legacy_d0 = raw_space.get("d0", {})
        resolved_d0 = float(legacy_d0.get("default", d0_default))
        return {
            name: ParamBound(
                min=minimum,
                max=maximum,
                default=resolved_d0 if name == "d0" else float(default),
                type=param_type,
            )
            for name, (minimum, maximum, default, param_type)
            in _CANONICAL_AGENT_PARAM_SPACE.items()
        }

    return {
        name: ParamBound(
            min=float(bound["min"]),
            max=float(bound["max"]),
            default=float(bound["default"]),
            type=bound.get("type", "float"),
        )
        for name, bound in raw_space.items()
    }


@dataclass
class CaseConfig:
    # Identity
    case_id: str
    description: str
    is_cyclic: bool

    # Chain mapping (1-based asym_id → chain letter via chr(64 + id))
    pep_asym_id: int         # peptide chain
    epi_asym_ids: list[int]  # chains on which epitope_residues are defined (usually one)
    rec_chains: list[int]    # all receptor chain asym_ids (for clash + contact)

    # Epitope and SAR
    epitope_residues: list[list[int]]  # each entry: [asym_id, resid]
    sar_weights: dict[str, float]  # pep resid (str) → weight (float)
    sar_table: list
    sar_notes: str
    parent_ic50: str

    # Scoring parameters
    scoring: ScoringConfig

    # AF3 execution
    af3_json: str           # path to complex AF3 input JSON
    af3_path: str           # path to run_alphafold.py
    af3_env: str            # conda env name

    # Optimization parameter space (for agent use)
    param_space: dict[str, ParamBound]
    baseline: dict

    # Sampling config
    n_seeds_per_round: int = 20
    n_samples_per_seed: int = 5

    # Vanilla complex init (for Rg + epitope SASA)
    af3_json_monomer: str | None = None  # kept for backward compat, no longer used by init_case
    rg: float | None = None              # peptide Rg (Å), filled by init_case()
    epi_sasa: float | None = None        # mean epitope SASA (Å²), filled by init_case()

    # Ground-truth structure for offline DockQ analysis (optional)
    gt_cif: str | None = None            # path to GT complex CIF
    gt_protein_chain: str = "A"          # receptor chain ID in GT structure
    gt_peptide_chain: str = "I"          # peptide chain ID in GT structure

    # LLM context loaded from prompt.md in the case directory (if present)
    prompt: str = ""

    # Optional structured experiment/structure context for LLM agents.
    # Loaded from case.json["experiment_info"], case.json["experiment_info_file"],
    # or experiment_info.json beside case.json. This is not used by scoring.
    experiment_info: dict = field(default_factory=dict)

    # Kept for reference, not used in scoring
    uaa_fraction: float = 0.0


def load_case(path: str | Path) -> CaseConfig:
    """Load and validate a case directory or JSON file.

    Accepts either:
      - a directory path (looks for case.json inside)
      - a direct path to a JSON file

    Relative paths for af3_json and af3_json_monomer are resolved
    relative to the directory containing case.json.

    Also loads prompt.md from the same directory if it exists.
    """
    path = Path(path)
    if path.is_dir():
        path = path / "case.json"
    case_dir = path.parent
    raw = json.loads(path.read_text())

    required = [
        "case_id", "pep_asym_id", "rec_chains",
        "epitope_residues", "sar_weights", "scoring", "param_space",
        "af3_json", "af3_path", "af3_env",
    ]
    missing = [k for k in required if k not in raw]
    if missing:
        raise ValueError(
            f"Case JSON '{path}' is missing required fields: {missing}"
        )

    is_cyclic = bool(
        raw.get("is_cyclic", False)
        or (
            isinstance(raw.get("cyclic"), dict)
            and raw["cyclic"].get("is_cyclic", False)
        )
    )

    s = raw["scoring"]
    if "clash_cutoff_aa" not in s:
        raise ValueError(
            f"Case JSON '{path}': scoring must have clash_cutoff_aa"
        )

    # com_filter_factor: explicit value in case.json takes priority.
    # If null or absent, auto-infer from epi_sasa after loading:
    #   epi_sasa < 40 Å² (enclosed pocket) → 1.2
    #   epi_sasa ≥ 40 Å² (surface/semi-open) → 1.5
    # If epi_sasa is also absent, fall back to 2.0 (permissive default).
    _com_ff_raw = s.get("com_filter_factor", None)
    _com_ff_explicit = (_com_ff_raw is not None)
    _com_ff = float(_com_ff_raw) if _com_ff_explicit else None   # resolved later

    scoring = ScoringConfig(
        clash_cutoff_aa=float(s["clash_cutoff_aa"]),
        max_clash_frac=float(s.get("max_clash_frac", 0.01)),
        clash_atoms_per_res=int(s.get("clash_atoms_per_res", 3)),
        crit_recall_threshold=float(s.get("crit_recall_threshold", 0.5)),
        crit_lambda=float(s.get("crit_lambda", 5.0)),
        ca_filter_dist=float(s.get("ca_filter_dist", 5.0)),
        contact_cutoff=float(s.get("contact_cutoff", 4.0)),
        min_rec_atoms=int(s.get("min_rec_atoms", 3)),
        com_filter_factor=_com_ff if _com_ff is not None else 2.0,  # placeholder
        must_contact=[int(x) for x in s.get("must_contact", [])],
        must_not_contact=[int(x) for x in s.get("must_not_contact", [])],
        min_epitope_recall=float(
            s.get("min_epitope_recall", s.get("min_epi_recall", 0.0))
        ),
    )

    topology_d0_default = raw.get("rg") if is_cyclic else 5.0
    if topology_d0_default is None:
        topology_d0_default = 5.0
    param_space = _load_param_space(raw["param_space"], float(topology_d0_default))

    def _resolve(p: str | None) -> str | None:
        """Resolve a path relative to case_dir if it is not absolute."""
        if p is None:
            return None
        resolved = Path(p) if Path(p).is_absolute() else case_dir / p
        return str(resolved)

    # Load optional LLM prompt from prompt.md
    prompt_path = case_dir / "prompt.md"
    prompt = prompt_path.read_text() if prompt_path.exists() else ""

    # Load optional structured experiment info. This is deliberately optional
    # and side-effect-free: base runners and scoring do not consume it.
    experiment_info = {}
    if isinstance(raw.get("experiment_info"), dict):
        experiment_info.update(raw["experiment_info"])
    experiment_info_file = raw.get("experiment_info_file")
    experiment_info_paths = []
    if experiment_info_file:
        p = Path(experiment_info_file)
        experiment_info_paths.append(p if p.is_absolute() else case_dir / p)
    experiment_info_paths.append(case_dir / "experiment_info.json")
    for info_path in experiment_info_paths:
        if info_path.exists():
            loaded_info = json.loads(info_path.read_text())
            if isinstance(loaded_info, dict):
                experiment_info.update(loaded_info)

    case = CaseConfig(
        case_id=raw["case_id"],
        description=raw.get("description", ""),
        is_cyclic=is_cyclic,
        pep_asym_id=int(raw["pep_asym_id"]),
        epi_asym_ids=(
            [int(x) for x in raw["epi_asym_ids"]]
            if "epi_asym_ids" in raw
            else [int(raw["epi_asym_id"])]  # backward compat
        ),
        rec_chains=[int(x) for x in raw["rec_chains"]],
        epitope_residues=(
            [[int(r[0]), int(r[1])] for r in raw["epitope_residues"]]
            if raw["epitope_residues"] and isinstance(raw["epitope_residues"][0], (list, tuple))
            # backward compat: flat list — assume first epi chain
            else [[int(raw.get("epi_asym_id", raw.get("epi_asym_ids", [1])[0])), int(r)]
                  for r in raw["epitope_residues"]]
        ),
        sar_weights={str(k): float(v) for k, v in raw["sar_weights"].items()},
        sar_table=raw.get("sar_table", []),
        sar_notes=raw.get("sar_notes", ""),
        parent_ic50=raw.get("parent_ic50", ""),
        scoring=scoring,
        af3_json=_resolve(raw["af3_json"]),
        af3_path=raw["af3_path"],
        af3_env=raw["af3_env"],
        param_space=param_space,
        baseline=raw.get("baseline", {}),
        n_seeds_per_round=int(raw.get("n_seeds_per_round", 20)),
        n_samples_per_seed=int(raw.get("n_samples_per_seed", 5)),
        af3_json_monomer=_resolve(raw.get("af3_json_monomer")),
        rg=raw.get("rg"),
        epi_sasa=raw.get("epi_sasa"),
        gt_cif=_resolve(raw.get("gt_cif")),
        gt_protein_chain=raw.get("gt_protein_chain", "A"),
        gt_peptide_chain=raw.get("gt_peptide_chain", "I"),
        prompt=prompt,
        experiment_info=experiment_info,
        uaa_fraction=float(raw.get("uaa_fraction", 0.0)),
    )

    # Auto-infer com_filter_factor from epi_sasa when not explicitly set in case.json.
    # Explicit value (including null→auto) is honoured; absent key also triggers auto.
    if not _com_ff_explicit:
        epi_sasa = raw.get("epi_sasa")
        if epi_sasa is not None:
            auto_factor = 1.2 if float(epi_sasa) < 40.0 else 1.5
        else:
            auto_factor = 2.0  # fallback: no epi_sasa available yet
        from dataclasses import replace as _replace
        case = _replace(case, scoring=_replace(case.scoring, com_filter_factor=auto_factor))
        return case

    return case
