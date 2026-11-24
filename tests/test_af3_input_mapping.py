import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from af3_epitope import runner
from af3_epitope.params import ForceParams
from agent.meta_reviewer import build_cold_start_context
from cases.schema import load_case, validate_af3_chain_mapping


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "7uxk_B"


def test_example_and_multichain_af3_input_are_valid():
    case = load_case(EXAMPLE)
    input_path = EXAMPLE / "input.json"
    validate_af3_chain_mapping(case, json.loads(input_path.read_text()), input_path)

    sequences = [
        {"protein": {"id": ["A", "B"], "sequence": "AA"}},
        {"protein": {"id": "C", "sequence": "GG"}},
        {"ligand": {"id": "D", "ccdCodes": ["WHL"]}},
    ]
    multichain = replace(case, rec_chains=[1, 2], pep_asym_id=3, epi_asym_ids=[2],
                         epitope_residues=[[2, 2]])
    validate_af3_chain_mapping(multichain, {"sequences": sequences}, input_path)


@pytest.mark.parametrize(("changes", "message"), [
    ({"pep_asym_id": 1}, "separate from"),
    ({"pep_asym_id": 3}, "must be a protein"),
    ({"rec_chains": [1, 1]}, "distinct receptor chains"),
    ({"epi_asym_ids": [2]}, "subset of rec_chains"),
    ({"epitope_residues": [[2, 1]]}, "not in epi_asym_ids"),
    ({"epitope_residues": [[1, 0]]}, "residue 0 is outside"),
    ({"epitope_residues": [[1, 300]]}, "residue 300 is outside"),
    ({"epitope_residues": []}, "at least one receptor site residue"),
])
def test_invalid_roles_and_site_fail_preflight(changes, message):
    case = replace(load_case(EXAMPLE), **changes)
    input_path = EXAMPLE / "input.json"
    with pytest.raises(ValueError, match=message):
        validate_af3_chain_mapping(case, json.loads(input_path.read_text()), input_path)


def test_reordered_af3_chains_fail_preflight_and_vanilla_allows_empty_site():
    case = replace(load_case(EXAMPLE), epi_asym_ids=[], epitope_residues=[])
    input_path = EXAMPLE / "input.json"
    af3_input = json.loads(input_path.read_text())
    validate_af3_chain_mapping(case, af3_input, input_path, require_site=False)
    af3_input["sequences"][:2] = reversed(af3_input["sequences"][:2])
    with pytest.raises(ValueError, match="position 1: expected A, got 'B'"):
        validate_af3_chain_mapping(case, af3_input, input_path, require_site=False)


@pytest.mark.parametrize(("field", "value", "message"), [
    ("epi_asym_ids", None, "missing required fields:.*epi_asym_ids"),
    ("pep_asym_id", 2.7, "pep_asym_id must use integers"),
    ("epitope_residues", [[1, True]], "epitope_residues must use integers"),
])
def test_invalid_chain_fields_produce_case_validation_error(tmp_path, field, value, message):
    path = tmp_path / "case.json"
    data = json.loads((EXAMPLE / "case.json").read_text())
    if value is None:
        del data[field]
    else:
        data[field] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=message):
        load_case(path)


@pytest.mark.parametrize("directory_override", [False, True])
def test_cold_start_and_prediction_use_the_same_input(tmp_path, monkeypatch, directory_override):
    case = load_case(EXAMPLE)
    data = json.loads((EXAMPLE / "input.json").read_text())
    sequence = "Y" * 299
    data["sequences"][0]["protein"]["sequence"] = sequence
    input_path = tmp_path / f"{case.case_id}.json"
    input_path.write_text(json.dumps(data))
    if directory_override:
        monkeypatch.setenv("AF3_INPUT_DIR", str(tmp_path))
    else:
        monkeypatch.delenv("AF3_INPUT_DIR", raising=False)
        case = replace(case, af3_json=str(input_path))
    assert sequence in build_cold_start_context(case)

    seen = []
    def fake_af3(cmd, **kwargs):
        path = Path(next(arg.split("=", 1)[1] for arg in cmd if arg.startswith("--json_path=")))
        seen.append(json.loads(path.read_text())["sequences"][0]["protein"]["sequence"])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", fake_af3)
    runner.run_guided_af3(case, ForceParams(), [1], tmp_path / "output")
    assert seen == [sequence]


def test_preparation_reads_the_af3_top_ranked_model_and_persists_values(tmp_path, monkeypatch):
    from scoring import metrics

    case = replace(load_case(EXAMPLE), rg=None, epi_sasa=None)
    case_path = tmp_path / "case.json"
    case_path.write_text(json.dumps({"other": "unchanged"}))
    selected = []

    def fake_vanilla(case, output_dir, **kwargs):
        assert kwargs["seeds"] == (1, 2)
        assert kwargs["num_diffusion_samples"] == 2
        fold = output_dir / "fold"
        sample = fold / "seed-1_sample-0"
        sample.mkdir(parents=True)
        (sample / "fold_seed-1_sample-0_model.cif").write_text("sample")
        (fold / "fold_model.cif").write_text("top")
        (fold / "fold_ranking_scores.csv").write_text("seed,sample,ranking_score\n2,0,0.94\n")
        return output_dir, 0

    def compute_rg(path, peptide_chain):
        assert peptide_chain == "B"
        selected.append(Path(path).read_text())
        return 4.5678

    def compute_sasa(path, receptor_chains, site):
        assert receptor_chains == {"A"}
        assert site
        selected.append(Path(path).read_text())
        return 42.123

    monkeypatch.setattr(runner, "run_vanilla_complex", fake_vanilla)
    monkeypatch.setattr(metrics, "compute_rg", compute_rg)
    monkeypatch.setattr(runner, "_compute_epi_sasa", compute_sasa)
    updated = runner.init_case(case, tmp_path / "prep", case_json_path=case_path,
                               seeds=(1, 2), num_diffusion_samples=2)
    assert selected == ["top", "top"]
    assert updated.rg == 4.5678 and updated.epi_sasa == 42.123
    assert json.loads(case_path.read_text()) == {"other": "unchanged", "rg": 4.5678, "epi_sasa": 42.12}


@pytest.mark.parametrize(("exit_code", "error"), [
    (1, "initialization failed with exit code 1"),
    (0, "Expected one AF3 ranking table, found 0"),
])
def test_incomplete_preparation_does_not_reuse_stale_results_or_rewrite_case(
    tmp_path, monkeypatch, exit_code, error
):
    prep = tmp_path / "prep"
    old = prep / "old"
    old.mkdir(parents=True)
    (old / "stale_ranking_scores.csv").touch()
    (old / "stale_model.cif").write_text("stale")
    case_path = tmp_path / "case.json"
    case_path.write_text("{}")

    monkeypatch.setattr(runner, "run_vanilla_complex",
                        lambda case, output_dir, **kwargs: (output_dir, exit_code))
    with pytest.raises(RuntimeError, match=error):
        runner.init_case(load_case(EXAMPLE), prep, case_json_path=case_path)
    assert case_path.read_text() == "{}"


@pytest.mark.parametrize(("cyclic", "sasa", "expected"), [
    (False, 40, (20, 5, 10, 10, 0, 80)),
    (False, 39.99, (20, 5, 10, 10, -5, 80)),
    (True, 40, (25, 6, 15, 10, 0, 50)),
    (True, 39.99, (25, 6, 0, 0, -5, 50)),
])
def test_table_s3_branches(cyclic, sasa, expected):
    case = replace(load_case(EXAMPLE), is_cyclic=cyclic, rg=6.0, epi_sasa=sasa)
    branch, params = runner.table_s3_parameters(case)
    assert branch.endswith("exposed" if sasa == 40 else "low_sasa")
    assert (params.eta, params.d0, params.d_approach, params.whs, params.margin, params.wclash) == expected
    assert (params.tmin, params.rclash, params.clash_tmin) == (3, 2.5, 40)


@pytest.mark.parametrize(("flags", "task_mix"), [
    (["--rounds", "2", "--structures-per-round", "16"], (4, 4)),
    (["--run-config", "examples/paper/shared-search.json", "--rounds", "2"], (2, 6)),
])
def test_agent_cli_uses_round_budget_and_paper_config(tmp_path, monkeypatch, flags, task_mix):
    import runpy
    import sys

    from agent import meta_reviewer

    example = load_case(EXAMPLE)
    calls = []

    def propose(**kwargs):
        counts = (kwargs["n_optimization"], kwargs["n_exploration"])
        calls.append((kwargs["round_num"], counts, tuple(kwargs["seeds"]), kwargs["samples_per_seed"]))
        return [
            {"type": kind, "tag": f"{kind}_{i}"}
            for kind, count in zip(("optimization", "exploration"), counts, strict=True)
            for i in range(count)
        ]

    monkeypatch.delenv("AF3_INPUT_DIR", raising=False)
    monkeypatch.setenv("AGENT_STRICT_AF3", "0")
    monkeypatch.setattr(meta_reviewer, "propose_tasks", propose)
    monkeypatch.setattr(sys, "argv", ["orchestrator", "--case", str(EXAMPLE / "case.json"),
                     "--runs-dir", str(tmp_path), "--dry-run", *flags])
    # Run the CLI without submitting LLM calls or AF3 jobs.
    monkeypatch.delitem(sys.modules, "agent.orchestrator", raising=False)
    runpy.run_module("agent.orchestrator", run_name="__main__")
    assert calls == [(1, task_mix, (1, 2), 1), (2, task_mix, (1, 2), 1)]


def test_agent_cli_prepares_missing_reference_features_before_proposing(tmp_path, monkeypatch):
    import runpy
    import sys

    from agent import meta_reviewer

    case_path = tmp_path / "case.json"
    raw = json.loads((EXAMPLE / "case.json").read_text())
    raw.pop("rg")
    raw.pop("epi_sasa")
    raw["af3_json"] = str(EXAMPLE / "input.json")
    case_path.write_text(json.dumps(raw))

    def prepare(case, output_dir, *, case_json_path, **kwargs):
        assert case.rg is None and case.epi_sasa is None
        assert case_json_path == case_path
        case_json_path.write_text(json.dumps(dict(raw, rg=6.0, epi_sasa=42.0)))

    def propose(**kwargs):
        assert kwargs["case"].rg == 6.0
        assert kwargs["case"].epi_sasa == 42.0
        raise RuntimeError("test reached the first LLM stage")

    monkeypatch.delenv("AF3_INPUT_DIR", raising=False)
    monkeypatch.setattr(runner, "init_case", prepare)
    monkeypatch.setattr(meta_reviewer, "propose_tasks", propose)
    monkeypatch.setattr(sys, "argv", ["orchestrator", "--case", str(case_path),
                     "--runs-dir", str(tmp_path / "run"), "--skip-baseline"])
    monkeypatch.delitem(sys.modules, "agent.orchestrator", raising=False)
    with pytest.raises(RuntimeError, match="test reached the first LLM stage"):
        runpy.run_module("agent.orchestrator", run_name="__main__")


def test_relative_external_resources_follow_original_af3_input_directory(tmp_path, monkeypatch):
    input_dir = tmp_path / "prepared inputs"
    resources = input_dir / "support"
    resources.mkdir(parents=True)
    filenames = ("one.a3m", "paired.a3m", "template.cif", "rna.a3m", "components.cif")
    for filename in filenames:
        (resources / filename).write_text("test resource")
    data = {
        "sequences": [
            {"protein": {"id": "A", "sequence": "AA", "unpairedMsaPath": "support/one.a3m",
                         "pairedMsaPath": "support/paired.a3m",
                         "templates": [{"mmcifPath": "support/template.cif"}]}},
            {"protein": {"id": "B", "sequence": "GG", "unpairedMsa": ""}},
            {"rna": {"id": "C", "sequence": "AU", "unpairedMsaPath": "support/rna.a3m"}},
            {"protein": {"id": "D", "sequence": "QQ", "pairedMsaPath": "gs://bucket/paired.a3m",
                         "unpairedMsaPath": str(resources / "one.a3m")}},
        ],
        "userCCDPath": "support/components.cif",
    }
    example = load_case(EXAMPLE)
    input_path = input_dir / f"{example.case_id}.json"
    input_path.write_text(json.dumps(data))
    case = replace(example, epitope_residues=[[1, 1]])
    monkeypatch.setenv("AF3_INPUT_DIR", str(input_dir))

    def fake_af3(cmd, **kwargs):
        temp = Path(next(arg.split("=", 1)[1] for arg in cmd if arg.startswith("--json_path=")))
        payload = json.loads(temp.read_text())
        a, b, c, d = payload["sequences"]
        assert a["protein"]["unpairedMsaPath"] == str(resources / "one.a3m")
        assert a["protein"]["pairedMsaPath"] == str(resources / "paired.a3m")
        assert a["protein"]["templates"][0]["mmcifPath"] == str(resources / "template.cif")
        assert b["protein"]["unpairedMsa"] == ""
        assert c["rna"]["unpairedMsaPath"] == str(resources / "rna.a3m")
        assert d["protein"]["pairedMsaPath"] == "gs://bucket/paired.a3m"
        assert d["protein"]["unpairedMsaPath"] == str(resources / "one.a3m")
        assert payload["userCCDPath"] == str(resources / "components.cif")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", fake_af3)
    runner.run_guided_af3(case, ForceParams(), [1], tmp_path / "out")
    assert json.loads(input_path.read_text()) == data


def test_missing_relative_resource_fails_before_af3(tmp_path, monkeypatch):
    from cases.schema import read_af3_input

    path = tmp_path / "input.json"
    path.write_text(json.dumps({"sequences": [{"protein": {"unpairedMsaPath": "missing.a3m"}}]}))
    monkeypatch.delenv("AF3_INPUT_DIR", raising=False)
    case = replace(load_case(EXAMPLE), af3_json=str(path))
    with pytest.raises(FileNotFoundError, match=r"sequences\[0\]\.protein\.unpairedMsaPath.*missing\.a3m"):
        read_af3_input(case)


def test_checkpoint_keeps_input_fingerprint_and_accepts_reordered_pocket(tmp_path):
    from agent.orchestrator import _run_input, _validate_resume_input
    from agent.state import OptState

    case = load_case(EXAMPLE)
    data = json.loads((EXAMPLE / "input.json").read_text())
    path = tmp_path / "state.json"
    checkpoint = OptState(case.case_id)
    checkpoint.run_input = _run_input(case, data)
    checkpoint.save(path)

    copy = replace(case, epitope_residues=list(reversed(case.epitope_residues)))
    reordered_json = dict(reversed(list(data.items())))
    same_input = _run_input(copy, reordered_json)
    assert OptState.load(path).run_input == same_input
    _validate_resume_input(path, case.case_id, same_input)


@pytest.mark.parametrize(("change", "message"), [
    ("case_id", "Resume case_id differs"),
    ("pocket", "Pocket or chain mapping differs"),
    ("af3_json", "AF3 input differs"),
    ("external_msa", "AF3 input differs"),
    ("legacy", "older checkpoint has no input fingerprint"),
])
def test_resume_rejects_changed_or_unverifiable_input(tmp_path, change, message):
    from agent.orchestrator import _run_input, _validate_resume_input
    from agent.state import OptState

    case = load_case(EXAMPLE)
    data = json.loads((EXAMPLE / "input.json").read_text())
    resource = tmp_path / "receptor.a3m"
    resource.write_text("original MSA")
    data["sequences"][0]["protein"]["unpairedMsaPath"] = str(resource)
    state = OptState(case.case_id)
    if change != "legacy":
        state.run_input = _run_input(case, data)
    checkpoint = tmp_path / "state.json"
    state.save(checkpoint)

    if change == "case_id":
        case = replace(case, case_id="another-case")
    elif change == "pocket":
        case = replace(case, epitope_residues=case.epitope_residues[:-1])
    elif change == "af3_json":
        data["sequences"][0]["protein"]["sequence"] = "A" * 299
    elif change == "external_msa":
        resource.write_text("different MSA at the same path")

    with pytest.raises(ValueError, match=message):
        _validate_resume_input(checkpoint, case.case_id, _run_input(case, data))
