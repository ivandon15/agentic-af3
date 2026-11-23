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
