import json
from types import SimpleNamespace

import pytest

import agent.meta_reviewer as meta_reviewer
from agent.meta_reviewer import (
    COLD_PROPOSE_SYSTEM,
    COLD_START_SYSTEM,
    DIAGNOSE_SYSTEM,
    EVIDENCE_PROFILES,
    NB_OBJECTIVES,
    PROPOSE_SYSTEM,
    propose_tasks,
    _geometry_context_line,
    _system_prompt,
    _validate_params,
)
from agent.state import OptState
from af3_epitope.params import ForceParams
from af3_epitope.runner import _case_default_d0
from cases.schema import ParamBound, _load_param_space


def test_pocket_epi_sasa_is_reference_not_parameter_constraint():
    case = SimpleNamespace(epi_sasa=20.0, param_space={})
    proposed = {
        "eta": 20.0,
        "wclash": 40.0,
        "whs": 12.0,
        "d_approach": 7.5,
        "margin": 1.0,
    }

    validated, _ = _validate_params(proposed, case, "pocket_exploration")

    assert validated["whs"] == 12.0
    assert validated["d_approach"] == 7.5
    assert validated["margin"] == 1.0


def test_physical_wclash_constraint_is_rejected_for_reproposal():
    case = SimpleNamespace(epi_sasa=20.0, param_space={})

    with pytest.raises(ValueError, match="wclash .* must be >= effective eta"):
        _validate_params({"eta": 30.0, "wclash": 10.0}, case, "unsafe_clash")


def test_only_d0_may_be_null():
    case = SimpleNamespace(epi_sasa=20.0, param_space={})

    validated, _ = _validate_params({"d0": None, "tmin": 1.0}, case, "valid_d0")
    assert validated["d0"] is None

    with pytest.raises(ValueError, match="tmin cannot be null; only d0 may be null"):
        _validate_params({"tmin": None}, case, "invalid_tmin")


def test_out_of_bounds_value_is_rejected_with_allowed_range():
    case = SimpleNamespace(
        epi_sasa=20.0,
        param_space={"tmin": ParamBound(min=0.0, max=10.0, default=1.0)},
    )

    with pytest.raises(ValueError, match=r"allowed range \[0, 10\]"):
        _validate_params({"tmin": 20.0}, case, "invalid_tmin")


def test_force_params_never_serialize_required_none_or_nonfinite_values():
    with pytest.raises(ValueError, match="tmin must be a finite number"):
        ForceParams(tmin=None).to_env_dict()
    with pytest.raises(ValueError, match="eta must be finite"):
        ForceParams(eta=float("nan")).to_env_dict()

    env = ForceParams(d0=None).to_env_dict(default_d0=7.25)
    assert env["AF3_EPITOPE_D0"] == "7.25"
    assert "None" not in env.values()


def test_invalid_task_is_reproposed_without_changing_valid_task(monkeypatch):
    diagnosis = "\n".join((
        "## Input complex assessment",
        "input",
        "## Geometry priors",
        "geometry",
        "## Parameter implications",
        "parameters",
        "## Cold-start exploration strategy",
        "strategy",
    ))
    initial = {
        "tasks": [
            {
                "tag": "good",
                "type": "optimization",
                "params": {"eta": 20.0, "wclash": 50.0, "tmin": 1.0},
                "hypothesis_check": {"verdict": "pass"},
            },
            {
                "tag": "bad",
                "type": "exploration",
                "params": {"eta": 20.0, "wclash": 50.0, "tmin": None},
                "hypothesis_check": {"verdict": "pass"},
            },
        ]
    }
    replacement = {
        "tasks": [
            {
                "tag": "bad",
                "type": "exploration",
                "params": {"eta": 25.0, "wclash": 50.0, "tmin": 0.5},
                "hypothesis_check": {"verdict": "pass"},
            }
        ]
    }
    responses = iter((diagnosis, json.dumps(initial), json.dumps(replacement)))
    proposal_messages = []

    def fake_call(client, model, system, user, max_tokens, usage):
        proposal_messages.append(user)
        return next(responses)

    monkeypatch.setattr(meta_reviewer, "make_client", lambda: object())
    monkeypatch.setattr(meta_reviewer, "default_model", lambda: "test-model")
    monkeypatch.setattr(meta_reviewer, "build_cold_start_context", lambda case: "cold context")
    monkeypatch.setattr(meta_reviewer, "_simple_call", fake_call)

    case = SimpleNamespace(param_space={})
    tasks = propose_tasks(
        OptState("test", use_crit_score=False),
        case,
        round_num=1,
        seeds=[1],
        gpus=[0],
        samples_per_seed=1,
    )

    by_tag = {task["tag"]: task for task in tasks}
    assert by_tag["good"]["params"]["tmin"] == 1.0
    assert by_tag["bad"]["params"]["tmin"] == 0.5
    assert "good" in proposal_messages[2]
    assert "frozen" in proposal_messages[2]
    assert "bad.tmin cannot be null" in proposal_messages[2]
    assert sum(task["type"] == "optimization" for task in tasks) == 3
    assert sum(task["type"] == "exploration" for task in tasks) == 2


def test_case_default_d0_is_cyclic_rg_or_linear_five():
    assert _case_default_d0(SimpleNamespace(is_cyclic=True, rg=7.25)) == 7.25
    assert _case_default_d0(SimpleNamespace(is_cyclic=False, rg=7.25)) == 5.0


def test_legacy_linear_param_space_is_upgraded_to_cyclic_ranges():
    legacy = {
        "AF3_EPITOPE_ETA": {"min": 10, "max": 40, "default": 20},
        "AF3_EPITOPE_WCLASH": {"min": 20, "max": 100, "default": 50},
        "d0": {"min": 2, "max": 15, "default": 5},
        "num_diffusion_steps": {"min": 100, "max": 500, "default": 200},
    }

    normalized = _load_param_space(legacy, d0_default=5.0)

    assert set(normalized) == {
        "eta", "d_approach", "d0", "tmin", "whs", "margin",
        "rclash", "wclash", "clash_tmin", "num_diffusion_steps",
    }
    assert normalized["eta"] == ParamBound(0.0, 60.0, 20.0, "float")
    assert normalized["tmin"] == ParamBound(1.0, 40.0, 20.0, "float")
    assert normalized["wclash"] == ParamBound(20.0, 200.0, 80.0, "float")
    assert normalized["clash_tmin"] == ParamBound(5.0, 80.0, 40.0, "float")
    assert normalized["d0"] == ParamBound(2.0, 15.0, 5.0, "float")


def test_all_agent_prompts_receive_authoritative_parameter_contract():
    for base in (COLD_START_SYSTEM, COLD_PROPOSE_SYSTEM, DIAGNOSE_SYSTEM, PROPOSE_SYSTEM):
        prompt = _system_prompt(base, use_crit_score=False)
        assert "wclash` is the maximum norm" in prompt
        assert "`eta=0` disables the entire guidance specification" in prompt
        assert base in prompt


def test_evidence_profiles_keep_gt_default_and_route_nb_prompt():
    assert EVIDENCE_PROFILES == ("ground_truth", "natural_binder")
    gt_prompt = _system_prompt(PROPOSE_SYSTEM, use_crit_score=False)
    nb_prompt = _system_prompt(
        PROPOSE_SYSTEM, use_crit_score=False, evidence_profile="natural_binder"
    )
    assert "This case has a ground-truth epitope" in gt_prompt
    assert "transferred from the interface of a" in nb_prompt
    assert "ground-truth target-peptide" in nb_prompt
    assert "This case has a ground-truth epitope" not in nb_prompt
    assert gt_prompt != nb_prompt


def test_geometry_context_uses_pca_force_and_only_expands_local_on_disagreement():
    consistent = _geometry_context_line(
        {
            "best_pca_signed_depth": 2.0,
            "best_pca_local_normal_angle": 20.0,
            "best_pca_local_side_disagreement": False,
        },
        {"margin": 0.0},
        is_pocket=False,
    )
    assert consistent == (
        "  geometry: force(PCA signed_depth=2.00A, halfspace_violation=0.00A); "
        "PCA/local surface geometry consistent"
    )

    disagreement = _geometry_context_line(
        {
            "best_pca_signed_depth": -2.0,
            "best_local_signed_depth": 3.0,
            "best_local_approach_angle": 30.0,
            "best_pca_local_normal_angle": 70.0,
            "best_pca_local_side_disagreement": True,
        },
        {"margin": 0.0},
        is_pocket=False,
    )
    assert "halfspace_violation=2.00A" in disagreement
    assert "local(depth=3.00A, angle=30.0deg)" in disagreement
    assert "normal_angle=70.0deg,opposite_side" in disagreement


def test_geometry_context_keeps_unfavorable_local_geometry_visible():
    line = _geometry_context_line(
        {
            "best_pca_signed_depth": 2.0,
            "best_local_signed_depth": 4.0,
            "best_local_approach_angle": 63.0,
            "best_pca_local_normal_angle": 19.0,
            "best_pca_local_side_disagreement": False,
        },
        {"margin": -3.0},
        is_pocket=False,
    )

    assert "halfspace_violation=0.00A" in line
    assert "local(depth=4.00A, angle=63.0deg)" in line
    assert "local_off_axis" in line


def test_cold_propose_has_no_tmin_anchor_and_keeps_all_tasks_eligible():
    assert '"tmin": 1.0' not in COLD_PROPOSE_SYSTEM
    assert "verdict` to `pass` for every pre-experimental task" in COLD_PROPOSE_SYSTEM
