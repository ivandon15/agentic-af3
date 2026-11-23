import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import prediction_integrity as integrity
from af3_epitope import runner
from af3_epitope.params import ForceParams


def write_samples(root, seeds=(1, 2)):
    for seed in seeds:
        path = root / "case" / f"seed-{seed}_sample-0"
        path.mkdir(parents=True, exist_ok=True)
        for suffix in ("model.cif", "confidences.json", "summary_confidences.json"):
            (path / f"case_{suffix}").write_text("{}")


def test_integrity_rejects_missing_seed_confidence_and_duplicate_attempt(tmp_path):
    write_samples(tmp_path, (1,))
    assert not integrity.prediction_complete(tmp_path, [1,2], 1)
    write_samples(tmp_path, (2,))
    assert integrity.prediction_complete(tmp_path, [1,2], 1)
    confidence = tmp_path / "case/seed-2_sample-0/case_confidences.json"
    confidence.write_text("")
    assert not integrity.prediction_complete(tmp_path, [1,2], 1)
    confidence.write_text("{}")
    extra = tmp_path / "case_timestamp/seed-1_sample-0"
    extra.mkdir(parents=True)
    for suffix in ("model.cif", "confidences.json", "summary_confidences.json"):
        (extra / f"case_{suffix}").write_text("{}")
    assert not integrity.prediction_complete(tmp_path, [1,2], 1)


def test_retry_preserves_failed_attempt_and_keeps_only_complete_pool(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_AF3_MAX_ATTEMPTS", "3")
    monkeypatch.setenv("AGENT_AF3_RETRY_DELAY", "0")
    calls = []
    def fake(case, params, seeds, output_dir, **kwargs):
        calls.append(1)
        write_samples(output_dir, (1,) if len(calls)==1 else (1,2))
        return output_dir, 1 if len(calls)==1 else 0
    monkeypatch.setattr(integrity, "run_guided_af3", fake)
    root = tmp_path / "proposal"
    assert integrity.run_complete_af3(None,None,[1,2],root,num_diffusion_samples=1)==(root,0)
    assert len(calls)==2
    assert len(list((tmp_path/".failed_attempts").iterdir()))==1
    assert integrity.prediction_complete(root,[1,2],1)


def test_persistent_failure_raises_even_when_exit_code_is_zero(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_AF3_MAX_ATTEMPTS", "2")
    monkeypatch.setenv("AGENT_AF3_RETRY_DELAY", "0")
    monkeypatch.setattr(integrity,"run_guided_af3",lambda *a,**kw:(tmp_path,0))
    with pytest.raises(RuntimeError, match="incomplete after 2 attempts"):
        integrity.run_complete_af3(None,None,[1,2],tmp_path,num_diffusion_samples=1)


def test_runner_passes_space_path_as_one_argument_and_cleans_tempfile(tmp_path, monkeypatch):
    input_path=tmp_path/"input.json"
    input_path.write_text(json.dumps({
        "name": "case",
        "sequences": [
            {"protein": {"id": "A", "sequence": "AA"}},
            {"protein": {"id": "B", "sequence": "GG"}},
        ],
    }))
    case=SimpleNamespace(case_id="case",af3_json=str(input_path),epitope_residues=[[1,1]],pep_asym_id=2,
                         epi_asym_ids=[1],rec_chains=[1],is_cyclic=False,rg=None,
                         af3_env="af3",af3_path="/path with space/run.py")
    for key in ("AF3_INPUT_DIR","AF3_INPUT_JSON","AF3_ENV","AF3_PATH"):
        monkeypatch.delenv(key,raising=False)
    output=tmp_path/"proposal with spaces"
    temporary=[]
    def fake(cmd,**kwargs):
        assert isinstance(cmd,list)
        assert f"--output_dir={output}" in cmd
        assert "/path with space/run.py" in cmd
        assert not kwargs.get("shell",False)
        temporary.append(Path(next(x.split("=",1)[1] for x in cmd if x.startswith("--json_path="))))
        assert json.loads(temporary[0].read_text())["modelSeeds"]==[1,2]
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(runner.subprocess,"run",fake)
    runner.run_guided_af3(case,ForceParams(),[1,2],output,num_diffusion_samples=1)
    assert not temporary[0].exists()


def test_strict_round_does_not_checkpoint_or_advance_after_task_failure(tmp_path, monkeypatch):
    from agent import orchestrator
    monkeypatch.setenv("AGENT_STRICT_AF3", "1")
    proposed_rounds = []
    def propose(**kwargs):
        proposed_rounds.append(kwargs["round_num"])
        return [{"tag":"failed_task", "type":"optimization"}]
    def fail(task):
        raise RuntimeError("AF3 retries exhausted")
    monkeypatch.setattr(orchestrator,"propose_tasks",propose)
    monkeypatch.setattr(orchestrator,"run_task",fail)
    with pytest.raises(RuntimeError,match="Round 1 incomplete"):
        orchestrator.run(SimpleNamespace(case_id="case",sar_weights={}),n_rounds=5,
                         agent_seeds=[1,2],vanilla_seeds=[1],gpus=[0],runs_dir=tmp_path,
                         skip_baseline=True,n_optimization=1,n_exploration=0)
    assert proposed_rounds == [1]
    assert not (tmp_path/"state.json").exists()
    assert not (tmp_path/"final_report.md").exists()
