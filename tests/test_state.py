# tests/test_state.py
from agent.state import StructureRecord, OptState, CandidateRecord

def _s(tag, rnd, rank, crit, pocket, clash_low=0.98):
    return StructureRecord(sample="seed-1_sample-0", tag=tag, round_num=rnd,
                           params={"eta": 25.0}, rank_score=rank, crit_score=crit,
                           pocket_coverage=pocket, clash_low=clash_low)

def test_structure_dominates():
    assert _s("a",1,0.8,0.9,0.7).dominates(_s("b",1,0.6,0.7,0.5))
    assert not _s("b",1,0.6,0.7,0.5).dominates(_s("a",1,0.8,0.9,0.7))

def test_structure_no_domination_on_tradeoff():
    a = _s("a", 1, 0.9, 0.3, 0.5)
    b = _s("b", 1, 0.3, 0.9, 0.5)
    assert not a.dominates(b) and not b.dominates(a)

def test_structure_no_domination_when_equal():
    a = _s("a", 1, 0.8, 0.9, 0.7)
    assert not a.dominates(a)


def _c(tag, rnd, rank, crit, pocket):
    return CandidateRecord(tag=tag, params={"eta":25.0},
        summary={"rank_best":rank,"n_valid":2,"crit_score_best":crit,
                 "pocket_coverage_best":pocket,"clash_atom_frac_best":0.01,"n_total":2},
        round_num=rnd, output_dir="/tmp/test")

def test_structure_pool_accumulates():
    state = OptState("x")
    state.add_structures([_s("a",1,0.8,0.9,0.7), _s("b",1,0.5,0.6,0.4)])
    assert len(state.structures) == 2

def test_structure_pareto_front():
    state = OptState("x")
    state.add_structures([_s("a",1,0.8,0.9,0.7), _s("b",1,0.5,0.6,0.4), _s("c",1,0.95,0.2,0.3)])
    tags = {s.tag for s in state.structure_pareto_front()}
    assert "a" in tags and "c" in tags and "b" not in tags

def test_structure_front_accumulates_across_rounds():
    state = OptState("x")
    state.add_structures([_s("r1",1,0.7,0.8,0.6)])
    state.add_structures([_s("r2",2,0.65,0.85,0.55)])
    assert len(state.structure_pareto_front()) == 2

def test_hypervolume_increases():
    state = OptState("x")
    state.add_structures([_s("a",1,0.5,0.5,0.5)])
    hv1 = state.structure_hypervolume()
    state.add_structures([_s("b",2,0.8,0.8,0.8)])
    hv2 = state.structure_hypervolume()
    assert hv2 > hv1

def test_tag_front_contributions():
    state = OptState("x")
    # two "good" structures trade off: first has better rank, second has better crit
    state.add_structures([_s("good",1,0.9,0.5,0.7), _s("good",1,0.5,0.9,0.7), _s("bad",1,0.4,0.4,0.3)])
    c = state.tag_front_contributions()
    assert c["good"] == 2 and c.get("bad",0) == 0

def test_json_roundtrip_preserves_structures():
    import tempfile, os
    state = OptState("x")
    state.add_structures([_s("a",1,0.8,0.9,0.7)])
    state.update(_c("a",1,0.8,0.9,0.7))
    with tempfile.NamedTemporaryFile(suffix=".json",delete=False) as f:
        path = f.name
    state.save(path)
    loaded = OptState.load(path)
    os.unlink(path)
    assert len(loaded.structures) == 1 and loaded.structures[0].tag == "a"
