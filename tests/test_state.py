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
