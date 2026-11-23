# tests/test_state.py
from agent.state import StructureRecord, OptState, CandidateRecord

def _s(tag, rnd, rank, crit, recall, clash_low=0.98):
    return StructureRecord(sample="seed-1_sample-0", tag=tag, round_num=rnd,
                           params={"eta": 25.0}, rank_score=rank, crit_score=crit,
                           epitope_recall=recall, clash_low=clash_low)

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


def _c(tag, rnd, rank, crit, recall):
    return CandidateRecord(tag=tag, params={"eta":25.0},
        summary={"representative_sample":"seed-1_sample-0",
                 "representative_selection_score":0.5,
                 "representative_rank_score":rank,"n_valid":2,
                 "representative_crit_score":crit,
                 "representative_epitope_recall":recall,
                 "representative_clash_low":0.99,"n_total":2},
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


def test_candidate_refresh_uses_one_real_structure_vector():
    state = OptState("x", use_crit_score=False)
    candidate = _c("a", 1, 0.99, 0.0, 0.99)
    state.candidates.append(candidate)
    high_rank = _s("a", 1, 0.90, 0.0, 0.10, clash_low=0.90)
    high_rank.sample = "high-rank"
    high_recall = _s("a", 1, 0.40, 0.0, 0.90, clash_low=0.80)
    high_recall.sample = "high-recall"
    state.add_structures([high_rank, high_recall])

    state.refresh_candidate_representatives()

    assert candidate.representative_sample == "high-recall"
    assert candidate.representative_rank_score == high_recall.rank_score
    assert candidate.representative_epitope_recall == high_recall.epitope_recall
    assert candidate.representative_clash_low == high_recall.clash_low


def test_candidate_refresh_uses_sar_profile_when_enabled():
    state = OptState("x", use_crit_score=True)
    candidate = _c("a", 1, 0.0, 0.0, 0.0)
    state.candidates.append(candidate)
    high_rank = _s("a", 1, 0.90, 0.10, 0.50, clash_low=0.90)
    high_rank.sample = "high-rank"
    high_crit = _s("a", 1, 0.50, 0.90, 0.50, clash_low=0.90)
    high_crit.sample = "high-crit"
    state.add_structures([high_rank, high_crit])

    state.refresh_candidate_representatives()

    assert candidate.representative_sample == "high-crit"
    assert candidate.representative_crit_score == high_crit.crit_score
