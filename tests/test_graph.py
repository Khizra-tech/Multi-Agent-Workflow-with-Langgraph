import pytest
from langgraph.errors import GraphRecursionError

from workflow import build_graph, initial_state


def run(**kw):
    max_rev = kw.pop("max_revisions", 2)
    return build_graph(**kw).invoke(initial_state("Test task", max_rev), {"recursion_limit": 25})


def test_happy_path_approves_after_two_rejections():
    s = run()
    assert s["status"] == "approved"
    assert s["rejections"] == 2
    assert len(s["feedback"]) == 2            # reducer accumulated both issues


def test_reviewer_edge_actually_loops_back_to_worker():
    s = run()
    workers = [t for t in s["trace"] if t.startswith("worker")]
    assert len(workers) == 3                  # initial draft + 2 revisions


def test_third_rejection_escalates_instead_of_looping():
    s = run(worker_memory="latest")
    assert s["status"] == "escalated"
    assert s["rejections"] == 3               # max_revisions=2, so the 3rd 'no' ends it
    assert s["draft"]                         # best effort is kept, not thrown away


def test_zero_budget_escalates_on_first_rejection():
    s = run(max_revisions=0)
    assert s["status"] == "escalated"
    assert s["rejections"] == 1


def test_counter_in_router_never_terminates():
    with pytest.raises(GraphRecursionError):
        run(worker_memory="latest", buggy_counter=True)
