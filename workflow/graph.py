"""planner -> worker -> reviewer, with the reviewer able to send work back.

                 ┌──────── reject & rejections <= max ────────┐
                 v                                             │
 START -> planner -> worker -> reviewer --approve--> finalize -> END
                                   │
                                   └── reject & rejections > max --> escalate -> END
"""
from typing import Literal

from langgraph.graph import END, START, StateGraph

from .llms import MockLLM
from .state import ReviewState


def initial_state(task: str, max_revisions: int = 2) -> ReviewState:
    return {
        "task": task,
        "plan": [],
        "draft": "",
        "verdict": "pending",
        "feedback": [],
        "rejections": 0,
        "max_revisions": max_revisions,
        "status": "running",
        "trace": [],
    }


def build_graph(llm=None, worker_memory: str = "full", buggy_counter: bool = False):
    """
    worker_memory : "full"   – worker sees ALL accumulated feedback (correct)
                    "latest" – worker sees only the newest issue (reproduces the failure mode)
    buggy_counter : increment the rejection counter inside the router instead of a node.
                    Router writes are discarded, so the cap never trips (second failure mode).
    """
    llm = llm or MockLLM()

    # ---------------------------------------------------------------- nodes
    def planner(state: ReviewState) -> dict:
        plan = llm.plan(state["task"])
        return {"plan": plan, "trace": [f"planner  → {len(plan)} acceptance criteria"]}

    def worker(state: ReviewState) -> dict:
        visible = state["feedback"] if worker_memory == "full" else state["feedback"][-1:]
        draft = llm.write(state["task"], state["plan"], visible, state["draft"])
        attempt = state["rejections"] + 1
        return {"draft": draft, "trace": [f"worker   → draft #{attempt} (saw {len(visible)} feedback item(s))"]}

    def reviewer(state: ReviewState) -> dict:
        verdict, issue = llm.review(state["task"], state["plan"], state["draft"])
        update: dict = {"verdict": verdict}
        if verdict == "reject":
            update["feedback"] = [issue]          # appended via reducer
            if not buggy_counter:
                update["rejections"] = state["rejections"] + 1
            update["trace"] = [f"reviewer → REJECT: {issue}"]
        else:
            update["trace"] = ["reviewer → APPROVE"]
        return update

    def finalize(state: ReviewState) -> dict:
        return {"status": "approved", "trace": ["finalize → done"]}

    def escalate(state: ReviewState) -> dict:
        # Fail loudly but usefully: keep the best draft and say what's unresolved.
        note = "" if state["draft"].strip() else " (WARNING: draft is empty)"
        return {
            "status": "escalated",
            "trace": [f"escalate → handing to a human after {state['rejections']} rejections; "
                      f"last issue: {state['feedback'][-1]}{note}"],
        }

    # ------------------------------------------------- the interesting edge
    def route_after_review(state: ReviewState) -> Literal["finalize", "worker", "escalate"]:
        if state["verdict"] == "approve":
            return "finalize"
        if buggy_counter:
            # BUG (on purpose): routers can only *choose*, not *write*.
            # This mutation is thrown away, so rejections stays 0 forever.
            state["rejections"] += 1
        if state["rejections"] > state["max_revisions"]:
            return "escalate"
        return "worker"

    # ---------------------------------------------------------------- wiring
    g = StateGraph(ReviewState)
    g.add_node("planner", planner)
    g.add_node("worker", worker)
    g.add_node("reviewer", reviewer)
    g.add_node("finalize", finalize)
    g.add_node("escalate", escalate)

    g.add_edge(START, "planner")
    g.add_edge("planner", "worker")
    g.add_edge("worker", "reviewer")
    g.add_conditional_edges(
        "reviewer",
        route_after_review,
        {"finalize": "finalize", "worker": "worker", "escalate": "escalate"},
    )
    g.add_edge("finalize", END)
    g.add_edge("escalate", END)
    return g.compile()
