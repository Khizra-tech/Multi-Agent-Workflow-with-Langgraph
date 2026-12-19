"""The single shared state object that flows between every node.

Rule of thumb: nodes never talk to each other directly. They read from this
state and return a *partial update*. LangGraph merges the update in, using a
reducer where one is declared (Annotated[..., operator.add]) and plain
overwrite everywhere else.
"""
import operator
from typing import Annotated, Literal, TypedDict


class ReviewState(TypedDict):
    # --- input -----------------------------------------------------------
    task: str                      # what the user asked for

    # --- written by planner ----------------------------------------------
    plan: list[str]                # acceptance criteria the reviewer checks against

    # --- written by worker -----------------------------------------------
    draft: str                     # current attempt (overwritten each revision)

    # --- written by reviewer ---------------------------------------------
    verdict: Literal["pending", "approve", "reject"]
    # ACCUMULATES: every rejection appends one issue. Without the reducer,
    # each rejection would overwrite the last and the worker forgets earlier
    # feedback (see docs/FAILURE_MODE.md).
    feedback: Annotated[list[str], operator.add]
    rejections: int                # how many times the reviewer has said no

    # --- control ---------------------------------------------------------
    max_revisions: int             # worker retries allowed before escalation
    status: Literal["running", "approved", "escalated"]

    # --- observability -----------------------------------------------------
    trace: Annotated[list[str], operator.add]   # human-readable log of hops
