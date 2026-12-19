# Failure mode: the reviewer loop that never converges

## Summary

A review loop has two separate jobs: **make the work better** and **guarantee it stops**.
I found ways to break each one. The first (feedback amnesia) is caught by the revision cap.
The second (a counter that never moves) removes the cap, so the first bug becomes an
infinite loop.

## 1. Feedback amnesia → oscillation

**Setup.** The reviewer reports one issue per round (the most important unmet criterion),
which is how real reviewers and LLM judges usually behave. The worker revises.

**Bug.** The worker only receives the *latest* feedback (`--amnesia`). This is what you get
by default if `feedback` is a plain `list[str]` in the state schema: each reviewer update
overwrites the previous one instead of appending.

**Trace** (`python run.py --amnesia`):

```
worker   → draft #1 (saw 0 feedback item(s))
reviewer → REJECT: Missing: Has a '## Summary' section
worker   → draft #2 (saw 1 feedback item(s))     ← adds Summary
reviewer → REJECT: Missing: Has a '## Example' section
worker   → draft #3 (saw 1 feedback item(s))     ← adds Example, DROPS Summary
reviewer → REJECT: Missing: Has a '## Summary' section
escalate → handing to a human after 3 rejections
```

Fixing issue B reintroduces issue A. Given more budget it alternates A, B, A, B forever.
Every individual step looks reasonable; only the sequence shows the problem. The
reviewer never repeats itself within one round, so nothing looks wrong locally.

**Why it matters with real models.** The mock rewrites from scratch, which makes the bug
deterministic. With Claude the worker also sees its previous draft, so the regression is
intermittent rather than guaranteed. It shows up most when a later piece of feedback
conflicts with, or crowds out, an earlier one (e.g. "make it shorter" undoing "add an
example"). Intermittent is worse: it passes casual testing.

**Fix.** Declare the reducer: `feedback: Annotated[list[str], operator.add]`. The worker now
sees the full history and the same run is approved on draft #3. A stronger version would
have the reviewer re-check all earlier issues explicitly, not just the plan.

## 2. Counter in the router → no termination

**Bug.** Incrementing `rejections` inside `route_after_review` instead of in the reviewer
node (`--buggy-counter`). It reads naturally ("count the rejection where we decide what to
do about it") but LangGraph routers can only *choose* the next node. Writes to state
inside them are discarded. `rejections` stays at 0, so `rejections > max_revisions` is never
true.

**Trace** (`python run.py --amnesia --buggy-counter`):

```
💥 GraphRecursionError: Recursion limit of 25 reached
```

On its own this bug is invisible: with a worker that converges, the run is approved before
the counter matters, and every test of the happy path passes. Combined with bug 1, the
only thing that stops the loop is LangGraph's global `recursion_limit`. The run then crashes
with no result and no escalation, after spending ~12 worker+reviewer calls of tokens.

**Fix.** All state changes happen in nodes. Routers are pure functions of state. A test
(`test_counter_in_router_never_terminates`) pins this behaviour.

## 3. Silent empty output → escalation with nothing to escalate (found on a real model)

**Observed.** Running against Groq (`openai/gpt-oss-20b`) with `--max-revisions 0`:

```
planner  → 5 acceptance criteria
worker   → draft #1 (saw 0 feedback item(s))
reviewer → REJECT: Missing title line
escalate → handing to a human after 1 rejections; last issue: Missing title line

status=escalated  rejections=1

--- final draft ---
(empty)
```

The worker returned an **empty string**. Nothing in the pipeline treated that as an
error. The reviewer then rejected it with a misleading issue ("missing title line" rather
than "no output"), and `escalate` handed a human an empty draft. The graph behaved
correctly, but the *claim* that escalation keeps the best draft was hollow: there was
no draft.

**Likely cause (to confirm).** gpt-oss is a reasoning model. If it spends its whole output
budget reasoning, the visible reply can come back empty (`finish_reason=length`). The
mock can't produce this, so only a real model run exposed it.

**Why it is dangerous.** The failure is silent and gets relabelled as a quality problem.
In a longer budget the worker would be asked to "add a title" to nothing, burning
revisions on a problem that isn't about the content.

**Fixes made.**
- The LLM layer retries once on an empty reply, then raises a clear error that
  includes the model name and `finish_reason`.
- A larger output budget (`max_tokens=4096`) so reasoning models have room to answer.
- `escalate` now flags an empty draft in the trace.

**Lesson.** Validate agent *outputs* at the boundary, not just their quality downstream.
A reviewer judges content; it should not be the component that discovers there is none.

## 4. Prompt scaffolding leaks into the deliverable, and the reviewer approves it (real model)

**Observed.** `llama`-class and gpt-oss runs on Groq were approved first time, with zero
rejections. One approved draft (`allam-2-7b`) ended with this line:

```
Reviewer feedback: (none yet)
```

That text came from my own worker prompt (a "Reviewer feedback so far: (none yet)"
placeholder). The model copied the scaffolding into the deliverable, and the reviewer
approved it because none of the planner's criteria said "no extra text".

**Why it matters.** A reviewer only enforces what the plan writes down. Anything the
planner did not think of passes, including a leaked prompt. The planner and reviewer here
are the same kind of model, so they share the same blind spots.

**Related observations from the same real runs.**
- Across several real runs the reviewer rejected almost nothing. The loop-back edge, the
  interesting part of the graph, barely fired with capable models. It only fired
  reliably with the mock, which is why the tests use the mock.
- With `allam-2-7b`, the task asked for exactly 45 words and 2 cons. The approved draft
  had 3 cons and roughly 37 words. The reviewer approved it, so a weak model reviewing its
  own output is not a reliable gate. Approval meant "looks plausible to the same model",
  not "meets the spec".
- One draft said Google Docs uses CRDTs. Google Docs is generally described as using
  operational transformation. The reviewer approved the error because factual accuracy
  was not in the criteria.

**Fixes made.** The worker prompt now omits empty sections (nothing to echo) and tells the
model to output only the deliverable.

**Not fixed, worth doing next.** Add an explicit output-hygiene criterion; use a different,
stricter model for the reviewer than for the worker; and spot-check approved drafts, since
approval means "met the written criteria", not "is correct".

## Lessons

- **Termination must not depend on the work getting better.** The cap is the safety net for
  exactly the case where quality improvement fails.
- **Defence in depth:** node-level budget (`max_revisions`, graceful escalation) plus
  framework-level backstop (`recursion_limit`, hard failure). Two layers caught different
  bugs here.
- **Validate outputs at the boundary.** Empty or malformed agent output should fail loudly where it is produced.
- **A reviewer is only as strict as its criteria and its model.** Approval is not correctness.
- **Test the unhappy paths deliberately.** Both bugs pass every happy-path test.
- **Escalation should keep the work.** Returning the best draft plus the unresolved issue is
  far more useful than an exception.
