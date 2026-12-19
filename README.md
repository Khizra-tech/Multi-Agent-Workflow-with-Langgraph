# Multi-Agent Workflow with LangGraph

A three-agent workflow — **planner → worker → reviewer** — modelled as an explicit
state graph in [LangGraph](https://github.com/langchain-ai/langgraph). The reviewer
can **send work back** to the worker, and a revision budget guarantees the loop ends.

- Runs **offline and free** with a deterministic mock team (used by the tests).
- Runs on **real models** via Groq's free tier (`--provider openai`) or Claude (`--provider claude`).
- Includes **reproducible failure modes**, found by breaking the system on purpose and by running real models. See [docs/FAILURE_MODE.md](docs/FAILURE_MODE.md).

## Architecture

```mermaid
flowchart TD
    START([START]) --> planner[Planner<br/><i>writes: plan</i>]
    planner --> worker[Worker<br/><i>writes: draft</i>]
    worker --> reviewer[Reviewer<br/><i>writes: verdict, feedback+, rejections</i>]
    reviewer -->|approve| finalize[Finalize<br/><i>status = approved</i>]
    reviewer -->|"reject AND rejections ≤ max_revisions"| worker
    reviewer -->|"reject AND rejections > max_revisions"| escalate[Escalate<br/><i>status = escalated</i>]
    finalize --> END([END])
    escalate --> END
```

| Node | Job |
|------|-----|
| **Planner** | Turns the task into 3–5 checkable acceptance criteria |
| **Worker** | Writes the draft; on later rounds also sees the reviewer's feedback and its previous draft |
| **Reviewer** | Judges the draft against the criteria: approves, or rejects with the single most important issue |
| **Finalize** | Marks the run approved |
| **Escalate** | Keeps the best draft, records the unresolved issue (and warns if the draft is empty), and flags the run for a human |

The only non-linear part is the **conditional edge out of the reviewer**
(`route_after_review` in `workflow/graph.py`). It is a real three-way decision based on
two state fields, `verdict` and `rejections`.

## State schema

Every node reads the shared state and returns a *partial update*. Nodes never call each
other. Defined in `workflow/state.py`:

| Field           | Type                        | Written by | Merge rule             | Purpose |
|-----------------|-----------------------------|------------|------------------------|---------|
| `task`          | `str`                       | input      | overwrite              | What was asked |
| `plan`          | `list[str]`                 | planner    | overwrite              | Acceptance criteria the reviewer checks against |
| `draft`         | `str`                       | worker     | overwrite              | Current attempt |
| `verdict`       | `"pending"\|"approve"\|"reject"` | reviewer | overwrite          | Input to the router |
| `feedback`      | `list[str]`                 | reviewer   | **append** (`operator.add`) | Every issue ever raised |
| `rejections`    | `int`                       | reviewer   | overwrite              | Loop counter |
| `max_revisions` | `int`                       | input      | overwrite              | Revision budget (default 2) |
| `status`        | `"running"\|"approved"\|"escalated"` | finalize / escalate | overwrite | Outcome |
| `trace`         | `list[str]`                 | all nodes  | **append**             | Hop-by-hop log |

Two design choices matter:

1. **`feedback` uses an append reducer.** The worker sees *every* issue raised so far, not
   just the newest one. Without this, fixes regress.
2. **`rejections` is incremented inside the reviewer node, not the router.** In LangGraph,
   routing functions choose the next node; anything they write to state is discarded.

## What happens when the reviewer rejects twice

With the default `max_revisions = 2`:

| Review | Verdict | `rejections` after | Router decision |
|--------|---------|--------------------|-----------------|
| 1      | reject  | 1                  | 1 ≤ 2 → back to **worker** |
| 2      | reject  | 2                  | 2 ≤ 2 → back to **worker** (final attempt) |
| 3      | approve | 2                  | → **finalize**, `status = approved` |
| 3      | reject  | 3                  | 3 > 2 → **escalate**, `status = escalated` |

A second rejection is **not** the end: the worker gets one last attempt, and it sees *both*
pieces of feedback because `feedback` accumulates. The reviewer's *third* verdict is final.
If it is another rejection, the graph neither discards the work nor loops forever: the
`escalate` node keeps the best draft, records the unresolved issue, and marks the run for a
human. Callers check `status` to tell a success from a handoff.

`python run.py` shows exactly this: two rejections, then approval on draft #3.

## Failure modes found

Full write-up, with traces and fixes: **[docs/FAILURE_MODE.md](docs/FAILURE_MODE.md)**.

| # | Failure mode | How to reproduce | Outcome |
|---|--------------|------------------|---------|
| 1 | **Feedback amnesia**: worker sees only the latest feedback, so fixing B undoes fix A and the work oscillates | `python run.py --amnesia` | Escalates after 3 rejections |
| 2 | **Counter in the router**: the increment is discarded, so the budget never trips | `python run.py --amnesia --buggy-counter` | `GraphRecursionError` at the recursion limit |
| 3 | **Silent empty output**: a reasoning model returned an empty reply; nothing caught it, and the run escalated with a blank draft | Seen on a real Groq run | Fixed: one retry, then a clear error; larger output budget |
| 4 | **Scaffolding leak + lenient reviewer**: prompt text ended up in the deliverable, and drafts breaking the spec were approved | Seen on real Groq runs | Prompt fixed; lenient review documented, not fixed |

Failure modes 1 and 2 are deterministic (the mock team). Modes 3 and 4 came from running real
models, which the mock cannot produce.

## Real-model runs

Across several real runs (Groq `openai/gpt-oss-20b`, `allam-2-7b`) the reviewer approved
first time almost every time, so the loop-back edge rarely fired. It fires reliably only with
the mock. Approval means "met the written criteria", not "is correct": one approved draft
broke the requested counts, and another contained a factual error. See the failure note.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows;  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**Offline (free, no key):**

```bash
python run.py                               # happy path: 2 rejections, then approved
python run.py --amnesia                     # failure mode 1: oscillates, then escalates
python run.py --amnesia --buggy-counter     # failure mode 2: hits the recursion limit
python run.py --max-revisions 0             # escalates on the first rejection
python run.py --diagram                     # Mermaid diagram generated from the compiled graph
```

**Real model, free: Groq** (key from console.groq.com):

```bash
export GROQ_API_KEY=...                     # PowerShell: $env:GROQ_API_KEY="..."
export LLM_MODEL=openai/gpt-oss-20b         # PowerShell: $env:LLM_MODEL="..."
python run.py --provider openai --task "Write a 100-word explainer on CRDTs"
```

Groq retires model names often. To list the ones your key can use:

```powershell
(Invoke-RestMethod -Uri "https://api.groq.com/openai/v1/models" -Headers @{Authorization="Bearer $env:GROQ_API_KEY"}).data.id
```

`--provider openai` works with any OpenAI-compatible API: set `LLM_BASE_URL`, `LLM_API_KEY`
and `LLM_MODEL` (for example OpenRouter, or Ollama at `http://localhost:11434/v1`).

**Claude:** set `ANTHROPIC_API_KEY`, then `python run.py --provider claude`.

Never commit API keys. Keys live only in environment variables.

## Test it

```bash
python check.py            # 10 offline checks: layout, fixes present, all graph routes, diagram, docs, pytest
python check.py --real     # adds one real-model end-to-end check (needs GROQ_API_KEY and LLM_MODEL)
python -m pytest -q        # just the unit tests
```

## Layout

```
workflow/state.py     state schema + reducers
workflow/graph.py     nodes, conditional edge, wiring
workflow/llms.py      MockLLM (offline), ClaudeLLM, OpenAICompatLLM (Groq etc.) + empty-reply guard
run.py                CLI demo
check.py              one-command project check
tests/                behaviour of every route, including the failure modes
docs/                 architecture diagram source + failure note
```

## Limitations and next steps

- The reviewer is only as strict as the planner's criteria, and here the same kind of model
  plays all three roles. A stricter, different reviewer model would catch more.
- The reviewer reports one issue per round, which keeps feedback focused but can take more rounds.
- Escalation hands off a draft and an issue but there is no human-in-the-loop step yet.
