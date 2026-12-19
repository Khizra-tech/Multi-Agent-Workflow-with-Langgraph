"""One-shot project check.  Usage:
    python check.py              # everything offline (free, no key)
    python check.py --real       # also runs one real-model call (needs GROQ_API_KEY)
Exit code 0 = all passed.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
results = []


def check(name, fn):
    try:
        detail = fn()
        results.append((True, name, detail or ""))
    except Exception as e:  # noqa: BLE001
        results.append((False, name, f"{type(e).__name__}: {e}"))


def layout():
    need = ["README.md", "requirements.txt", "run.py", "workflow/__init__.py", "workflow/state.py",
            "workflow/graph.py", "workflow/llms.py", "tests/test_graph.py", "docs/FAILURE_MODE.md",
            "docs/architecture.mmd"]
    missing = [f for f in need if not (ROOT / f).exists()]
    assert not missing, f"missing files: {missing}"
    stray = [f for f in ["llms.py", "graph.py", "FAILURE_MODE.md"] if (ROOT / f).exists()]
    assert not stray, f"files in the wrong folder (move into workflow/ or docs/): {stray}"


def fixes_present():
    llms = (ROOT / "workflow/llms.py").read_text(encoding="utf-8")
    assert "empty content" in llms and '"max_tokens"' in llms, "workflow/llms.py is the OLD version (no empty-reply guard)"
    assert "draft is empty" in (ROOT / "workflow/graph.py").read_text(encoding="utf-8"), "workflow/graph.py is the OLD version"


def prompt_no_leak():
    from workflow.llms import OpenAICompatLLM
    seen = {}

    class Stub(OpenAICompatLLM):
        def __init__(self): pass
        def _ask(self, system, user): seen["u"] = user; return "x"

    s = Stub()
    s.write("t", ["c"], [], "")
    assert "none yet" not in seen["u"] and "feedback" not in seen["u"].lower(), "worker prompt still leaks scaffolding"
    s.write("t", ["c"], ["fix A"], "old")
    assert "fix A" in seen["u"] and "old" in seen["u"], "feedback/previous draft not passed to worker"


def run_graph(**kw):
    from workflow import build_graph, initial_state
    mr = kw.pop("max_revisions", 2)
    return build_graph(**kw).invoke(initial_state("Check task", mr), {"recursion_limit": 25})


def happy():
    s = run_graph()
    assert s["status"] == "approved" and s["rejections"] == 2 and len(s["feedback"]) == 2, s["trace"]
    return "approved after 2 rejections"


def amnesia():
    s = run_graph(worker_memory="latest")
    assert s["status"] == "escalated" and s["rejections"] == 3, s["trace"]
    return "escalated after 3 rejections"


def buggy():
    from langgraph.errors import GraphRecursionError
    try:
        run_graph(worker_memory="latest", buggy_counter=True)
    except GraphRecursionError:
        return "GraphRecursionError raised as expected"
    raise AssertionError("expected GraphRecursionError, but the run finished")


def zero_budget():
    s = run_graph(max_revisions=0)
    assert s["status"] == "escalated" and s["rejections"] == 1, s["trace"]


def diagram():
    from workflow import build_graph
    m = build_graph().get_graph().draw_mermaid()
    for node in ["planner", "worker", "reviewer", "finalize", "escalate"]:
        assert node in m, f"node '{node}' missing from generated diagram"


def docs():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "```mermaid" in readme, "README has no mermaid diagram"
    assert "docs/FAILURE_MODE.md" in readme, "README does not link the failure note"
    note = (ROOT / "docs/FAILURE_MODE.md").read_text(encoding="utf-8")
    n = sum(1 for line in note.splitlines() if line.startswith("## ") and line[3:4].isdigit())
    assert n >= 3, f"failure note has only {n} numbered failure modes"
    return f"{n} failure modes documented"


def pytest_run():
    p = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, capture_output=True, text=True)
    assert p.returncode == 0, (p.stdout + p.stderr)[-600:]
    return p.stdout.strip().splitlines()[-1]


def real_model():
    key = os.environ.get("GROQ_API_KEY") or os.environ.get("LLM_API_KEY")
    assert key, "set GROQ_API_KEY first (and LLM_MODEL, e.g. openai/gpt-oss-20b)"
    from workflow import build_graph, initial_state
    from workflow.llms import OpenAICompatLLM
    llm = OpenAICompatLLM()
    s = build_graph(llm=llm).invoke(
        initial_state("Write a 50-word explainer on CRDTs with a title, a Summary and an Example"),
        {"recursion_limit": 25})
    assert s["status"] in ("approved", "escalated"), s["status"]
    assert s["draft"].strip(), "final draft is EMPTY"
    assert "none yet" not in s["draft"].lower(), "prompt scaffolding leaked into the draft"
    return f"{llm.model}: {s['status']}, rejections={s['rejections']}, {len(s['draft'].split())} words"


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    check("project layout (no misplaced files)", layout)
    check("latest fixes are in your files", fixes_present)
    check("worker prompt does not leak scaffolding", prompt_no_leak)
    check("happy path: reviewer rejects twice, then approves", happy)
    check("amnesia mode: oscillates, then escalates", amnesia)
    check("buggy counter: hits the recursion limit", buggy)
    check("zero revision budget escalates immediately", zero_budget)
    check("diagram generated from the real graph", diagram)
    check("README diagram + failure note", docs)
    if "--skip-pytest" not in sys.argv:
        check("pytest suite", pytest_run)
    if "--real" in sys.argv:
        check("REAL model end-to-end", real_model)
    print()
    for ok, name, detail in results:
        print(("PASS  " if ok else "FAIL  ") + name + (f"  -> {detail}" if detail else ""))
    failed = [r for r in results if not r[0]]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    sys.exit(1 if failed else 0)
