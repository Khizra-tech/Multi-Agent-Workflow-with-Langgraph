"""Run the workflow and print the hop-by-hop trace.

  python run.py                          # happy path: 2 rejections, then approved
  python run.py --amnesia                # worker only sees latest feedback -> escalates
  python run.py --amnesia --buggy-counter  # cap never trips -> recursion limit
  python run.py --provider openai --task "..."   # Groq / any OpenAI-compatible API (free tier)
  python run.py --real --task "..."      # use Claude (alias for --provider claude)
  python run.py --diagram                # print the Mermaid diagram LangGraph generates
"""
import argparse

from langgraph.errors import GraphRecursionError

from workflow import build_graph, initial_state


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="Explain what a vector database is")
    p.add_argument("--max-revisions", type=int, default=2)
    p.add_argument("--amnesia", action="store_true", help="worker sees only the latest feedback")
    p.add_argument("--buggy-counter", action="store_true", help="increment counter in the router (broken)")
    p.add_argument("--real", action="store_true", help="alias for --provider claude")
    p.add_argument("--provider", choices=["mock", "claude", "openai"], default="mock",
                   help="mock (offline), claude (ANTHROPIC_API_KEY), openai (Groq etc: GROQ_API_KEY)")
    p.add_argument("--diagram", action="store_true")
    args = p.parse_args()

    provider = "claude" if args.real else args.provider
    llm = None
    if provider == "claude":
        from workflow.llms import ClaudeLLM
        llm = ClaudeLLM()
    elif provider == "openai":
        from workflow.llms import OpenAICompatLLM
        llm = OpenAICompatLLM()

    graph = build_graph(
        llm=llm,
        worker_memory="latest" if args.amnesia else "full",
        buggy_counter=args.buggy_counter,
    )

    if args.diagram:
        print(graph.get_graph().draw_mermaid())
        return

    try:
        final = graph.invoke(initial_state(args.task, args.max_revisions), {"recursion_limit": 25})
    except GraphRecursionError as e:
        print(f"💥 GraphRecursionError: {e}\n   The loop never terminated on its own.")
        return

    for line in final["trace"]:
        print(line)
    print(f"\nstatus={final['status']}  rejections={final['rejections']}")
    print("\n--- final draft ---\n" + final["draft"])


if __name__ == "__main__":
    main()
