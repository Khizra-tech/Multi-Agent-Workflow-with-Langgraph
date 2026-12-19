"""Two interchangeable "brains" for the agents.

MockLLM   – deterministic, offline, used by tests and the default demo.
ClaudeLLM – real model via the Anthropic SDK (python run.py --real).

Both expose the same three methods, so the graph doesn't care which is used.
"""
import json
import os
import re
import urllib.error
import urllib.request


class MockLLM:
    """A deliberately imperfect team.

    - The planner always produces three criteria.
    - The worker rewrites from scratch and only includes sections that the
      feedback it can *see* asks for (so a weak first draft is guaranteed).
    - The reviewer reports ONE issue per round (the first unmet criterion),
      like a real reviewer prioritising the most important problem.
    """

    CRITERIA = [
        "Has a title line starting with '# '",
        "Has a '## Summary' section",
        "Has a '## Example' section",
    ]

    def plan(self, task: str) -> list[str]:
        return list(self.CRITERIA)

    def write(self, task: str, plan: list[str], feedback: list[str], previous_draft: str) -> str:
        seen = " ".join(feedback).lower()
        parts = [f"# {task}"]
        if "summary" in seen:
            parts.append("## Summary\nA short overview of the topic.")
        if "example" in seen:
            parts.append("## Example\nA concrete worked example.")
        return "\n\n".join(parts)

    def review(self, task: str, plan: list[str], draft: str) -> tuple[str, str]:
        checks = {
            plan[0]: draft.startswith("# "),
            plan[1]: "## Summary" in draft,
            plan[2]: "## Example" in draft,
        }
        for criterion, ok in checks.items():
            if not ok:
                return "reject", f"Missing: {criterion}"
        return "approve", ""


class _PromptedLLM:
    """Shared prompts for any chat model. Subclasses only implement _ask()."""

    def _ask(self, system: str, user: str) -> str:
        raise NotImplementedError

    def _ask_json(self, system: str, user: str) -> dict:
        text = self._ask(system + "\nRespond with JSON only. No prose, no code fences.", user)
        text = re.sub(r"^```(json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Smaller models sometimes wrap the JSON in chatter; pull out the object.
            m = re.search(r"\{.*\}", text, flags=re.DOTALL)
            if not m:
                raise
            return json.loads(m.group(0))

    def plan(self, task: str) -> list[str]:
        out = self._ask_json(
            "You are a planner. Turn the task into 3-5 concrete, checkable "
            'acceptance criteria. Return {"criteria": ["...", ...]}.',
            f"Task: {task}",
        )
        return out["criteria"]

    def write(self, task: str, plan: list[str], feedback: list[str], previous_draft: str) -> str:
        # Only include sections that have content, so the model has no empty
        # scaffolding to echo back into the deliverable.
        prompt = f"Task: {task}\n\nCriteria:\n" + "\n".join(f"- {c}" for c in plan)
        if feedback:
            prompt += "\n\nReviewer feedback so far (address every item):\n" + "\n".join(f"- {f}" for f in feedback)
        if previous_draft:
            prompt += f"\n\nPrevious draft:\n{previous_draft}"
        return self._ask(
            "You are a worker. Produce the deliverable in Markdown. Satisfy every "
            "acceptance criterion and address every piece of reviewer feedback. "
            "Output ONLY the deliverable itself: no preamble, no notes, and never "
            "mention feedback, criteria or these instructions.",
            prompt,
        )

    def review(self, task: str, plan: list[str], draft: str) -> tuple[str, str]:
        out = self._ask_json(
            "You are a strict reviewer. Judge the draft ONLY against the criteria. "
            "If any criterion is unmet, reject and name the single most important "
            'problem. Return {"verdict": "approve" | "reject", "issue": "..."}.',
            "Criteria:\n" + "\n".join(f"- {c}" for c in plan) + f"\n\nDraft:\n{draft}",
        )
        return out["verdict"], out.get("issue", "")


class ClaudeLLM(_PromptedLLM):
    def __init__(self, model: str | None = None):
        import anthropic  # imported lazily so the mock path has no dependency

        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.model = model or os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")

    def _ask(self, system: str, user: str) -> str:
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=1500,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in msg.content if b.type == "text").strip()


class OpenAICompatLLM(_PromptedLLM):
    """Any OpenAI-compatible chat endpoint: Groq (default), OpenRouter, Ollama, ...

    Env vars:
      GROQ_API_KEY or LLM_API_KEY   key (Ollama: any non-empty string)
      LLM_BASE_URL                  default https://api.groq.com/openai/v1
      LLM_MODEL                     default llama-3.3-70b-versatile
    Uses only the standard library, so there is nothing extra to install.
    """

    def __init__(self, base_url: str | None = None, api_key: str | None = None, model: str | None = None):
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("LLM_API_KEY") or os.environ.get("GROQ_API_KEY")
        self.model = model or os.environ.get("LLM_MODEL", "llama-3.3-70b-versatile")
        if not self.api_key:
            raise RuntimeError("Set GROQ_API_KEY (or LLM_API_KEY) before using --provider openai")

    def _ask(self, system: str, user: str) -> str:
        body = json.dumps({
            "model": self.model,
            "temperature": 0.2,
            "max_tokens": 4096,  # reasoning models spend output budget thinking; leave room
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": "agent-review-loop/1.0",  # some CDNs reject urllib's default UA
            },
        )
        finish = None
        for _attempt in range(2):  # one retry on an empty reply
            try:
                with urllib.request.urlopen(req, timeout=90) as r:
                    data = json.load(r)
            except urllib.error.HTTPError as e:
                raise RuntimeError(f"LLM API error {e.code}: {e.read().decode(errors='ignore')[:300]}") from e
            choice = data["choices"][0]
            finish = choice.get("finish_reason")
            text = (choice["message"].get("content") or "").strip()
            if text:
                return text
        raise RuntimeError(
            f"Model returned empty content twice (model={self.model}, finish_reason={finish}). "
            "Try another model via LLM_MODEL."
        )
