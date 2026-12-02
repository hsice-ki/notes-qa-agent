"""Chat check and tool-calling check for each model. Writes evals/results/tool-calling.json."""

import json
import os
import sys
from pathlib import Path

from openai import OpenAI

MODELS = ["google/gemma-4-12b-qat", "spark-x2.6-1.7b", "minicpm5-2b", "qwen3.5-0.8b"]
TOOL = {
    "type": "function",
    "function": {
        "name": "search_notes",
        "description": "Search saved notes.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    },
}


def check(client, model):
    result = {"chat": False, "tool_call": False, "detail": ""}
    try:
        reply = client.chat.completions.create(model=model, messages=[{"role": "user", "content": "Say hello."}])
        text = reply.choices[0].message.content or ""
        result["chat"] = bool(text.strip())
        print(f"{model} reply: {text.strip()[:200]!r}")
        reply = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Search my notes for sourdough."}],
            tools=[TOOL],
            temperature=0,
        )
        calls = reply.choices[0].message.tool_calls or []
        if calls and calls[0].function.name == "search_notes":
            result["tool_call"] = isinstance(json.loads(calls[0].function.arguments).get("query"), str)
        result["detail"] = str(calls[0].function if calls else reply.choices[0].message.content)[:300]
    except Exception as error:  # one broken model must not stop the others
        result["detail"] = f"{type(error).__name__}: {error}"[:300]
    return result


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    client = OpenAI(base_url=os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1"), api_key="lm-studio", timeout=300)
    results = {model: check(client, model) for model in sys.argv[1:] or MODELS}
    path = Path(__file__).parent / "results" / "tool-calling.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
