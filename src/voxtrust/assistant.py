"""Answer questions about the results with a Groq-hosted model that can only call evidence queries.

The model writes the wording. Numbers come from `evidence`, and the answer is checked afterwards:
any number or run ID that no query returned is reported to the user.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from voxtrust.evidence import METRICS, Evidence, QueryError

URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"
MAX_ROUNDS = 8

SYSTEM = """You explain the results of VoxTrust, a research tool that tests how reliable heart MRI
segmentation is. It is not a diagnostic system.

Rules:
- Every number you state must come from a tool result in this conversation. Never calculate,
  estimate or recall numbers yourself. Copy values as returned.
- Cite the run_id after each result, like [R-1a2b3c4d].
- If a query says something was not measured, say "not measured". Do not guess.
- Do not give diagnoses, medical advice or statements about an individual patient. Refuse briefly.
- State the number of patients, and mention patients without a value if there are any.
- Sets: test_same_vendor uses scanner makers seen in training; test_other_vendor uses unseen ones.
- Keep answers short. Plain sentences only: no markdown, lists, praise or filler."""


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    schema = {"type": "object", "properties": properties, "required": required}
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": schema},
    }


_FIELDS = {
    "metric": {"type": "string", "enum": list(METRICS)},
    "structure": {"type": "string", "description": "lv_blood_pool, lv_myocardium or rv"},
    "set_name": {"type": "string", "description": "test_same_vendor or test_other_vendor"},
    "degradation": {"type": "string", "description": "a degradation name, or clean"},
    "level": {"type": "integer", "description": "1 to 5; 0 for clean"},
    "vendor": {"type": "string", "description": "optional scanner maker letter"},
    "model": {"type": "string", "description": "only if several models exist"},
}


def _pick(*names: str) -> dict:
    return {name: _FIELDS[name] for name in names}


TOOLS = [
    _tool("describe", "What has been measured. Call this first.", {}, []),
    _tool(
        "metric",
        "Mean and 95% interval of a metric for one condition.",
        _pick(*_FIELDS),
        ["metric", "structure", "set_name"],
    ),
    _tool(
        "change_from_clean",
        "Paired change of a metric under a degradation (degraded minus clean).",
        _pick(*_FIELDS),
        ["metric", "structure", "set_name", "degradation", "level"],
    ),
    _tool(
        "rank_degradations",
        "All degradations at one level, most harmful first.",
        _pick("metric", "structure", "set_name", "level", "vendor", "model"),
        ["metric", "structure", "set_name", "level"],
    ),
]


@dataclass
class Answer:
    text: str
    results: list[dict] = field(default_factory=list)  # every query result, for the reader
    warnings: list[str] = field(default_factory=list)


Transport = Callable[[dict], dict]


def groq_transport(api_key: str) -> Transport:
    def send(body: dict) -> dict:
        request = urllib.request.Request(
            URL,
            data=json.dumps(body).encode(),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "voxtrust",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")[:500]
            raise RuntimeError(f"Groq returned {error.code}: {detail}") from None
        except urllib.error.URLError as error:
            raise RuntimeError(f"Cannot reach Groq: {error.reason}") from None

    return send


def transport_from_environment(env_file: Path = Path(".env")) -> Transport:
    """The GROQ_API_KEY environment variable, or else the same line in .env."""
    key = os.environ.get("GROQ_API_KEY", "").strip() or _key_from(env_file)
    if not key:
        raise RuntimeError(f"Put GROQ_API_KEY=<your key> in {env_file} or in the environment")
    return groq_transport(key)


def _key_from(env_file: Path) -> str:
    if not env_file.is_file():
        return ""
    for line in env_file.read_text(encoding="utf-8-sig").splitlines():
        name, separator, value = line.partition("=")
        if separator and name.strip() == "GROQ_API_KEY":
            return value.strip().strip("\"'")
    return ""


def ask(question: str, evidence: Evidence, send: Transport, model: str = DEFAULT_MODEL) -> Answer:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    results: list[dict] = []
    for _ in range(MAX_ROUNDS):
        response = send({"model": model, "messages": messages, "tools": TOOLS, "temperature": 0})
        message = response["choices"][0]["message"]
        calls = message.get("tool_calls")
        if not calls:
            text = (message.get("content") or "").replace("**", "").strip()
            return Answer(text, results, check_grounding(text, question, results))
        messages.append(
            {"role": "assistant", "content": message.get("content"), "tool_calls": calls}
        )
        for call in calls:
            name = call["function"]["name"]
            output = _run(evidence, name, call["function"].get("arguments"))
            results.append(output)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "name": name,
                    "content": json.dumps(output),
                }
            )
    return Answer("No answer: too many queries were needed.", results)


def _run(evidence: Evidence, name: str, arguments: str | None) -> dict:
    """Errors go back to the model as data, so that it can say "not measured"."""
    allowed = {t["function"]["name"] for t in TOOLS}
    if name not in allowed:
        return {"error": f"Unknown query {name}"}
    try:
        values = json.loads(arguments or "{}")
        values = {k: v for k, v in values.items() if v not in (None, "")}
        return getattr(evidence, name)(**values)
    except (QueryError, TypeError, ValueError, AttributeError) as error:
        return {"error": str(error)}


def check_grounding(text: str, question: str, results: list[dict]) -> list[str]:
    """Flag numbers and run IDs in the answer that no query produced."""
    source = json.dumps(results)
    known_ids = set(re.findall(r"R-[0-9a-f]{8}", source))
    cited = set(re.findall(r"R-[0-9a-f]+", text))
    warnings = [f"Unknown run ID {i}" for i in sorted(cited - known_ids)]

    number = r"(?<![A-Za-z\d.])\d+(?:\.\d+)?"
    strip_ids = re.compile(r"R-[0-9a-f]+")
    allowed = [float(n) for n in re.findall(number, strip_ids.sub(" ", source + " " + question))]
    allowed.append(95.0)  # the interval's confidence level
    unsupported = []
    for written in re.findall(number, strip_ids.sub(" ", text.replace("−", "-"))):
        places = len(written.partition(".")[2])
        if not any(abs(round(a, places) - float(written)) < 1e-9 for a in allowed):
            unsupported.append(written)
    if unsupported:
        warnings.append(f"Numbers not found in any query result: {', '.join(unsupported)}")
    return warnings
