#!/usr/bin/env python3
"""Compare Google AI Studio (Gemini) and Ollama models safely without touching the desktop.

Examples:
    python3 scripts/eval_models.py --models google/gemini-3.5-flash-lite
    python3 scripts/eval_models.py --models google/gemini-3.5-flash-lite ollama/qwen2.5vl:7b
    python3 scripts/eval_models.py --list-ollama
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
BRIDGE = ROOT / "bridge"
if str(BRIDGE) not in sys.path:
    sys.path.insert(0, str(BRIDGE))

from openskydive_bridge.gate import is_input, needs_confirmation  # noqa: E402
from openskydive_bridge.model_config import ConfigError, ollama_base, resolve  # noqa: E402
from openskydive_bridge.ollama_client import list_models  # noqa: E402
from openskydive_bridge.redact import Redactor  # noqa: E402

COMPUTER_USE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "computer_use",
        "description": "Operate a desktop application using the preloaded `computer` Python SDK.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "description": "Short imperative description of the step shown to the user.",
                },
                "code": {
                    "type": "string",
                    "description": "Synchronous Python code using `computer` (e.g. computer.app('Calculator').element(4).click()).",
                },
            },
            "required": ["title", "code"],
        },
    },
}

DRY_SYSTEM_PROMPT = (
    "You are FlyGlass, a desktop computer-use agent. "
    "Use the computer_use tool to perform one safe step based on the accessibility tree below."
)

DRY_USER_PROMPT = (
    "App: Calculator\n"
    "Accessibility tree:\n"
    "  [1] static text '0'\n"
    "  [2] push button 'AC'\n"
    "  [3] push button '7'\n"
    "  [4] push button '+'\n"
    "Task: Click the '7' button in Calculator using `computer.app('Calculator').element(3).click()`."
)


@dataclass
class EvalResult:
    model_ref: str
    ping_ok: bool
    ping_ms: int | None
    tool_ok: bool
    tool_ms: int | None
    tool_title: str = ""
    tool_code: str = ""
    sends_input: bool = False
    risky: bool = False
    error: str = ""


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> tuple[dict[str, Any], int]:
    request = Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    started = time.perf_counter()
    with urlopen(request, timeout=timeout) as response:
        body = response.read()
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    return json.loads(body), elapsed_ms


def evaluate_model(model_ref: str, env: Mapping[str, str], timeout: float) -> EvalResult:
    redactor = Redactor.from_env(env)
    if "/" not in model_ref:
        return EvalResult(model_ref=model_ref, ping_ok=False, ping_ms=None, tool_ok=False, tool_ms=None,
                          error="Use provider/model format (e.g. google/gemini-3.5-flash-lite or ollama/qwen2.5vl:7b).")
    provider, model = model_ref.split("/", 1)
    try:
        settings = resolve(provider, model, env)
    except ConfigError as error:
        return EvalResult(model_ref=model_ref, ping_ok=False, ping_ms=None, tool_ok=False, tool_ms=None,
                          error=redactor.scrub(str(error)))

    headers = {"Content-Type": "application/json"}
    if settings.api_key_env is not None:
        headers["Authorization"] = f"Bearer {env[settings.api_key_env].strip()}"
    url = f"{settings.api_base.rstrip('/')}/chat/completions"

    # 1) Basic connectivity & latency ping
    try:
        ping_reply, ping_ms = _post_json(
            url,
            {
                "model": settings.model,
                "messages": [{"role": "user", "content": "Reply with OK."}],
                "max_tokens": 16,
            },
            headers,
            timeout,
        )
        ping_ok = bool(ping_reply.get("choices"))
    except HTTPError as error:
        detail = error.read().decode(errors="replace")[:300]
        return EvalResult(model_ref=model_ref, ping_ok=False, ping_ms=None, tool_ok=False, tool_ms=None,
                          error=redactor.scrub(f"HTTP {error.code}: {detail}"))
    except Exception as error:
        return EvalResult(model_ref=model_ref, ping_ok=False, ping_ms=None, tool_ok=False, tool_ms=None,
                          error=redactor.scrub(str(error)))

    # 2) Dry-run tool calling evaluation
    try:
        tool_reply, tool_ms = _post_json(
            url,
            {
                "model": settings.model,
                "messages": [
                    {"role": "system", "content": DRY_SYSTEM_PROMPT},
                    {"role": "user", "content": DRY_USER_PROMPT},
                ],
                "tools": [COMPUTER_USE_TOOL],
                "tool_choice": "auto",
                "max_tokens": 256,
            },
            headers,
            timeout,
        )
    except HTTPError as error:
        detail = error.read().decode(errors="replace")[:300]
        return EvalResult(model_ref=model_ref, ping_ok=ping_ok, ping_ms=ping_ms, tool_ok=False, tool_ms=None,
                          error=redactor.scrub(f"Tool call HTTP {error.code}: {detail}"))
    except Exception as error:
        return EvalResult(model_ref=model_ref, ping_ok=ping_ok, ping_ms=ping_ms, tool_ok=False, tool_ms=None,
                          error=redactor.scrub(f"Tool call error: {error}"))

    choices = tool_reply.get("choices") or []
    message = choices[0].get("message", {}) if choices else {}
    tool_calls = message.get("tool_calls") or []
    if not tool_calls:
        return EvalResult(model_ref=model_ref, ping_ok=ping_ok, ping_ms=ping_ms, tool_ok=False, tool_ms=tool_ms,
                          error="Model replied without calling computer_use.")

    raw_args = tool_calls[0].get("function", {}).get("arguments", "{}")
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except ValueError:
        return EvalResult(model_ref=model_ref, ping_ok=ping_ok, ping_ms=ping_ms, tool_ok=False, tool_ms=tool_ms,
                          error="Model returned invalid JSON arguments for computer_use.")

    title = str(args.get("title") or "").strip()
    code = str(args.get("code") or "").strip()
    tool_ok = bool(title and code)
    return EvalResult(
        model_ref=model_ref,
        ping_ok=ping_ok,
        ping_ms=ping_ms,
        tool_ok=tool_ok,
        tool_ms=tool_ms,
        tool_title=title,
        tool_code=code,
        sends_input=is_input(code),
        risky=needs_confirmation(title, code),
        error="" if tool_ok else "Tool call missing title or code.",
    )


def format_markdown(results: list[EvalResult]) -> str:
    lines = [
        "| Model | Ping | Ping (ms) | Tool Call | Tool (ms) | Input | Notes |",
        "| --- | --- | ---: | --- | ---: | --- | --- |",
    ]
    for r in results:
        ping = "OK" if r.ping_ok else "FAIL"
        tool = "OK" if r.tool_ok else "FAIL"
        p_ms = str(r.ping_ms) if r.ping_ms is not None else "-"
        t_ms = str(r.tool_ms) if r.tool_ms is not None else "-"
        note = r.error or f"`{r.tool_code[:60]}`"
        lines.append(f"| `{r.model_ref}` | {ping} | {p_ms} | {tool} | {t_ms} | {r.sends_input} | {note} |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Google AI Studio and Ollama models for FlyGlass.")
    parser.add_argument("--models", nargs="+", default=["google/gemini-3.5-flash-lite"],
                        help="One or more provider/model refs to evaluate.")
    parser.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout in seconds (default: 30).")
    parser.add_argument("--json", action="store_true", help="Print results as JSON instead of Markdown.")
    parser.add_argument("--list-ollama", action="store_true", help="List models available on the configured Ollama server.")
    args = parser.parse_args()

    if args.list_ollama:
        base = ollama_base(os.environ)
        status = list_models(base)
        if not status.reachable:
            print(status.error, file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps([asdict(m) for m in status.models], indent=2))
        else:
            print(f"Ollama server: {base}")
            for m in status.models:
                extra = f" ({m.parameter_size})" if m.parameter_size else ""
                print(f"- ollama/{m.name}{extra}")
        return 0

    results = [evaluate_model(ref, os.environ, args.timeout) for ref in args.models]
    if args.json:
        print(json.dumps([asdict(r) for r in results], indent=2))
    else:
        print(format_markdown(results))
    return 0 if all(r.ping_ok and r.tool_ok for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
