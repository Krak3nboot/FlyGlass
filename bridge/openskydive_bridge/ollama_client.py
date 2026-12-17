"""Lightweight stdlib client for checking a local or remote Ollama server."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable, Mapping
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .model_config import ollama_base

DEFAULT_TIMEOUT = 5.0
Fetcher = Callable[[Request, float], bytes]


@dataclass(frozen=True)
class OllamaModel:
    name: str
    size: int = 0
    parameter_size: str = ""
    family: str = ""


@dataclass(frozen=True)
class OllamaStatus:
    reachable: bool
    models: tuple[OllamaModel, ...] = ()
    error: str = ""


def ollama_root(api_base: str) -> str:
    """Strips the OpenAI-compatible /v1 suffix to reach Ollama's native /api/* endpoints."""
    base = api_base.rstrip("/")
    return base[:-3] if base.endswith("/v1") else base


def _fetch(request: Request, timeout: float) -> bytes:
    with urlopen(request, timeout=timeout) as response:
        data: bytes = response.read()
        return data


def list_models(
    api_base: str,
    timeout: float = DEFAULT_TIMEOUT,
    fetch: Fetcher = _fetch,
) -> OllamaStatus:
    """Queries GET /api/tags on the Ollama server and returns installed models."""
    root = ollama_root(api_base)
    request = Request(f"{root}/api/tags", headers={"Accept": "application/json"}, method="GET")
    try:
        raw = fetch(request, timeout)
    except HTTPError as error:
        return OllamaStatus(reachable=False, error=f"Ollama at {root} returned HTTP {error.code}.")
    except (URLError, OSError) as error:
        return OllamaStatus(reachable=False, error=f"Could not reach Ollama at {root}: {error}")

    try:
        payload = json.loads(raw)
    except ValueError:
        return OllamaStatus(reachable=False, error=f"Ollama at {root} returned invalid JSON.")

    items = payload.get("models")
    if not isinstance(items, list):
        return OllamaStatus(reachable=False, error=f"Ollama at {root} returned an unexpected /api/tags payload.")

    models: list[OllamaModel] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        details = item.get("details") if isinstance(item.get("details"), Mapping) else {}
        size = item.get("size") if isinstance(item.get("size"), int) else 0
        models.append(
            OllamaModel(
                name=name.strip(),
                size=size,
                parameter_size=str(details.get("parameter_size") or ""),
                family=str(details.get("family") or ""),
            )
        )
    return OllamaStatus(reachable=True, models=tuple(models))


def model_installed(requested: str, installed: tuple[OllamaModel, ...]) -> bool:
    """Matches exact tags (e.g. qwen2.5vl:7b) or implicit :latest tags (e.g. llama3 -> llama3:latest)."""
    target = requested.strip()
    if not target:
        return False
    names = {m.name for m in installed}
    if target in names:
        return True
    if ":" not in target and f"{target}:latest" in names:
        return True
    return False


def check_model(
    model: str,
    env: Mapping[str, str],
    timeout: float = DEFAULT_TIMEOUT,
    fetch: Fetcher = _fetch,
) -> str | None:
    """Returns a plain-language problem string if Ollama or `model` is unavailable, else None."""
    base = ollama_base(env)
    status = list_models(base, timeout=timeout, fetch=fetch)
    if not status.reachable:
        return f"{status.error} Start Ollama (ollama serve) or set OLLAMA_HOST."
    if not model_installed(model, status.models):
        available = ", ".join(m.name for m in status.models[:6]) or "none"
        return (
            f"Ollama model {model!r} is not installed (installed: {available}). "
            f"Run: ollama pull {model}"
        )
    return None
