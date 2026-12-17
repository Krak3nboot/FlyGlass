import json
from urllib.error import URLError
from urllib.request import Request

from openskydive_bridge import doctor
from openskydive_bridge.ollama_client import OllamaModel, check_model, list_models, model_installed, ollama_root


def test_ollama_root_strips_v1_suffix() -> None:
    assert ollama_root("http://localhost:11434/v1") == "http://localhost:11434"
    assert ollama_root("http://gpu:11434/v1/") == "http://gpu:11434"
    assert ollama_root("http://gpu:11434") == "http://gpu:11434"


def test_list_models_parses_tags_payload() -> None:
    payload = json.dumps(
        {
            "models": [
                {"name": "qwen2.5vl:7b", "size": 5000, "details": {"parameter_size": "7B", "family": "qwen2.5vl"}},
                {"name": "llama3:latest", "size": 4000},
            ]
        }
    ).encode()
    seen: list[str] = []

    def fake_fetch(req: Request, timeout: float) -> bytes:
        seen.append(req.full_url)
        return payload

    status = list_models("http://localhost:11434/v1", fetch=fake_fetch)
    assert seen == ["http://localhost:11434/api/tags"]
    assert status.reachable is True
    assert status.models == (
        OllamaModel(name="qwen2.5vl:7b", size=5000, parameter_size="7B", family="qwen2.5vl"),
        OllamaModel(name="llama3:latest", size=4000),
    )


def test_model_installed_matches_exact_and_latest_tags() -> None:
    installed = (OllamaModel(name="llama3:latest"), OllamaModel(name="qwen2.5vl:7b"))
    assert model_installed("llama3", installed) is True
    assert model_installed("llama3:latest", installed) is True
    assert model_installed("qwen2.5vl:7b", installed) is True
    assert model_installed("qwen2.5vl:3b", installed) is False


def test_check_model_reports_unreachable_server_or_missing_model() -> None:
    def fail_fetch(req: Request, timeout: float) -> bytes:
        raise URLError("Connection refused")

    err = check_model("qwen2.5vl:7b", {}, fetch=fail_fetch)
    assert err is not None and "ollama serve" in err

    tags = json.dumps({"models": [{"name": "llama3:latest"}]}).encode()
    err_missing = check_model("qwen2.5vl:7b", {}, fetch=lambda req, t: tags)
    assert err_missing is not None and "ollama pull qwen2.5vl:7b" in err_missing

    assert check_model("llama3", {}, fetch=lambda req, t: tags) is None


def test_doctor_gives_actionable_reason_when_ollama_is_down_or_model_missing() -> None:
    env = {"OPENSKYDIVE_PROVIDER": "ollama", "OPENSKYDIVE_MODEL": "qwen2.5vl:7b"}

    def load(_name: str):
        class _Paths:
            @staticmethod
            def installed_backend_unavailable_reason():
                return None

        return _Paths()

    res_down = doctor.probe(True, env, load, lambda req, t: (_ for _ in ()).throw(OSError("Connection refused")))
    assert res_down.ping is not None and not res_down.ping.ok
    assert "ollama serve" in res_down.ping.reason

    res_404 = doctor.probe(True, env, load, lambda req, t: (_ for _ in ()).throw(doctor.PingError("HTTP 404: model not found")))
    assert res_404.ping is not None and not res_404.ping.ok
    assert "ollama pull qwen2.5vl:7b" in res_404.ping.reason
