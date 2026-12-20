"""LLM providers: OpenAI API or local Ollama.

Status vs generation are distinct: status() probes reachability/model
presence without generating; complete() raises LLMUnavailable with an
actionable message on any failure (unreachable, model missing, HTTP error,
empty response) so callers never present a silent blank answer as grounded.
Secrets are never included in status output or error messages.
"""
from __future__ import annotations
import json, os, urllib.request, urllib.error
from .config import Settings, SETTINGS


class LLMUnavailable(RuntimeError):
    pass


def _model_present(model: str, installed: list[str]) -> bool:
    """Exact tag match. A bare name ('llama3.1') means the ':latest' tag only;
    'llama3.2' must NOT count as present just because 'llama3.2:3b-fast' is
    installed — generation with the bare name would still fail/pull."""
    if model in installed:
        return True
    return ":" not in model and f"{model}:latest" in installed


class LLMClient:
    def __init__(self, settings: Settings = SETTINGS):
        self.settings = settings

    def status(self, probe: bool = True, timeout: float = 2.0) -> dict:
        """Honest LLM status.

        Fields: settings_present = provider settings exist; reachable /
        model_present = probed facts (None = not probed / not applicable);
        ready = safe to attempt generation (True/False, or None when
        unprobed). 'configured' is kept as a legacy alias of ready-when-
        probed (settings_present when unprobed) for existing UI code."""
        s = self.settings
        if s.llm_provider == "openai":
            configured = bool(s.openai_api_key)
            return {"provider": "openai", "model": s.openai_model,
                    "configured": configured, "settings_present": configured,
                    "reachable": None,
                    "model_present": None,
                    "ready": True if configured else False,
                    "guidance": ("OpenAI key is set in .env (value never shown). "
                                 "Reachability is not probed to avoid a paid call."
                                 if configured else
                                 "OpenAI is selected but no API key is set. Add "
                                 "OPENAI_API_KEY to your local .env file only — "
                                 "never paste it in chat and never commit .env. "
                                 "Or switch the provider to Ollama.")}
        if s.llm_provider != "ollama":
            return {"provider": s.llm_provider, "model": None,
                    "configured": False, "settings_present": False,
                    "reachable": None,
                    "model_present": None, "ready": False,
                    "guidance": f"Unknown LLM_PROVIDER {s.llm_provider!r}; "
                                "set it to 'ollama' or 'openai' in .env."}
        status = {"provider": "ollama", "model": s.ollama_model,
                  "configured": bool(s.ollama_base_url and s.ollama_model),
                  "settings_present": bool(s.ollama_base_url and s.ollama_model),
                  "base_url": s.ollama_base_url, "reachable": None,
                  "model_present": None, "ready": None, "error": None}
        if probe and s.ollama_base_url:
            try:
                req = urllib.request.Request(
                    s.ollama_base_url.rstrip("/") + "/api/tags")
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    data = json.loads(r.read().decode())
                names = [m.get("name", "") for m in data.get("models", [])]
                status["reachable"] = True
                status["model_present"] = _model_present(s.ollama_model, names)
                status["installed_models"] = names
            except Exception as e:
                status["reachable"] = False
                status["error"] = f"{type(e).__name__}: {e}"[:300]
        if status["reachable"] and status["model_present"]:
            status["ready"] = True
            status["guidance"] = f"Ollama is running and model {s.ollama_model} is available."
        elif status["reachable"]:
            status["ready"] = False
            status["guidance"] = (f"Ollama is running but model {s.ollama_model} "
                                  f"is not downloaded yet. Run: ollama pull {s.ollama_model}")
        elif status["reachable"] is False:
            status["ready"] = False
            status["guidance"] = (f"Ollama is selected but not reachable at "
                                  f"{s.ollama_base_url}. Start it with: ollama serve, "
                                  f"then: ollama pull {s.ollama_model}. Or switch to "
                                  "OpenAI and set the key in your local .env.")
        else:
            status["guidance"] = "Ollama reachability was not checked."
        if probe:
            # Legacy semantics: configured == actually usable.
            status["configured"] = bool(status["settings_present"]
                                        and status["ready"])
        return status

    def complete(self, system: str, user: str, timeout: int = 120) -> str:
        if not isinstance(system, str) or not system.strip():
            raise ValueError("system prompt must be a non-empty string")
        if not isinstance(user, str) or not user.strip():
            raise ValueError("user prompt must be a non-empty string")
        s = self.settings
        if s.llm_provider == "openai":
            text = self._openai(system, user, timeout)
        elif s.llm_provider == "ollama":
            text = self._ollama(system, user, timeout)
        else:
            raise LLMUnavailable(f"unknown LLM_PROVIDER {s.llm_provider!r} "
                                 "(expected 'ollama' or 'openai')")
        if not text or not text.strip():
            raise LLMUnavailable(
                f"{s.llm_provider} model returned an empty answer; "
                "treating this as a generation failure, not a grounded answer.")
        return text.strip()


    def stream_complete(self, system: str, user: str, timeout: int = 180):
        """Yield answer tokens as they arrive (perceived speed in the UI).
        Ollama: /api/chat with stream=True (NDJSON lines). OpenAI: SDK
        streaming. Raises LLMUnavailable on failure, like complete()."""
        if not system.strip() or not user.strip():
            raise ValueError("system/user prompt must be non-empty")
        s = self.settings
        if s.llm_provider == "openai":
            if not s.openai_api_key:
                raise LLMUnavailable("OPENAI_API_KEY not set; add it via .env (never commit it)")
            try:
                from openai import OpenAI
                client = OpenAI(api_key=s.openai_api_key, timeout=timeout,
                                base_url=os.getenv("OPENAI_BASE_URL") or None)
                stream = client.chat.completions.create(
                    model=s.openai_model, temperature=s.llm_temperature,
                    max_tokens=s.ollama_num_predict, stream=True,
                    messages=[{"role": "system", "content": system},
                              {"role": "user", "content": user}])
                for part in stream:
                    delta = part.choices[0].delta.content if part.choices else None
                    if delta:
                        yield delta
            except LLMUnavailable:
                raise
            except Exception as e:
                raise LLMUnavailable(f"OpenAI request failed: {e}") from e
            return
        if s.llm_provider != "ollama":
            raise LLMUnavailable(f"unknown LLM_PROVIDER {s.llm_provider!r}")
        payload = json.dumps({"model": s.ollama_model, "stream": True,
                              "keep_alive": "30m",
                              "options": {"temperature": s.llm_temperature,
                                          "num_predict": s.ollama_num_predict,
                                          "num_ctx": 4096},
                              "messages": [{"role": "system", "content": system},
                                           {"role": "user", "content": user}]}).encode()
        req = urllib.request.Request(s.ollama_base_url.rstrip("/") + "/api/chat",
                                     data=payload,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                for line in r:
                    line = line.strip()
                    if not line:
                        continue
                    data = json.loads(line.decode())
                    piece = data.get("message", {}).get("content", "")
                    if piece:
                        yield piece
                    if data.get("done"):
                        break
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            raise LLMUnavailable(
                f"Ollama streaming failed at {s.ollama_base_url} ({e}). "
                f"Start it with: ollama serve && ollama pull {s.ollama_model}") from e

    def _openai(self, system, user, timeout):
        s = self.settings
        if not s.openai_api_key:
            raise LLMUnavailable("OPENAI_API_KEY not set; add it via .env (never commit it)")
        try:
            from openai import OpenAI
        except ImportError as e:
            raise LLMUnavailable("pip install openai") from e
        try:
            # OPENAI_BASE_URL (env only) also allows an OpenAI-compatible
            # endpoint such as TGI; unset means the real OpenAI API.
            client = OpenAI(api_key=s.openai_api_key, timeout=timeout,
                            base_url=os.getenv("OPENAI_BASE_URL") or None)
            resp = client.chat.completions.create(
                model=s.openai_model, temperature=s.llm_temperature,
                max_tokens=s.ollama_num_predict,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}])
            if not resp.choices:
                raise LLMUnavailable("OpenAI returned no choices")
            return resp.choices[0].message.content or ""
        except LLMUnavailable:
            raise
        except Exception as e:
            raise LLMUnavailable(f"OpenAI request failed: {e}") from e

    def _ollama(self, system, user, timeout):
        s = self.settings
        payload = json.dumps({"model": s.ollama_model, "stream": False,
                              "keep_alive": "30m",
                              "options": {"temperature": s.llm_temperature,
                                          "num_predict": s.ollama_num_predict,
                                          "num_ctx": 4096},
                              "messages": [{"role": "system", "content": system},
                                           {"role": "user", "content": user}]}).encode()
        req = urllib.request.Request(s.ollama_base_url.rstrip("/") + "/api/chat",
                                     data=payload,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            # Server answered: distinguish model-missing (404) from unreachable.
            try:
                detail = e.read().decode(errors="replace")[:300]
            except Exception:
                detail = ""
            if e.code == 404 or "not found" in detail.lower():
                raise LLMUnavailable(
                    f"Ollama is running at {s.ollama_base_url} but model "
                    f"{s.ollama_model!r} is not available ({detail.strip()}). "
                    f"Run: ollama pull {s.ollama_model}") from e
            raise LLMUnavailable(
                f"Ollama at {s.ollama_base_url} returned HTTP {e.code}: "
                f"{detail.strip()}") from e
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            raise LLMUnavailable(
                f"Ollama unreachable at {s.ollama_base_url} ({e}). "
                f"Start it with: ollama serve && ollama pull {s.ollama_model}") from e
        return data.get("message", {}).get("content", "")




