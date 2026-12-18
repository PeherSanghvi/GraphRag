"""LLM providers: OpenAI API or local Ollama (TGI exposes an OpenAI-compatible
endpoint, so provider=openai + OPENAI_BASE_URL works for TGI too)."""
from __future__ import annotations
import json, urllib.request, urllib.error
from .config import Settings, SETTINGS

class LLMUnavailable(RuntimeError):
    pass

class LLMClient:
    def __init__(self, settings: Settings = SETTINGS):
        self.settings = settings
    def status(self) -> dict:
        s = self.settings
        if s.llm_provider == "openai":
            return {"provider": "openai", "model": s.openai_model,
                    "configured": bool(s.openai_api_key)}
        return {"provider": "ollama", "model": s.ollama_model,
                "configured": bool(s.ollama_base_url), "base_url": s.ollama_base_url}
    def complete(self, system: str, user: str, timeout: int = 120) -> str:
        s = self.settings
        if s.llm_provider == "openai":
            return self._openai(system, user, timeout)
        if s.llm_provider == "ollama":
            return self._ollama(system, user, timeout)
        raise LLMUnavailable(f"unknown LLM_PROVIDER {s.llm_provider!r}")
    def _openai(self, system, user, timeout):
        s = self.settings
        if not s.openai_api_key:
            raise LLMUnavailable("OPENAI_API_KEY not set; add it via .env (never commit it)")
        try:
            from openai import OpenAI
        except ImportError as e:
            raise LLMUnavailable("pip install openai") from e
        try:
            client = OpenAI(api_key=s.openai_api_key, timeout=timeout)
            resp = client.chat.completions.create(
                model=s.openai_model, temperature=0,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}])
            return resp.choices[0].message.content or ""
        except Exception as e:
            raise LLMUnavailable(f"OpenAI request failed: {e}") from e
    def _ollama(self, system, user, timeout):
        s = self.settings
        payload = json.dumps({"model": s.ollama_model, "stream": False,
                              "options": {"temperature": 0},
                              "messages": [{"role": "system", "content": system},
                                           {"role": "user", "content": user}]}).encode()
        req = urllib.request.Request(s.ollama_base_url.rstrip("/") + "/api/chat",
                                     data=payload, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.loads(r.read().decode())
            return data.get("message", {}).get("content", "")
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            raise LLMUnavailable(
                f"Ollama unreachable at {s.ollama_base_url} ({e}). "
                f"Start it with: ollama serve && ollama pull {s.ollama_model}") from e
