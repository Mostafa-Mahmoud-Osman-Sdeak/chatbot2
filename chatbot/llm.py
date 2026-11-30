import json
import urllib.error
import urllib.request

import config


class LLMError(RuntimeError):
    pass


def _request(base_url: str, path: str, payload=None, timeout: float = 5):
    url = base_url.rstrip("/") + path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def is_available() -> bool:
    try:
        _request(config.OLLAMA_BASE_URL, "/api/tags", timeout=3)
        return True
    except Exception:
        return False


def available_models() -> list:
    try:
        payload = _request(config.OLLAMA_BASE_URL, "/api/tags", timeout=5)
    except Exception:
        return []
    return [m.get("name", "") for m in payload.get("models", [])]


class OllamaClient:
    def __init__(self, base_url: str = None, model: str = None):
        self.base_url = (base_url or config.OLLAMA_BASE_URL).rstrip("/")
        self.model = model or config.OLLAMA_MODEL

    def generate(self, system: str, prompt: str) -> str:
        payload = {
            "model": self.model,
            "system": system,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.2},
        }
        try:
            data = _request(self.base_url, "/api/generate", payload, timeout=config.REQUEST_TIMEOUT)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "ignore")[:300]
            if exc.code == 404:
                raise LLMError(
                    f"الموديل «{self.model}» مش منزّل في Ollama. شغّل الأمر: ollama pull {self.model}"
                ) from exc
            raise LLMError(f"Ollama رجّع خطأ {exc.code}. {detail}") from exc
        except urllib.error.URLError as exc:
            raise LLMError(
                f"مش قادر أوصل لـ Ollama على {self.base_url}. اتأكد إن Ollama شغّال وجرّب تاني."
            ) from exc
        except TimeoutError as exc:
            raise LLMError(
                "Ollama خد وقت أطول من المسموح. جرّب موديل أصغر (qwen2.5:1.5b) أو اسأل سؤال أقصر."
            ) from exc
        reply = data.get("response", "")
        if not isinstance(reply, str) or not reply.strip():
            raise LLMError("Ollama رجّع رد فاضي. جرّب السؤال تاني.")
        return reply


class GeminiClient:
    def __init__(self, api_key: str = None, model: str = None):
        self.api_key = api_key or config.GEMINI_API_KEY
        self.models = [m for m in (model or config.GEMINI_MODEL, config.GEMINI_FALLBACK_MODEL) if m]
        if not self.api_key:
            raise LLMError("مفتاح Gemini مش متضبط. ضيف GEMINI_API_KEY في الإعدادات (Secrets).")

    def _call(self, model: str, system: str, prompt: str) -> str:
        url = f"{config.GEMINI_BASE_URL}/models/{model}:generateContent"
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1024},
        }
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key},
        )
        with urllib.request.urlopen(request, timeout=config.REQUEST_TIMEOUT) as response:
            data = json.loads(response.read().decode("utf-8"))
        candidates = data.get("candidates") or []
        if not candidates:
            return ""
        parts = (candidates[0].get("content") or {}).get("parts") or []
        return "".join(p.get("text", "") for p in parts).strip()

    def generate(self, system: str, prompt: str) -> str:
        last_error = None
        for model in self.models:
            try:
                reply = self._call(model, system, prompt)
            except urllib.error.HTTPError as exc:
                if exc.code in (400, 403):
                    raise LLMError("مفتاح Gemini غير صالح أو غير مسموح. اتأكد من المفتاح في الإعدادات.") from exc
                if exc.code == 429:
                    last_error = LLMError("الخدمة المجانية وصلت للحد المسموح حاليًا. جرّب بعد دقيقة، ولو اتكرر يبقى الحد اليومي خلص.")
                elif exc.code == 404:
                    last_error = LLMError(f"الموديل «{model}» مش متاح. غيّر NAFAS_GEMINI_MODEL.")
                else:
                    last_error = LLMError(f"Gemini رجّع خطأ {exc.code}.")
                continue
            except (urllib.error.URLError, TimeoutError):
                last_error = LLMError("مش قادر أوصل لخدمة Gemini. جرّب تاني بعد شوية.")
                continue
            if reply:
                return reply
            last_error = LLMError("الموديل رجّع رد فاضي. جرّب السؤال تاني.")
        raise last_error


def get_client():
    if config.PROVIDER == "ollama":
        return OllamaClient()
    return GeminiClient()
