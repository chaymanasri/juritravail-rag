"""Test du backend « API compatible OpenAI » contre un faux serveur local.

Vérifie, à travers le vrai SDK ``openai`` (sans réseau ni clé) :
  * la bascule automatique vers un modèle de repli quand le modèle principal est retiré ;
  * l'envoi de ``reasoning_effort`` aux modèles à raisonnement (gpt-oss) et le budget de tokens relevé ;
  * la levée d'une ``LLMError`` explicite si la réponse est vide.
"""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from legal_rag.llm import LLMError, OpenAICompatibleLLM  # noqa: E402

REQUESTS: list[dict] = []


class FakeOpenAI(BaseHTTPRequestHandler):
    def log_message(self, *args):  # silence
        pass

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        REQUESTS.append(body)
        model = body["model"]
        if model == "retired-model":
            self._send(404, {"error": {"message": f"The model `{model}` has been decommissioned",
                                       "type": "invalid_request_error", "code": "model_decommissioned"}})
            return
        content = "" if model == "empty-model" else "**Réponse** : 4 mois [1]."
        finish = "length" if model == "empty-model" else "stop"
        self._send(200, {
            "id": "x", "object": "chat.completion", "created": 0, "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })

    def _send(self, status: int, payload: dict) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture(scope="module")
def base_url():
    server = HTTPServer(("127.0.0.1", 0), FakeOpenAI)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()


MSG = [{"role": "user", "content": "test"}]


def test_fallback_when_primary_model_is_retired(base_url):
    REQUESTS.clear()
    llm = OpenAICompatibleLLM(["retired-model", "good-model"], base_url, "fake-key", max_retries=0)
    assert llm.generate(MSG) == "**Réponse** : 4 mois [1]."
    assert llm.active == "good-model" and llm.name.endswith("good-model")
    # l'appel suivant va directement au modèle qui fonctionne
    llm.generate(MSG)
    assert [r["model"] for r in REQUESTS] == ["retired-model", "good-model", "good-model"]


def test_reasoning_models_get_low_effort_and_larger_budget(base_url):
    REQUESTS.clear()
    llm = OpenAICompatibleLLM("openai/gpt-oss-120b", base_url, "fake-key", max_tokens=900, max_retries=0)
    llm.generate(MSG)
    assert REQUESTS[0]["reasoning_effort"] == "low"
    assert REQUESTS[0]["max_tokens"] >= 3000


def test_empty_answer_raises_explicit_error(base_url):
    llm = OpenAICompatibleLLM("empty-model", base_url, "fake-key", max_retries=0)
    with pytest.raises(LLMError, match="vide"):
        llm.generate(MSG)


def test_all_models_missing_raises(base_url):
    llm = OpenAICompatibleLLM(["retired-model"], base_url, "fake-key", max_retries=0)
    with pytest.raises(LLMError, match="Aucun des modèles"):
        llm.generate(MSG)
