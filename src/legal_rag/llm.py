"""Backends de génération interchangeables.

* ``openai``     — toute API compatible OpenAI Chat Completions : **Groq** (offre gratuite, ``openai/gpt-oss-120b``),
                   OpenAI, Mistral, OpenRouter, ou un serveur **local** Ollama / LM Studio / vLLM
                   (``LLM_BASE_URL=http://localhost:11434/v1``). Aucun GPU requis côté client.
* ``hf``         — modèle Hugging Face exécuté localement avec ``transformers`` (GPU conseillé,
                   quantification 4 bits si CUDA est disponible ; fonctionne aussi sur CPU, lentement).
* ``extractive`` — aucun LLM : la « réponse » est composée des passages les plus pertinents,
                   cités. Sert de mode dégradé quand aucun LLM n'est joignable.

Le choix se fait dans ``config.yaml`` ou par variables d'environnement (voir ``.env.example``).
"""

from __future__ import annotations

import logging
import os
import time
from abc import ABC, abstractmethod
from functools import cached_property

from .config import Settings

log = logging.getLogger(__name__)

Messages = list[dict[str, str]]


class LLMError(RuntimeError):
    pass


class LLM(ABC):
    name: str = "llm"

    @abstractmethod
    def generate(self, messages: Messages, max_tokens: int | None = None, temperature: float | None = None) -> str: ...

    @property
    def available(self) -> bool:
        return True


class OpenAICompatibleLLM(LLM):
    """Client Chat Completions compatible OpenAI, avec modèles de repli.

    Les fournisseurs retirent régulièrement des modèles (p. ex. Groq a retiré
    ``llama-3.3-70b-versatile`` le 16/08/2026) : si le modèle demandé est introuvable ou
    retiré, on essaie automatiquement le suivant de la liste, et on mémorise celui qui répond.
    """

    def __init__(self, models: list[str] | str, base_url: str | None, api_key: str | None, temperature: float = 0.1,
                 max_tokens: int = 900, timeout: float = 60, max_retries: int = 2):
        self.models = [models] if isinstance(models, str) else [m for m in models if m]
        self.active = self.models[0]
        self.base_url = base_url
        # Ollama / LM Studio n'exigent pas de clé : on en fournit une factice
        self.api_key = api_key or ("not-needed" if _is_local(base_url) else None)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries

    @property
    def name(self) -> str:  # type: ignore[override]
        return f"openai-compatible:{self.active}"

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    @cached_property
    def client(self):
        from openai import OpenAI

        return OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout, max_retries=self.max_retries)

    @staticmethod
    def _is_reasoning_model(model: str) -> bool:
        return "gpt-oss" in model or model.startswith(("o1", "o3", "o4"))

    def _request(self, model: str, messages: Messages, max_tokens: int, temperature: float) -> str:
        kwargs: dict = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        if self._is_reasoning_model(model):
            # le raisonnement interne consomme le budget de tokens : effort réduit et budget relevé,
            # sinon la réponse visible peut être vide (finish_reason = "length")
            kwargs["max_tokens"] = max(max_tokens, 3000)
            kwargs["extra_body"] = {"reasoning_effort": "low"}
        resp = self.client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        content = (choice.message.content or "").strip()
        if not content:
            raise LLMError(f"Réponse vide du modèle {model} (finish_reason={choice.finish_reason}).")
        return content

    def generate(self, messages: Messages, max_tokens: int | None = None, temperature: float | None = None) -> str:
        if not self.available:
            raise LLMError("Aucune clé API (LLM_API_KEY / GROQ_API_KEY / OPENAI_API_KEY) n'est définie.")
        import openai

        temp = self.temperature if temperature is None else temperature
        budget = max_tokens or self.max_tokens
        candidates = [self.active] + [m for m in self.models if m != self.active]
        errors = []
        for model in candidates:
            try:
                out = self._request(model, messages, budget, temp)
                if model != self.active:
                    log.warning("Modèle %s indisponible : bascule sur %s.", self.active, model)
                    self.active = model
                return out
            except (openai.NotFoundError, openai.BadRequestError) as exc:
                # modèle inconnu / retiré : on tente le suivant ; autre erreur 400 : inutile d'insister
                if not _looks_like_missing_model(exc):
                    raise LLMError(f"Requête refusée par l'API : {exc}") from exc
                errors.append(f"{model} : {exc}")
            except LLMError:
                raise
            except Exception as exc:  # réseau, quota, authentification…
                raise LLMError(f"Appel LLM impossible ({type(exc).__name__}) : {exc}") from exc
        raise LLMError("Aucun des modèles configurés n'est disponible : " + " | ".join(errors))


def _looks_like_missing_model(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(k in msg for k in ("decommission", "model_not_found", "does not exist", "not found", "deprecated",
                                  "no longer supported", "unknown model"))


class HFLocalLLM(LLM):
    """Modèle instruct local via transformers (chat template du modèle)."""

    def __init__(self, model: str, device: str, temperature: float = 0.1, max_tokens: int = 900, load_in_4bit: bool = True):
        self.model_name = model
        self.device = device
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.load_in_4bit = load_in_4bit and device == "cuda"
        self.name = f"hf:{model}"

    @cached_property
    def _pipe(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        t0 = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(self.model_name)
        kwargs: dict = {}
        if self.load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4"
            )
            kwargs["device_map"] = "auto"
        else:
            kwargs["dtype"] = torch.float16 if self.device == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)
        if not self.load_in_4bit:
            model.to(self.device)
        model.eval()
        log.info("LLM local %s chargé en %.1fs (4 bits=%s)", self.model_name, time.perf_counter() - t0, self.load_in_4bit)
        return tok, model

    def generate(self, messages: Messages, max_tokens: int | None = None, temperature: float | None = None) -> str:
        import torch

        tok, model = self._pipe
        inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        temp = self.temperature if temperature is None else temperature
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=max_tokens or self.max_tokens,
                do_sample=temp > 0,
                temperature=temp if temp > 0 else None,
                top_p=0.9 if temp > 0 else None,
                repetition_penalty=1.05,
                pad_token_id=tok.eos_token_id,
            )
        return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def _default_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:  # pragma: no cover
        return "cpu"


def _is_local(base_url: str | None) -> bool:
    return bool(base_url) and any(h in base_url for h in ("localhost", "127.0.0.1", "0.0.0.0"))


def build_llm(settings: Settings) -> LLM | None:
    """Instancie le backend configuré. ``None`` => mode extractif (pas de LLM)."""
    cfg = settings.get("llm")
    backend = cfg.get("backend", "openai")
    if backend == "extractive":
        return None
    if backend == "hf":
        # LLM_DEVICE permet p.ex. de garder le LLM sur GPU et la recherche sur CPU (DEVICE=cpu)
        device = os.getenv("LLM_DEVICE") or _default_device()
        return HFLocalLLM(cfg["hf_model"], device, cfg["temperature"], cfg["max_tokens"], cfg.get("hf_load_in_4bit", True))
    if backend == "openai":
        # les modèles de repli de config.yaml ne valent que pour le modèle par défaut : si l'utilisateur
        # choisit son propre modèle (p. ex. Ollama), seuls LLM_FALLBACK_MODELS s'appliquent
        env_fb = os.getenv("LLM_FALLBACK_MODELS")
        if env_fb is not None:
            fallbacks = [m.strip() for m in env_fb.split(",") if m.strip()]
        else:
            fallbacks = [] if os.getenv("LLM_MODEL") else list(cfg.get("fallback_models") or [])
        llm = OpenAICompatibleLLM([cfg["model"], *fallbacks], cfg.get("base_url"), settings.llm_api_key,
                                  cfg["temperature"], cfg["max_tokens"], cfg.get("timeout", 60), cfg.get("max_retries", 2))
        if not llm.available:
            log.warning("Backend 'openai' sans clé API : bascule en mode extractif (voir .env.example).")
            return None
        return llm
    raise ValueError(f"Backend LLM inconnu : {backend}")
