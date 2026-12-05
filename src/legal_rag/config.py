"""Chargement de la configuration.

La configuration vient de ``config.yaml`` (racine du projet) et peut être surchargée
par des variables d'environnement (fichier ``.env`` chargé automatiquement), ce qui
permet de changer de LLM sans toucher au code :

    LLM_BACKEND=openai|hf|extractive
    LLM_MODEL=...            LLM_BASE_URL=...        LLM_API_KEY=... (ou GROQ_API_KEY / OPENAI_API_KEY)
    HF_MODEL=...             RERANKER_ENABLED=0|1    DEVICE=cpu|cuda
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

try:  # python-dotenv est optionnel
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"

# variable d'environnement -> (chemin dans la config, convertisseur)
_ENV_OVERRIDES: dict[str, tuple[str, Any]] = {
    "LLM_BACKEND": ("llm.backend", str),
    "LLM_MODEL": ("llm.model", str),
    "LLM_BASE_URL": ("llm.base_url", str),
    "LLM_TEMPERATURE": ("llm.temperature", float),
    "HF_MODEL": ("llm.hf_model", str),
    "EMBEDDING_MODEL": ("embeddings.model", str),
    "RERANKER_MODEL": ("reranker.model", str),
    "RERANKER_ENABLED": ("reranker.enabled", lambda v: v.strip().lower() in {"1", "true", "yes", "oui"}),
    "MIN_RERANK_SCORE": ("guardrails.min_rerank_score", float),
    "INDEX_DIR": ("paths.index_dir", str),
}


class Settings:
    """Accès simple à une configuration imbriquée : ``settings.get("llm.model")``."""

    def __init__(self, data: dict[str, Any], root: Path = PROJECT_ROOT):
        self._data = data
        self.root = root

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self._data
        for key in dotted.split("."):
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    def set(self, dotted: str, value: Any) -> None:
        keys = dotted.split(".")
        node = self._data
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = value

    def path(self, dotted: str) -> Path:
        """Chemin de la config résolu par rapport à la racine du projet."""
        p = Path(self.get(dotted))
        return p if p.is_absolute() else self.root / p

    def copy(self) -> "Settings":
        return Settings(copy.deepcopy(self._data), self.root)

    def as_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._data)

    # --- secrets : jamais stockés dans config.yaml -----------------------------
    @property
    def llm_api_key(self) -> str | None:
        return os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY")

    @property
    def device(self) -> str:
        forced = os.getenv("DEVICE")
        if forced:
            return forced
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:  # pragma: no cover
            return "cpu"


def load_settings(config_path: str | Path | None = None) -> Settings:
    """Charge ``config.yaml`` puis applique les surcharges d'environnement."""
    if load_dotenv is not None:
        load_dotenv(PROJECT_ROOT / ".env", override=False)
    path = Path(config_path) if config_path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    settings = Settings(data, root=path.resolve().parent)
    for env_name, (dotted, cast) in _ENV_OVERRIDES.items():
        raw = os.getenv(env_name)
        if raw not in (None, ""):
            settings.set(dotted, cast(raw))
    return settings
