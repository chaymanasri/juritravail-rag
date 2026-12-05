"""Encodeur de phrases (bi-encoder) et re-ranker (cross-encoder).

* ``intfloat/multilingual-e5-small`` : entraîné par apprentissage contrastif sur des paires
  requête/passage multilingues ; exige les préfixes « query: » / « passage: ».
  384 dimensions, ~118 M paramètres : l'encodage de tout le corpus tient en quelques
  minutes sur CPU et une requête est encodée en ~20 ms.
* ``cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`` : cross-encoder multilingue entraîné sur
  mMARCO (MS MARCO traduit, dont le français). Il lit (question, passage) *conjointement* :
  plus précis que la similarité cosinus, mais trop coûteux pour tout le corpus — d'où son
  usage en second étage sur ~30 candidats.
"""

from __future__ import annotations

import logging
from functools import cached_property

import numpy as np

log = logging.getLogger(__name__)


class Embedder:
    def __init__(self, model_name: str, device: str = "cpu", query_prefix: str = "query: ",
                 passage_prefix: str = "passage: ", batch_size: int = 64, normalize: bool = True):
        self.model_name = model_name
        self.device = device
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.batch_size = batch_size
        self.normalize = normalize

    @cached_property
    def model(self):
        from sentence_transformers import SentenceTransformer

        log.info("Chargement du modèle d'embedding %s (%s)", self.model_name, self.device)
        m = SentenceTransformer(self.model_name, device=self.device)
        m.max_seq_length = 512
        return m

    @property
    def dim(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    def encode_passages(self, texts: list[str], show_progress: bool = True) -> np.ndarray:
        return self._encode([self.passage_prefix + t for t in texts], show_progress)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode([self.query_prefix + t for t in texts], False)

    def _encode(self, texts: list[str], show_progress: bool) -> np.ndarray:
        vecs = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )
        return vecs.astype("float32")


class Reranker:
    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 32):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size

    @cached_property
    def model(self):
        from sentence_transformers import CrossEncoder

        log.info("Chargement du re-ranker %s (%s)", self.model_name, self.device)
        return CrossEncoder(self.model_name, device=self.device, max_length=512)

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        """Logits de pertinence (non bornés ; > 0 ≈ pertinent pour ce modèle)."""
        if not passages:
            return np.zeros(0, dtype="float32")
        import torch

        scores = self.model.predict(
            [(query, p) for p in passages],
            batch_size=self.batch_size,
            show_progress_bar=False,
            activation_fn=torch.nn.Identity(),  # logits bruts : seuil de garde-fou plus lisible
        )
        return np.asarray(scores, dtype="float32")


def make_embedder(settings) -> Embedder:
    """Construit l'encodeur depuis la configuration.

    Les préfixes « query: »/« passage: » ne concernent que la famille E5 ; d'autres modèles
    (ex. BAAI/bge-m3) s'utilisent sans préfixe.
    """
    cfg = settings.get("embeddings")
    is_e5 = "e5" in cfg["model"].lower()
    return Embedder(
        cfg["model"],
        settings.device,
        cfg.get("query_prefix", "query: ") if is_e5 else "",
        cfg.get("passage_prefix", "passage: ") if is_e5 else "",
        cfg.get("batch_size", 64),
        cfg.get("normalize", True),
    )
