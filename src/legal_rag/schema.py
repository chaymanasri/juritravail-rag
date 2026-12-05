"""Structures de données partagées par tout le pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

SourceType = Literal["code", "cnil", "service_public", "juri"]


@dataclass
class Section:
    """Unité logique extraite d'un document avant segmentation.

    Pour le Code du travail : un article. Pour un guide PDF/HTML : une section
    délimitée par ses titres (``heading_path``).
    """

    doc_id: str                     # identifiant stable de l'unité (ex. "code_travail:L1221-19")
    source_id: str                  # id de la source dans data/sources.yaml
    source_type: SourceType
    source_title: str               # ex. "Code du travail" ou titre du guide
    text: str
    heading_path: list[str] = field(default_factory=list)  # hiérarchie (Partie > Livre > … ou titres H2/H3)
    article_num: str | None = None  # ex. "L1221-19"
    url: str | None = None
    page: int | None = None         # page de début (PDF)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    """Passage indexé. ``embed_text`` = en-tête contextuel + texte (ce qui est vectorisé)."""

    chunk_id: str
    doc_id: str
    source_id: str
    source_type: SourceType
    source_title: str
    text: str
    embed_text: str
    heading_path: list[str] = field(default_factory=list)
    article_num: str | None = None
    url: str | None = None
    page: int | None = None
    position: int = 0               # rang du chunk dans son unité (0, 1, …)
    n_tokens: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Chunk":
        return cls(**d)

    @property
    def label(self) -> str:
        """Libellé de citation lisible : « Code du travail, art. L1221-19 » ou « CNIL — … (p. 3) »."""
        if self.article_num:
            return f"Code du travail, art. {self.article_num}"
        if self.source_type == "juri":  # « Cass. soc., 12 mars 2020, n° 18-21.345 »
            return self.source_title
        label = self.source_title
        if self.heading_path:
            # deux niveaux : « CDD › Le salarié met fin au contrat » est plus clair que le seul dernier titre
            label += " — " + " › ".join(self.heading_path[-2:])
        if self.page:
            label += f" (p. {self.page})"
        return label


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float                    # score final (rerank si actif, sinon RRF)
    bm25_rank: int | None = None
    dense_rank: int | None = None
    dense_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    exact_match: bool = False       # article explicitement demandé dans la question


@dataclass
class Citation:
    index: int                      # numéro [n] dans le contexte
    label: str
    url: str | None
    chunk_id: str
    quote: str                      # court extrait du passage


@dataclass
class Answer:
    question: str
    text: str
    status: Literal["answered", "out_of_scope", "insufficient", "smalltalk", "error"]
    confidence: Literal["élevée", "moyenne", "faible", "nulle"]
    citations: list[Citation] = field(default_factory=list)
    sources: list[ScoredChunk] = field(default_factory=list)
    search_query: str | None = None
    warnings: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    backend: str = ""

    def to_log(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "search_query": self.search_query,
            "status": self.status,
            "confidence": self.confidence,
            "answer": self.text,
            "citations": [c.label for c in self.citations],
            "sources": [
                {"label": s.chunk.label, "chunk_id": s.chunk.chunk_id, "score": round(s.score, 4)}
                for s in self.sources
            ],
            "warnings": self.warnings,
            "timings": {k: round(v, 3) for k, v in self.timings.items()},
            "backend": self.backend,
        }
