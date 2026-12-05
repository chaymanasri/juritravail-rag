"""Construction et chargement des index.

Deux index complémentaires sont construits sur les mêmes chunks :

* **FAISS ``IndexFlatIP``** (recherche exacte, produit scalaire sur vecteurs normalisés =
  cosinus). Avec ~13 k vecteurs de 384 dimensions (~20 Mo), une recherche exhaustive prend
  < 5 ms : un index approché (IVF/HNSW) n'apporterait que de l'imprécision.
* **BM25** (bm25s, Okapi k1=1.5, b=0.75) sur des jetons racinisés : indispensable en droit,
  où les termes exacts (« rupture conventionnelle », « L1237-11 », « préavis ») comptent.

Fichiers produits dans ``data/index/`` : ``faiss.index``, ``bm25/``, ``chunks.jsonl``,
``manifest.json`` (modèles, tailles, empreinte du corpus, date) — le manifest permet de
détecter un index incohérent avec la configuration courante.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Settings
from .embeddings import Embedder
from .schema import Chunk
from .text_utils import bm25_tokenize

log = logging.getLogger(__name__)


@dataclass
class IndexStore:
    chunks: list[Chunk]
    faiss_index: object
    bm25: object
    manifest: dict

    # ------------------------------------------------------------------ lookup
    def __post_init__(self) -> None:
        self.by_article: dict[str, list[int]] = {}
        for i, c in enumerate(self.chunks):
            if c.article_num:
                self.by_article.setdefault(c.article_num, []).append(i)

    # ------------------------------------------------------------------ build
    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder, out_dir: Path, extra_manifest: dict | None = None) -> "IndexStore":
        import bm25s
        import faiss

        out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        vectors = embedder.encode_passages([c.embed_text for c in chunks])
        t_embed = time.perf_counter() - t0
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        faiss.write_index(index, str(out_dir / "faiss.index"))

        t0 = time.perf_counter()
        bm25 = bm25s.BM25(k1=1.5, b=0.75)
        bm25.index([bm25_tokenize(c.embed_text) for c in chunks], show_progress=False)
        bm25.save(str(out_dir / "bm25"))
        t_bm25 = time.perf_counter() - t0

        with open(out_dir / "chunks.jsonl", "w", encoding="utf-8") as fh:
            for c in chunks:
                fh.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")

        manifest = {
            "embedding_model": embedder.model_name,
            "dim": int(vectors.shape[1]),
            "n_chunks": len(chunks),
            "n_docs": len({c.doc_id for c in chunks}),
            "by_source_type": _count(c.source_type for c in chunks),
            "embedding_seconds": round(t_embed, 1),
            "bm25_seconds": round(t_bm25, 1),
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            **(extra_manifest or {}),
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        log.info("Index construit : %d chunks (embeddings %.1fs, BM25 %.1fs)", len(chunks), t_embed, t_bm25)
        return cls(chunks, index, bm25, manifest)

    # ------------------------------------------------------------------ load
    @classmethod
    def load(cls, index_dir: Path) -> "IndexStore":
        import bm25s
        import faiss

        if not (index_dir / "manifest.json").exists():
            raise FileNotFoundError(
                f"Aucun index dans {index_dir}. Lancez d'abord : python scripts/build_index.py"
            )
        manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
        index = faiss.read_index(str(index_dir / "faiss.index"))
        bm25 = bm25s.BM25.load(str(index_dir / "bm25"))
        with open(index_dir / "chunks.jsonl", encoding="utf-8") as fh:
            chunks = [Chunk.from_dict(json.loads(line)) for line in fh]
        if len(chunks) != index.ntotal:
            raise RuntimeError("Index incohérent : nombre de vecteurs ≠ nombre de chunks. Reconstruisez l'index.")
        return cls(chunks, index, bm25, manifest)

    # ------------------------------------------------------------------ search
    def dense_search(self, query_vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        scores, ids = self.faiss_index.search(query_vec.reshape(1, -1), k)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]

    def bm25_search(self, query: str, k: int) -> list[tuple[int, float]]:
        tokens = bm25_tokenize(query)
        vocab = self.bm25.vocab_dict
        tokens = [t for t in tokens if t in vocab]  # jetons inconnus du corpus : ignorés
        if not tokens:
            return []
        ids, scores = self.bm25.retrieve([tokens], k=min(k, len(self.chunks)), show_progress=False)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if s > 0]


def _count(values) -> dict[str, int]:
    out: dict[str, int] = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return out


def load_store(settings: Settings) -> IndexStore:
    return IndexStore.load(settings.path("paths.index_dir"))
