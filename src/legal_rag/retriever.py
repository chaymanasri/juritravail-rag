"""Recherche hybride en trois étages.

    question ──► BM25 (top 50) ─┐
             └─► dense e5 (top 50) ─┴─► fusion RRF (top 30) ─► cross-encoder ─► diversité ─► top 6

1. **Rappel** : BM25 (termes exacts, numéros d'articles) et recherche dense (paraphrases,
   « virer » ≈ « licencier ») sont complémentaires.
2. **Fusion RRF** (Reciprocal Rank Fusion, Cormack et al. 2009) :
   ``score(d) = Σ 1 / (k + rang_i(d))``. Elle ne combine que des *rangs*, donc pas besoin
   de normaliser des scores hétérogènes (BM25 non borné vs cosinus).
3. **Précision** : le cross-encoder re-classe les 30 candidats ; son score sert aussi de
   **signal de confiance** pour le garde-fou « hors périmètre ».

Cas particulier : si la question cite explicitement un article (« que dit l'article
L1237-19 ? »), il est injecté en tête (correspondance exacte), car aucune méthode
statistique ne garantit de le retrouver.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from .config import Settings
from .embeddings import Embedder, Reranker, make_embedder
from .index import IndexStore
from .schema import ScoredChunk
from .text_utils import expand_query, find_article_refs, normalize_article_refs

log = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    query: str
    results: list[ScoredChunk]
    candidates: list[ScoredChunk] = field(default_factory=list)  # avant troncature (debug / éval)
    timings: dict[str, float] = field(default_factory=dict)
    reranked: bool = False

    @property
    def top_score(self) -> float | None:
        return self.results[0].score if self.results else None


class HybridRetriever:
    def __init__(self, store: IndexStore, embedder: Embedder, reranker: Reranker | None, settings: Settings):
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        cfg = settings.get("retrieval")
        self.bm25_k = cfg["bm25_top_k"]
        self.dense_k = cfg["dense_top_k"]
        self.rrf_k = cfg["rrf_k"]
        self.fused_k = cfg["fused_top_k"]
        self.final_k = cfg["final_top_k"]
        self.max_per_doc = cfg.get("max_chunks_per_doc", 2)
        self.min_code_score = cfg.get("min_code_injection_score", 0.0)

    @classmethod
    def from_settings(cls, settings: Settings, store: IndexStore | None = None) -> "HybridRetriever":
        from .index import load_store

        store = store or load_store(settings)
        if store.manifest.get("embedding_model") != settings.get("embeddings.model"):
            raise RuntimeError(
                f"L'index a été construit avec {store.manifest.get('embedding_model')} mais la "
                f"configuration demande {settings.get('embeddings.model')}. Reconstruisez l'index."
            )
        device = settings.device
        embedder = make_embedder(settings)
        reranker = None
        if settings.get("reranker.enabled", True):
            reranker = Reranker(settings.get("reranker.model"), device, settings.get("reranker.batch_size", 32))
        return cls(store, embedder, reranker, settings)

    # ------------------------------------------------------------------ main
    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        mode: str = "hybrid",            # hybrid | bm25 | dense  (ablation / évaluation)
        rerank: bool | None = None,
        source_types: set[str] | None = None,
        expand: bool = True,
    ) -> RetrievalResult:
        top_k = top_k or self.final_k
        rerank = (self.reranker is not None) if rerank is None else (rerank and self.reranker is not None)
        query = normalize_article_refs(query.strip())
        if expand:
            query = expand_query(query)
        timings: dict[str, float] = {}
        chunks = self.store.chunks

        def allowed(i: int) -> bool:
            return source_types is None or chunks[i].source_type in source_types

        # 1) rappel ------------------------------------------------------------
        bm25_hits, dense_hits = [], []
        if mode in ("hybrid", "bm25"):
            t = time.perf_counter()
            bm25_hits = [(i, s) for i, s in self.store.bm25_search(query, self.bm25_k * 2) if allowed(i)][: self.bm25_k]
            timings["bm25"] = time.perf_counter() - t
        if mode in ("hybrid", "dense"):
            t = time.perf_counter()
            qv = self.embedder.encode_queries([query])[0]
            dense_hits = [(i, s) for i, s in self.store.dense_search(qv, self.dense_k * 2) if allowed(i)][: self.dense_k]
            timings["dense"] = time.perf_counter() - t

        # 2) fusion RRF --------------------------------------------------------
        cand: dict[int, ScoredChunk] = {}
        for rank, (i, _s) in enumerate(bm25_hits, start=1):
            sc = cand.setdefault(i, ScoredChunk(chunks[i], 0.0))
            sc.bm25_rank = rank
            sc.rrf_score = (sc.rrf_score or 0.0) + 1.0 / (self.rrf_k + rank)
        for rank, (i, s) in enumerate(dense_hits, start=1):
            sc = cand.setdefault(i, ScoredChunk(chunks[i], 0.0))
            sc.dense_rank, sc.dense_score = rank, s
            sc.rrf_score = (sc.rrf_score or 0.0) + 1.0 / (self.rrf_k + rank)

        # articles cités explicitement : correspondance exacte, priorité maximale
        exact_ids = [i for ref in find_article_refs(query) for i in self.store.by_article.get(ref, []) if allowed(i)]
        for i in exact_ids:
            sc = cand.setdefault(i, ScoredChunk(chunks[i], 0.0))
            sc.exact_match = True
            sc.rrf_score = (sc.rrf_score or 0.0) + 1.0

        ranked = sorted(cand.values(), key=lambda s: s.rrf_score or 0.0, reverse=True)[: max(self.fused_k, top_k)]
        for sc in ranked:
            sc.score = sc.rrf_score or 0.0

        # 3) re-ranking --------------------------------------------------------
        if rerank and ranked:
            t = time.perf_counter()
            scores = self.reranker.score(query, [sc.chunk.embed_text for sc in ranked])
            for sc, s in zip(ranked, scores):
                sc.rerank_score = float(s)
                # l'article demandé explicitement reste en tête même si le cross-encoder hésite
                sc.score = float(s) + (100.0 if sc.exact_match else 0.0)
            ranked.sort(key=lambda s: s.score, reverse=True)
            timings["rerank"] = time.perf_counter() - t

        # 4) diversité : au plus N chunks par document (article / page de guide), et pas de
        #    doublons de contenu (les fiches Service-Public répètent des sections identiques
        #    sous « CDI », « CDD », « Intérim » : les garder gaspillerait le contexte du LLM)
        final, per_doc, seen_texts = [], {}, set()
        for sc in ranked:
            n = per_doc.get(sc.chunk.doc_id, 0)
            key = " ".join(sc.chunk.text.lower().split())
            if n >= self.max_per_doc or key in seen_texts:
                continue
            per_doc[sc.chunk.doc_id] = n + 1
            seen_texts.add(key)
            final.append(sc)
            if len(final) >= top_k:
                break
        final = self._ensure_legal_basis(final, ranked)
        return RetrievalResult(query, final, ranked, timings, reranked=bool(rerank and ranked))

    def _ensure_legal_basis(self, final: list[ScoredChunk], ranked: list[ScoredChunk], n_min: int = 2) -> list[ScoredChunk]:
        """Garantit au moins ``n_min`` articles du Code dans le contexte (si des candidats existent).

        Les fiches pratiques sont souvent mieux classées (langage courant) mais la réponse doit
        pouvoir citer *la loi* : on remplace les derniers passages non-Code par les meilleurs
        articles candidats. Ils restent en fin de liste (leur rang reflète leur score).
        """
        n_code = sum(1 for s in final if s.chunk.source_type == "code")
        if n_code >= n_min or len(final) < 3:
            return final
        chosen = {s.chunk.chunk_id for s in final}
        # on n'injecte qu'un article lui-même jugé pertinent par le cross-encoder :
        # mieux vaut aucun article qu'un article hors sujet qui brouille le contexte
        extra = [s for s in ranked if s.chunk.source_type == "code" and s.chunk.chunk_id not in chosen
                 and (s.rerank_score is None or s.rerank_score >= self.min_code_score)]
        extra = extra[: n_min - n_code]
        if not extra:
            return final
        keep = list(final)
        for e in extra:
            # on retire le dernier passage non-Code
            for j in range(len(keep) - 1, -1, -1):
                if keep[j].chunk.source_type != "code":
                    keep.pop(j)
                    break
            keep.append(e)
        return keep

    def confidence_score(self, result: RetrievalResult) -> float | None:
        """Score utilisé par le garde-fou : logit cross-encoder (ou cosinus si pas de re-ranking)."""
        if not result.results:
            return None
        top = result.results[0]
        if top.exact_match:
            return float("inf")
        if result.reranked:
            return top.rerank_score
        return max((r.dense_score or 0.0) for r in result.results)
