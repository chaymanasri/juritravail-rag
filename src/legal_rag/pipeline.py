"""Orchestration RAG de bout en bout.

    question ─► [small-talk ?] ─► [reformulation si historique] ─► recherche hybride + re-ranking
             ─► garde-fou « hors périmètre » (score du meilleur passage < seuil ⇒ « je ne sais pas »)
             ─► génération ancrée (LLM) ─► vérification des citations ─► réponse + sources + confiance
             ─► journalisation JSONL

Le garde-fou est appliqué **avant** l'appel au LLM : une question hors domaine ne coûte
aucun appel et ne peut pas produire d'hallucination.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from pathlib import Path
from .citations import check_citations
from .config import Settings, load_settings
from .llm import LLM, LLMError, build_llm
from .prompts import (
    DISCLAIMER,
    INSUFFICIENT_MESSAGE,
    NOT_FOUND_TOKEN,
    OUT_OF_SCOPE_MESSAGE,
    SMALLTALK_MESSAGE,
    build_condense_messages,
    build_messages,
)
from .retriever import HybridRetriever, RetrievalResult
from .schema import Answer, ScoredChunk
from .text_utils import normalize_llm_text

log = logging.getLogger(__name__)

_SMALLTALK = re.compile(
    r"^\s*(bonjour|bonsoir|salut|hello|coucou|merci( beaucoup)?|qui es[- ]tu|tu es qui|que sais[- ]tu faire|"
    r"aide|help|ça va|cava)\s*[?!.]*\s*$",
    re.I,
)


class LegalRAG:
    def __init__(self, settings: Settings | None = None, retriever: HybridRetriever | None = None, llm: LLM | None | str = "auto"):
        self.settings = settings or load_settings()
        self.retriever = retriever or HybridRetriever.from_settings(self.settings)
        self.llm: LLM | None = build_llm(self.settings) if llm == "auto" else llm  # type: ignore[assignment]
        self.min_rerank = float(self.settings.get("guardrails.min_rerank_score", 0.0))
        self.min_dense = float(self.settings.get("guardrails.min_dense_score", 0.8))
        self.gray_zone = float(self.settings.get("guardrails.gray_zone_score", 1.5))
        self.history_turns = int(self.settings.get("conversation.history_turns", 3))
        logs_dir = self.settings.path("paths.logs_dir")
        logs_dir.mkdir(parents=True, exist_ok=True)
        self.log_path: Path = logs_dir / "queries.jsonl"

    @property
    def backend_name(self) -> str:
        return self.llm.name if self.llm else "extractif (sans LLM)"

    # ------------------------------------------------------------------ étapes
    def condense(self, question: str, history: list[dict]) -> str:
        """Question de suivi -> question autonome (« et pour un cadre ? »)."""
        if not history:
            return question
        recent = history[-2 * self.history_turns:]
        if self.llm is None:
            # repli sans LLM : on concatène la dernière question utilisateur
            last_user = next((t["content"] for t in reversed(recent) if t["role"] == "user"), "")
            return f"{last_user} {question}".strip()
        try:
            out = self.llm.generate(build_condense_messages(question, recent), max_tokens=120, temperature=0.0)
            out = normalize_llm_text(out).strip().strip('"«» ').splitlines()[0] if out.strip() else ""
            # une reformulation beaucoup plus longue que la question trahit l'ajout de contenu : on la rejette
            return out if 5 < len(out) <= max(200, 3 * len(question)) else question
        except LLMError as exc:
            log.warning("Reformulation impossible : %s", exc)
            return question

    def is_in_scope(self, retrieval: RetrievalResult) -> tuple[bool, float | None]:
        score = self.retriever.confidence_score(retrieval)
        if score is None:
            return False, None
        threshold = self.min_rerank if retrieval.reranked else self.min_dense
        return score >= threshold, score

    def _confidence(self, score: float | None, reranked: bool, cited_ok: bool) -> str:
        if score is None:
            return "nulle"
        if math.isinf(score):
            return "élevée" if cited_ok else "moyenne"
        margin = score - (self.min_rerank if reranked else self.min_dense)
        scale = 1.0 if reranked else 0.05
        if margin >= 3 * scale and cited_ok:
            return "élevée"
        if margin >= 1 * scale:
            return "moyenne" if cited_ok else "faible"
        return "faible"

    @staticmethod
    def extractive_answer(sources: list[ScoredChunk], n: int = 3) -> str:
        parts = ["*Mode sans LLM : voici les extraits les plus pertinents de la base documentaire.*\n"]
        for i, sc in enumerate(sources[:n], start=1):
            text = sc.chunk.text if len(sc.chunk.text) < 1200 else sc.chunk.text[:1200].rsplit(" ", 1)[0] + " […]"
            parts.append(f"**{sc.chunk.label}** [{i}]\n> " + text.replace("\n", "\n> "))
        return "\n\n".join(parts)

    # ------------------------------------------------------------------ API
    def answer(
        self,
        question: str,
        history: list[dict] | None = None,
        top_k: int | None = None,
        source_types: set[str] | None = None,
        rerank: bool | None = None,
    ) -> Answer:
        t_total = time.perf_counter()
        timings: dict[str, float] = {}
        question = question.strip()

        if _SMALLTALK.match(question):
            ans = Answer(question, SMALLTALK_MESSAGE, "smalltalk", "nulle", backend=self.backend_name)
            self._log(ans)
            return ans

        # 1. question autonome
        t = time.perf_counter()
        search_query = self.condense(question, history or [])
        timings["condense"] = time.perf_counter() - t

        # 2. recherche
        t = time.perf_counter()
        retrieval = self.retriever.retrieve(search_query, top_k=top_k, source_types=source_types, rerank=rerank)
        timings["retrieval"] = time.perf_counter() - t
        sources = retrieval.results

        # 3. garde-fou hors périmètre (avant tout appel LLM)
        in_scope, score = self.is_in_scope(retrieval)
        if not in_scope:
            ans = Answer(question, OUT_OF_SCOPE_MESSAGE, "out_of_scope", "nulle", sources=sources,
                         search_query=search_query, backend=self.backend_name,
                         warnings=[f"Score du meilleur passage ({score:.2f}) sous le seuil." if score is not None else "Aucun passage."])
            ans.timings = {**timings, "total": time.perf_counter() - t_total}
            self._log(ans)
            return ans

        # 4. génération
        t = time.perf_counter()
        warnings: list[str] = []
        if self.llm is None:
            raw = self.extractive_answer(sources)
        else:
            try:
                # zone grise : score au-dessus du seuil de refus mais en deçà du seuil de confiance
                low = score is not None and not math.isinf(score) and retrieval.reranked and score < self.gray_zone
                raw = self.llm.generate(build_messages(search_query, sources, low_relevance=low))
            except LLMError as exc:
                log.error("%s", exc)
                warnings.append(f"LLM indisponible ({exc}) : réponse extractive.")
                raw = self.extractive_answer(sources)
        timings["generation"] = time.perf_counter() - t
        raw = normalize_llm_text(raw)

        # 5. post-traitement : refus explicite du modèle, vérification des citations
        if NOT_FOUND_TOKEN in raw[:60]:
            # on ne garde que la première phrase d'explication : les petits modèles ont tendance
            # à poursuivre par une réponse non fondée après avoir déclaré ne pas savoir
            reason = raw.split(NOT_FOUND_TOKEN, 1)[-1].strip(" :—-*\n").split("\n")[0]
            reason = re.split(r"(?<=[.!?])\s", reason, maxsplit=1)[0][:300].strip("* ")
            if len(reason) < 20 or reason.lower().startswith(("détails", "réponse")):
                reason = ""
            text = INSUFFICIENT_MESSAGE + (f"\n\n*{reason}*" if reason else "")
            ans = Answer(question, text, "insufficient", "faible", sources=sources, search_query=search_query,
                         warnings=warnings, backend=self.backend_name)
        else:
            report = check_citations(raw, sources)
            warnings.extend(report.warnings)
            grounded = report.has_citations and not report.unverified_articles and not report.unverified_quantities
            conf = self._confidence(score, retrieval.reranked, grounded)
            ans = Answer(question, report.text, "answered", conf, citations=report.citations, sources=sources,
                         search_query=search_query, warnings=warnings, backend=self.backend_name)
        ans.timings = {**timings, "total": time.perf_counter() - t_total}
        self._log(ans)
        return ans

    # ------------------------------------------------------------------ logs
    def _log(self, ans: Answer) -> None:
        record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **ans.to_log()}
        try:
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:  # pragma: no cover
            log.warning("Journalisation impossible : %s", exc)


__all__ = ["LegalRAG", "DISCLAIMER"]
