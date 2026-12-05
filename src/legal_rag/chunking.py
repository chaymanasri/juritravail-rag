"""Segmentation (chunking) contextuelle, mesurée en tokens du modèle d'embedding.

Principes retenus (justifiés dans le rapport) :

* **L'article est l'unité naturelle du Code du travail** : 80 % des articles tiennent dans
  un seul chunk. On ne découpe que les articles longs, en respectant les frontières
  d'alinéas puis de phrases, avec un chevauchement pour ne pas perdre le contexte.
* **En-tête contextuel** : chaque chunk est vectorisé avec son « fil d'Ariane »
  (``Code du travail › Livre II › … › Section 4 : Période d'essai — Article L1221-19``).
  Un article comme « La durée maximale est de deux mois » ne mentionne pas lui-même
  la période d'essai : c'est la hiérarchie qui porte ce sens. L'en-tête améliore donc
  nettement le rappel dense *et* lexical (cf. évaluation).
* La mesure en tokens (et non en caractères) garantit que l'on ne dépasse jamais la
  fenêtre du modèle d'embedding (512 tokens pour e5).
"""

from __future__ import annotations

import re
from typing import Callable, Iterable

from .schema import Chunk, Section

_SENTENCE_SPLIT = re.compile(r"(?<=[.;:!?])\s+(?=[A-ZÀ-Ý0-9«(\-])")


def build_header(section: Section, max_levels: int = 4) -> str:
    """En-tête contextuel ajouté au texte vectorisé."""
    path = section.heading_path[-max_levels:]
    if section.article_num:
        crumbs = " › ".join(path)
        return f"{section.source_title} — Article {section.article_num}\n{crumbs}".strip()
    crumbs = " › ".join([section.source_title, *path])
    return crumbs


def _split_units(text: str) -> list[str]:
    """Alinéas, puis phrases pour les alinéas trop longs (fait par l'appelant)."""
    return [p.strip() for p in re.split(r"\n+", text) if p.strip()]


def _split_sentences(paragraph: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(paragraph) if s.strip()]


class TokenChunker:
    def __init__(
        self,
        count_tokens: Callable[[str], int],
        max_tokens: int = 380,
        overlap_tokens: int = 60,
        min_tokens: int = 25,
    ):
        self.count = count_tokens
        self.max_tokens = max_tokens
        self.overlap = overlap_tokens
        self.min_tokens = min_tokens

    # ------------------------------------------------------------------ pieces
    def _atomic_pieces(self, text: str, budget: int) -> list[str]:
        """Découpe le texte en morceaux ≤ budget tokens (alinéa > phrase > mots)."""
        pieces: list[str] = []
        for para in _split_units(text):
            if self.count(para) <= budget:
                pieces.append(para)
                continue
            for sent in _split_sentences(para):
                if self.count(sent) <= budget:
                    pieces.append(sent)
                    continue
                words, cur = sent.split(), []
                for w in words:  # dernier recours : coupe sur les mots
                    cur.append(w)
                    if self.count(" ".join(cur)) >= budget:
                        pieces.append(" ".join(cur))
                        cur = []
                if cur:
                    pieces.append(" ".join(cur))
        return pieces

    def _pack(self, pieces: list[str], budget: int) -> list[str]:
        """Regroupe les morceaux en fenêtres ≤ budget avec chevauchement en fin de fenêtre."""
        windows: list[list[str]] = []
        cur: list[str] = []
        cur_tokens = 0
        for piece in pieces:
            n = self.count(piece)
            if cur and cur_tokens + n > budget:
                windows.append(cur)
                # chevauchement : on reprend les derniers morceaux jusqu'à `overlap` tokens
                overlap, tok = [], 0
                for prev in reversed(cur):
                    t = self.count(prev)
                    if tok + t > self.overlap:
                        break
                    overlap.insert(0, prev)
                    tok += t
                cur, cur_tokens = overlap, tok
            cur.append(piece)
            cur_tokens += n
        if cur:
            windows.append(cur)
        # fusion d'un dernier fragment trop petit avec la fenêtre précédente
        if len(windows) > 1 and self.count("\n".join(windows[-1])) < self.min_tokens:
            tail = windows.pop()
            windows[-1].extend(p for p in tail if p not in windows[-1])
        return ["\n".join(w) for w in windows]

    # ------------------------------------------------------------------ public
    def chunk_section(self, section: Section) -> list[Chunk]:
        header = build_header(section)
        budget = max(64, self.max_tokens - self.count(header) - 4)
        if self.count(section.text) <= budget:
            bodies = [section.text]
        else:
            bodies = self._pack(self._atomic_pieces(section.text, budget), budget)
        chunks = []
        for i, body in enumerate(bodies):
            suffix = f" (partie {i + 1}/{len(bodies)})" if len(bodies) > 1 else ""
            embed_text = f"{header}{suffix}\n{body}"
            chunks.append(
                Chunk(
                    chunk_id=f"{section.doc_id}#{i}",
                    doc_id=section.doc_id,
                    source_id=section.source_id,
                    source_type=section.source_type,
                    source_title=section.source_title,
                    text=body,
                    embed_text=embed_text,
                    heading_path=section.heading_path,
                    article_num=section.article_num,
                    url=section.url,
                    page=section.page,
                    position=i,
                    n_tokens=self.count(embed_text),
                    metadata=section.metadata,
                )
            )
        return chunks

    def chunk_all(self, sections: Iterable[Section]) -> list[Chunk]:
        out: list[Chunk] = []
        for s in sections:
            out.extend(self.chunk_section(s))
        return out


def tokenizer_counter(model_name: str) -> Callable[[str], int]:
    """Compteur de tokens basé sur le tokenizer du modèle d'embedding (avec cache)."""
    from functools import lru_cache

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)

    @lru_cache(maxsize=200_000)
    def count(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False))

    return count
