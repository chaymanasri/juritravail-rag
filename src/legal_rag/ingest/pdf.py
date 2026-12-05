"""Extraction structurée de PDF (guides et référentiels CNIL) avec PyMuPDF.

Points traités :
  * **titres** : détectés par la typographie (taille ≥ 1,3 × corps de texte, ou gras plus grand) ;
    ils délimitent des sections et alimentent ``heading_path`` ;
  * **en-têtes / pieds de page** répétés et numéros de page : supprimés ;
  * **tableaux** (ex. référentiel des durées de conservation) : détectés avec
    ``page.find_tables()`` et linéarisés ligne par ligne au format « Colonne : valeur »,
    ce qui préserve l'association en-tête ↔ cellule (indispensable pour un tableau
    « finalité / durée / texte de référence ») ;
  * césures et espaces : normalisés (cf. :mod:`cleaning`).
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from pathlib import Path

import pymupdf

from ..schema import Section, SourceType
from .cleaning import normalize_text

log = logging.getLogger(__name__)

_PAGE_NUM = re.compile(r"^\s*(page\s*)?\d{1,3}(\s*/\s*\d{1,3})?\s*$", re.I)
_DIGITS = re.compile(r"\d+")


def _body_size(doc: pymupdf.Document) -> float:
    sizes: Counter = Counter()
    for page in doc:
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for span in line["spans"]:
                    sizes[round(span["size"], 1)] += len(span["text"].strip())
    return sizes.most_common(1)[0][0] if sizes else 10.0


def _repeated_lines(doc: pymupdf.Document, min_ratio: float = 0.4) -> set[str]:
    """Lignes (chiffres neutralisés) présentes sur une large part des pages : en-têtes/pieds."""
    if doc.page_count < 3:
        return set()
    counter: Counter = Counter()
    for page in doc:
        seen = set()
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                text = "".join(s["text"] for s in line["spans"]).strip()
                if text:
                    seen.add(_DIGITS.sub("#", text))
        counter.update(seen)
    return {t for t, n in counter.items() if n / doc.page_count >= min_ratio and len(t) < 120}


def _table_to_text(table) -> list[str]:
    """Linéarise un tableau : une entrée par ligne, « En-tête : cellule » séparés par des retours."""
    rows = table.extract()
    if not rows:
        return []
    header = [normalize_text((c or "").replace("\n", " ")) for c in rows[0]]
    out = []
    for row in rows[1:]:
        cells = [normalize_text((c or "").replace("\n", " ")) for c in row]
        if not any(cells):
            continue
        parts = []
        for h, c in zip(header, cells):
            if c and c not in {"/", "-"}:
                parts.append(f"{h} : {c}" if h else c)
        if parts:
            out.append("\n".join(parts))
    return out


def parse_pdf(
    path: Path,
    source_id: str,
    source_type: SourceType,
    title: str,
    url: str | None,
    min_chars: int = 60,
) -> list[Section]:
    doc = pymupdf.open(path)
    body = _body_size(doc)
    noise = _repeated_lines(doc)
    sections: list[Section] = []
    path_stack: list[tuple[float, str]] = []  # (taille de police, titre)
    buffer: list[str] = []
    buffer_page: int | None = None
    pending_heading: list[str] = []  # titres éclatés sur plusieurs lignes (« 3. » + « Objectif… »)

    def flush() -> None:
        nonlocal buffer_page
        text = normalize_text("\n".join(buffer))
        buffer.clear()
        if len(text) >= min_chars:
            sections.append(
                Section(
                    doc_id=f"{source_id}:{len(sections)}",
                    source_id=source_id,
                    source_type=source_type,
                    source_title=title,
                    text=text,
                    heading_path=[h for _, h in path_stack],
                    url=url,
                    page=buffer_page,
                )
            )
        buffer_page = None

    def push_heading(size: float, text: str) -> None:
        flush()
        # tolérance de 1,5 pt : « 1. » en 16 pt et « 3. » en 15 pt sont de même niveau
        while path_stack and path_stack[-1][0] <= size + 1.5:
            path_stack.pop()
        path_stack.append((size, text))

    for page_no, page in enumerate(doc, start=1):
        try:
            tables = page.find_tables().tables
        except Exception:  # pragma: no cover - find_tables peut échouer sur des PDF exotiques
            tables = []
        table_boxes = [pymupdf.Rect(t.bbox) for t in tables]
        items: list[tuple[float, str, object]] = []  # (y, kind, payload) pour garder l'ordre de lecture

        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                bbox = pymupdf.Rect(line["bbox"])
                if any(tb.intersects(bbox) for tb in table_boxes):
                    continue
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = "".join(s["text"] for s in spans).strip()
                if _PAGE_NUM.match(text) or _DIGITS.sub("#", text) in noise:
                    continue
                size = max(s["size"] for s in spans)
                if size >= body * 2.0:  # titre de couverture : déjà porté par source_title
                    continue
                is_heading = size >= body * 1.3 and len(text) < 150
                items.append((bbox.y0, "heading" if is_heading else "text", (round(size, 1), text)))
        for t in tables:
            items.append((t.bbox[1], "table", t))
        items.sort(key=lambda x: x[0])

        for _, kind, payload in items:
            if kind == "heading":
                size, text = payload
                pending_heading.append(text)
                # un titre numéroté seul (« 3. ») est complété par la ligne suivante
                if re.fullmatch(r"[\dIVXivx]+[.)]?", text):
                    continue
                push_heading(size, " ".join(pending_heading))
                pending_heading.clear()
                continue
            if pending_heading:
                push_heading(body * 1.3, " ".join(pending_heading))
                pending_heading.clear()
            if buffer_page is None:
                buffer_page = page_no
            if kind == "text":
                buffer.append(payload[1])
            else:  # tableau : chaque ligne devient une section autonome (unité de sens)
                flush()
                for row_text in _table_to_text(payload):
                    buffer_page = page_no
                    buffer.append(row_text)
                    flush()
    flush()
    log.info("%s : %d sections extraites (%d pages)", path.name, len(sections), doc.page_count)
    return sections
