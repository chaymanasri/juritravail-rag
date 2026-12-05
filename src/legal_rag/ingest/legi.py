"""Ingestion du Code du travail (export Légifrance / base LEGI au format parquet).

Chaque article en vigueur devient une :class:`Section` portant :
  * son numéro normalisé (``L1221-19``) ;
  * sa hiérarchie (Partie > Livre > Titre > Chapitre > Section) — utilisée comme
    en-tête contextuel lors de l'indexation et comme fil d'Ariane dans l'interface ;
  * l'URL Légifrance de l'article pour la citation.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from ..schema import Section
from .cleaning import clean_section_path, normalize_text, strip_html

log = logging.getLogger(__name__)

LEGIFRANCE_ARTICLE_URL = "https://www.legifrance.gouv.fr/codes/article_lc/{id}"


def load_code_du_travail(
    parquet_path: Path,
    source_id: str = "code_travail",
    title: str = "Code du travail",
    keep_states: tuple[str, ...] = ("VIGUEUR",),
    prefixes: tuple[str, ...] = ("L", "R", "D"),
) -> list[Section]:
    df = pd.read_parquet(parquet_path)
    n_total = len(df)
    df = df[df["etat"].isin(keep_states)]
    df = df[df["num"].fillna("").str[:1].isin(prefixes)]
    df = df.sort_values("num")
    log.info("Code du travail : %d articles retenus sur %d", len(df), n_total)

    sections: list[Section] = []
    seen: set[str] = set()
    for row in df.itertuples(index=False):
        num = str(row.num).strip()
        if num in seen:  # garde-fou : une seule version par numéro
            continue
        seen.add(num)
        # texteHtml conserve la structure (alinéas, énumérations 1°, 2°…) ; repli sur texte brut
        text = strip_html(row.texteHtml) if getattr(row, "texteHtml", None) else normalize_text(row.texte)
        if not text:
            continue
        nota = normalize_text(row.nota or "")
        if nota:
            text += f"\n\nNOTA : {nota}"
        path = clean_section_path(row.fullSectionsTitre or "")
        sections.append(
            Section(
                doc_id=f"{source_id}:{num}",
                source_id=source_id,
                source_type="code",
                source_title=title,
                text=text,
                heading_path=path,
                article_num=num,
                url=LEGIFRANCE_ARTICLE_URL.format(id=row.id),
                metadata={
                    "legi_id": row.id,
                    "partie": "législative" if num.startswith("L") else "réglementaire",
                    "date_debut": _ms_to_date(row.dateDebut),
                },
            )
        )
    return sections


def _ms_to_date(value) -> str | None:
    try:
        return pd.to_datetime(int(value), unit="ms").date().isoformat()
    except (TypeError, ValueError):
        return None
