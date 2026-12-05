"""Ingestion de la jurisprudence de la Cour de cassation (base JURI / API Judilibre).

Source : export Judilibre publié sur Hugging Face (``antoinejeannot/jurisprudence``,
Licence Ouverte 2.0). Le fichier complet pèse 1,7 Go, dont 1,6 Go pour le seul texte
intégral des décisions : on ne télécharge que les colonnes utiles grâce à des requêtes
HTTP « Range » sur le parquet distant, puis on filtre :

  * **Chambre sociale** (contentieux du droit du travail) ;
  * arrêts **publiés au Bulletin** (ceux qui fixent ou précisent la jurisprudence) ;
  * rendus depuis ``min_year``.

Chaque arrêt devient une :class:`Section` dont le texte est son **sommaire officiel**
(le principe dégagé par la Cour), complété des textes visés et de la solution. Le texte
intégral, long et procédural, dégraderait la recherche sans apporter d'information
juridique supplémentaire pour des questions simples.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path

import pandas as pd
import requests

from ..schema import Section
from .cleaning import normalize_text, strip_html

log = logging.getLogger(__name__)

COLUMNS = ["id", "number", "ecli", "chamber", "decision_date", "solution", "summary", "themes", "visa",
           "publication", "formation"]
DECISION_URL = "https://www.courdecassation.fr/decision/{id}"
_MONTHS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
           "novembre", "décembre"]


class _HttpRangeFile(io.RawIOBase):
    """Fichier distant en lecture seule : chaque ``read`` devient une requête HTTP Range."""

    def __init__(self, url: str, session: requests.Session):
        self.session = session
        head = session.head(url, allow_redirects=True, timeout=60)
        head.raise_for_status()
        self.url = head.url
        self.size = int(session.head(self.url, timeout=60).headers["content-length"])
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n < 0:
            n = self.size - self.pos
        if n <= 0:
            return b""
        resp = self.session.get(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"}, timeout=600)
        resp.raise_for_status()
        self.pos += len(resp.content)
        return resp.content

    def readinto(self, buf) -> int:
        data = self.read(len(buf))
        buf[: len(data)] = data
        return len(data)


def download_jurisprudence(url: str, dest: Path, session: requests.Session, chamber: str = "Chambre sociale",
                           min_year: int = 2015) -> int:
    """Télécharge (colonnes utiles uniquement), filtre et enregistre un parquet compact. Renvoie le nb d'arrêts."""
    import pyarrow.parquet as pq

    table = pq.ParquetFile(_HttpRangeFile(url, session)).read(columns=COLUMNS)
    df = table.to_pandas()
    published = df["publication"].map(lambda p: p is not None and "Publié au Bulletin" in list(p))
    df = df[(df["chamber"] == chamber) & published & (df["decision_date"] >= f"{min_year}-01-01")]
    df = df[df["summary"].fillna("").str.strip().str.len() > 0]
    df = df.assign(visa=df["visa"].map(lambda v: [x["title"] for x in v] if v is not None else []))
    df = df.drop(columns=["publication"]).sort_values("decision_date").reset_index(drop=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(dest, index=False)
    log.info("Jurisprudence : %d arrêts retenus (%s, publiés au Bulletin, depuis %d)", len(df), chamber, min_year)
    return len(df)


def _french_date(iso: str) -> str:
    y, m, d = iso[:10].split("-")
    return f"{int(d)}{'er' if d == '01' else ''} {_MONTHS[int(m) - 1]} {y}"


def decision_title(row) -> str:
    """« Cass. soc., 12 mars 2020, n° 18-21.345 »."""
    return f"Cass. soc., {_french_date(row.decision_date)}, n° {row.number}"


def load_jurisprudence(parquet_path: Path, source_id: str = "juri_cass_soc") -> list[Section]:
    df = pd.read_parquet(parquet_path)
    sections: list[Section] = []
    for row in df.itertuples(index=False):
        summary = normalize_text(row.summary or "")
        if not summary:
            continue
        parts = [summary]
        visa = [strip_html(v).replace("\n", " ") for v in (row.visa if row.visa is not None else []) if v]
        if visa:
            parts.append("Textes visés : " + " ; ".join(visa))
        if row.solution:
            parts.append(f"Solution : {row.solution}")
        themes = [normalize_text(t) for t in (row.themes if row.themes is not None else []) if t]
        sections.append(
            Section(
                doc_id=f"{source_id}:{row.id}",
                source_id=source_id,
                source_type="juri",
                source_title=decision_title(row),
                text="\n\n".join(parts),
                heading_path=themes[:3],
                url=DECISION_URL.format(id=row.id),
                metadata={"ecli": row.ecli, "number": row.number, "date": row.decision_date[:10],
                          "solution": row.solution, "formation": row.formation},
            )
        )
    log.info("Jurisprudence : %d arrêts", len(sections))
    return sections
