"""Ingestion des sources déclarées dans ``data/sources.yaml``.

``download_sources`` récupère les fichiers (idempotent : un fichier présent n'est pas
re-téléchargé), ``load_sections`` les convertit en :class:`~legal_rag.schema.Section`.
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
from pathlib import Path
from typing import Any

import requests
import yaml

from ..config import Settings
from ..schema import Section
from .html import parse_html
from .juri import download_jurisprudence, load_jurisprudence
from .legi import load_code_du_travail
from .pdf import parse_pdf

log = logging.getLogger(__name__)

USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) legal-rag-student-project/1.0"


def read_manifest(settings: Settings) -> list[dict[str, Any]]:
    with open(settings.path("paths.sources"), encoding="utf-8") as fh:
        return yaml.safe_load(fh)["sources"]


def _source_type(src: dict[str, Any]) -> str:
    if src["kind"] == "legi_parquet":
        return "code"
    if src["kind"] == "juri_parquet":
        return "juri"
    return "service_public" if src["id"].startswith("sp_") else "cnil"


def local_path(settings: Settings, src: dict[str, Any]) -> Path:
    raw_dir = settings.path("paths.raw_dir")
    if src.get("file"):
        return raw_dir / src["file"]
    sub = "service_public" if _source_type(src) == "service_public" else "cnil"
    return raw_dir / sub / f"{src['id']}.html"


def download_sources(settings: Settings, force: bool = False, pause: float = 0.5) -> dict[str, str]:
    """Télécharge chaque source ; renvoie {id: statut}. Les échecs n'interrompent pas le lot."""
    status: dict[str, str] = {}
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    for src in read_manifest(settings):
        dest = local_path(settings, src)
        if dest.exists() and dest.stat().st_size > 0 and not force:
            status[src["id"]] = "déjà présent"
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        if src["kind"] == "juri_parquet":
            try:
                n = download_jurisprudence(src["url"], dest, session,
                                           chamber=settings.get("corpus.juri_chamber", "Chambre sociale"),
                                           min_year=int(settings.get("corpus.juri_min_year", 2015)))
                status[src["id"]] = f"ok ({n} arrêts)"
            except Exception as exc:  # réseau, format… : on n'interrompt pas le lot
                status[src["id"]] = f"ÉCHEC : {exc}"
                log.warning("Téléchargement impossible pour %s : %s", src["id"], exc)
            continue
        try:
            resp = session.get(src["url"], timeout=60)
            resp.raise_for_status()
            dest.write_bytes(resp.content)
            status[src["id"]] = f"ok ({len(resp.content) / 1024:.0f} Ko)"
            time.sleep(pause)  # politesse envers les serveurs publics
        except requests.RequestException as exc:
            status[src["id"]] = f"ÉCHEC : {exc}"
            log.warning("Téléchargement impossible pour %s : %s", src["id"], exc)
    return status


def load_sections(settings: Settings) -> list[Section]:
    """Extrait toutes les sources disponibles localement."""
    sections: list[Section] = []
    for src in read_manifest(settings):
        path = local_path(settings, src)
        if not path.exists():
            log.warning("Source absente (lancer scripts/download_sources.py) : %s", src["id"])
            continue
        stype = _source_type(src)
        if src["kind"] == "legi_parquet":
            secs = load_code_du_travail(
                path,
                source_id=src["id"],
                title=src["title"],
                keep_states=tuple(settings.get("corpus.legi_keep_states", ["VIGUEUR"])),
                prefixes=tuple(settings.get("corpus.legi_prefixes", ["L", "R", "D"])),
            )
        elif src["kind"] == "juri_parquet":
            secs = load_jurisprudence(path, source_id=src["id"])
        elif src["kind"] == "pdf":
            secs = parse_pdf(path, src["id"], stype, _short_title(src["title"]), src["url"])
        elif src["kind"] == "html":
            secs = parse_html(path.read_text(encoding="utf-8", errors="replace"), src["id"], stype,
                              _short_title(src["title"]), src["url"])
        else:
            raise ValueError(f"Type de source inconnu : {src['kind']}")
        for s in secs:
            s.metadata.setdefault("license", src.get("license"))
        log.info("%-32s %5d sections", src["id"], len(secs))
        sections.extend(secs)
    return sections


def _short_title(title: str) -> str:
    return re.sub(r"\s+", " ", title).strip()


def corpus_fingerprint(sections: list[Section]) -> str:
    h = hashlib.sha256()
    for s in sections:
        h.update(s.doc_id.encode())
        h.update(s.text.encode())
    return h.hexdigest()[:16]
