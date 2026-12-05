"""Nettoyage de texte commun à toutes les sources."""

from __future__ import annotations

import html
import re
import unicodedata

_SOFT_HYPHEN = "­"
_ZERO_WIDTH = re.compile(r"[​‌‍﻿]")
_SPACES = re.compile(r"[ \t   ]+")
_MULTI_NL = re.compile(r"\n{3,}")
# mot coupé en fin de ligne dans les PDF : "rému-\nnération" -> "rémunération"
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_LIGATURES = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "œ": "œ"}


def normalize_text(text: str) -> str:
    """Normalisation sûre : entités HTML, Unicode NFC, espaces, césures, ligatures."""
    if not text:
        return ""
    text = html.unescape(text)
    text = unicodedata.normalize("NFC", text)
    for lig, rep in _LIGATURES.items():
        text = text.replace(lig, rep)
    text = text.replace(_SOFT_HYPHEN, "")
    text = _ZERO_WIDTH.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = _SPACES.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _MULTI_NL.sub("\n\n", text)
    return text.strip()


def clean_section_path(raw: str) -> list[str]:
    """« Partie législative &gt; Livre II : … &gt; Section 4 : Période d'essai. » -> liste propre."""
    if not raw:
        return []
    raw = html.unescape(raw)
    parts = [re.sub(r"\s+", " ", p).strip(" .") for p in raw.split(">")]
    return [p for p in parts if p]


def strip_html(fragment: str) -> str:
    """Conversion HTML -> texte en conservant les retours à la ligne structurants."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(fragment or "", "lxml")
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for block in soup.find_all(["p", "li", "div", "tr", "h1", "h2", "h3", "h4"]):
        block.append("\n")
    return normalize_text(soup.get_text())
