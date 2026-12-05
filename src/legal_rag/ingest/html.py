"""Extraction structurée de pages HTML institutionnelles (CNIL, Service-Public.fr).

Stratégie :
  1. isoler le contenu principal (<article>, sinon <main>, sinon <body>) ;
  2. supprimer la « chrome » de la page (navigation, pieds de page, boutons, scripts…) ;
  3. parcourir le DOM dans l'ordre et découper en sections à chaque titre h1–h4,
     en conservant le chemin de titres (``heading_path``) pour le contexte et la citation.
"""

from __future__ import annotations

import re

from bs4 import BeautifulSoup, NavigableString, Tag

from ..schema import Section, SourceType
from .cleaning import normalize_text

_NOISE_TAGS = ["script", "style", "noscript", "nav", "footer", "header", "aside", "form", "button", "svg", "iframe"]
# classes/ids de blocs parasites (partage, fil d'Ariane, notation, bannières…)
_NOISE_PATTERN = re.compile(
    r"breadcrumb|share|social|cookie|newsletter|notation|rating|sp-tooltip-content|skip|banner|"
    r"related|see-also|pagination|print|feedback|sp-link--label|menu|toolbar",
    re.I,
)
_HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4}
_BLOCKS = {"p", "li", "td", "th", "dd", "dt", "blockquote", "pre"}


def _main_content(soup: BeautifulSoup) -> Tag:
    for selector in ["article", "main", "[role=main]", "#main-content", "body"]:
        node = soup.select_one(selector)
        if node and len(node.get_text(strip=True)) > 300:
            return node
    return soup


def _strip_noise(root: Tag) -> None:
    # infobulles : on garde le terme, on supprime la définition (CNIL : boutons de glossaire,
    # Service-Public : <span role="tooltip">: titleContent</span>)
    for tip in root.select("[role=tooltip]"):
        tip.decompose()
    for btn in root.select("button.glossary-tooltips"):
        btn.replace_with(btn.get_text())
    for tag in root.find_all(_NOISE_TAGS):
        tag.decompose()
    for tag in root.find_all(True):
        if getattr(tag, "decomposed", False) or tag.attrs is None:
            continue
        attrs = " ".join(tag.get("class") or []) + " " + (tag.get("id") or "")
        if attrs.strip() and _NOISE_PATTERN.search(attrs):
            tag.decompose()


def _block_text(tag: Tag) -> str:
    # on évite de dupliquer le texte des blocs imbriqués (ex. <li><p>…</p></li>)
    parts = []
    for child in tag.descendants:
        if isinstance(child, NavigableString):
            parent_block = child.find_parent(list(_BLOCKS | set(_HEADINGS)))
            if parent_block is tag:
                parts.append(str(child))
    return normalize_text("".join(parts).replace("\n", " "))


def parse_html(
    raw_html: str,
    source_id: str,
    source_type: SourceType,
    title: str,
    url: str | None,
    min_chars: int = 40,
) -> list[Section]:
    soup = BeautifulSoup(raw_html, "lxml")
    root = _main_content(soup)
    _strip_noise(root)

    sections: list[Section] = []
    path: list[tuple[int, str]] = []
    buffer: list[str] = []

    def flush() -> None:
        text = normalize_text("\n".join(buffer))
        buffer.clear()
        if len(text) >= min_chars:
            heading_path = [h for _, h in path]
            sections.append(
                Section(
                    doc_id=f"{source_id}:{len(sections)}",
                    source_id=source_id,
                    source_type=source_type,
                    source_title=title,
                    text=text,
                    heading_path=heading_path,
                    url=url,
                )
            )

    for el in root.find_all(list(_HEADINGS) + list(_BLOCKS)):
        if el.name in _HEADINGS:
            heading = normalize_text(el.get_text(" "))
            if not heading:
                continue
            flush()
            level = _HEADINGS[el.name]
            while path and path[-1][0] >= level:
                path.pop()
            if level > 1:  # le h1 = titre de page, déjà porté par source_title
                path.append((level, heading))
            continue
        text = _block_text(el)
        if not text:
            continue
        if el.name == "li":
            text = "- " + text
        if not buffer or buffer[-1] != text:  # dédoublonnage des blocs répétés (onglets)
            buffer.append(text)
    flush()
    return sections
