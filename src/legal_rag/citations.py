"""Vérification post-génération des citations (lutte contre les hallucinations).

Quatre contrôles :
1. les marqueurs ``[n]`` renvoient à une source réellement fournie (sinon ils sont retirés) ;
2. tout numéro d'article cité dans la réponse figure dans les sources fournies
   (texte ou libellé) — sinon avertissement « article non vérifié » ;
3. **fidélité numérique** : toute quantité de la réponse (« 8 jours », « 25 % », « quatre mois »)
   doit apparaître dans les sources, en chiffres ou en lettres — sinon avertissement. En droit,
   l'erreur la plus dangereuse est un délai ou un montant faux, et c'est aussi la plus facile à vérifier ;
4. une réponse sans aucune citation est signalée (confiance abaissée).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .schema import Citation, ScoredChunk
from .text_utils import find_article_refs, normalize_article_refs

_CITE = re.compile(r"\[(\d+(?:\s*[,;\-–]\s*\d+)*)\]")
_LONE_CITATION_BULLET = re.compile(r"^\s*[-*•]\s*(\[\d+\]\s*)+[.:]?\s*$", re.M)

_UNITS = r"(jours?|mois|ans?|années?|semaines?|heures?|minutes?|%|€|euros?)"
_UNIT_CANON = {"jour": "jour", "mois": "mois", "an": "an", "année": "an", "semaine": "semaine", "heure": "heure",
               "minute": "minute", "%": "%", "€": "€", "euro": "€"}
# (?<![/\d]) : « 1/4 mois de salaire » est une fraction, pas une durée de 4 mois
_QTY_DIGITS = re.compile(r"(?<![/\d.,])(\d+(?:[.,]\d+)?)\s*" + _UNITS, re.I)


def _french_numbers() -> dict[str, int]:
    """Nombres de 1 à 99 en toutes lettres (« trente-six », « vingt et un », « quatre-vingt-dix »…)."""
    units = ["", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix", "onze", "douze",
             "treize", "quatorze", "quinze", "seize", "dix-sept", "dix-huit", "dix-neuf"]
    tens = {20: "vingt", 30: "trente", 40: "quarante", 50: "cinquante", 60: "soixante"}
    words = {w: i for i, w in enumerate(units) if w}
    words["une"] = 1
    for t, tw in tens.items():
        words[tw] = t
        for u in range(1, 10 if t < 60 else 20):
            words[f"{tw} et un" if u == 1 else f"{tw}-{units[u]}"] = t + u
    words["quatre-vingts"] = 80
    for u in range(1, 20):
        words[f"quatre-vingt-{units[u]}"] = 80 + u
    words["cent"] = 100
    return words


_NUM_WORDS = _french_numbers()
_QTY_WORDS = re.compile(r"\b(" + "|".join(sorted(_NUM_WORDS, key=len, reverse=True)) + r")\s+" + _UNITS, re.I)
# « deux jours et demi » = 2,5 jours
_HALF = re.compile(r"\b(" + "|".join(sorted(_NUM_WORDS, key=len, reverse=True)) + r")\s+" + _UNITS + r"\s+et\s+demie?", re.I)


def _canon_unit(u: str) -> str:
    u = u.lower().rstrip("s") if u.lower() not in ("mois",) else "mois"
    return _UNIT_CANON.get(u, u)


def extract_quantities(text: str) -> set[tuple[float, str]]:
    """{(valeur, unité)} exprimées en chiffres ou en lettres."""
    out: set[tuple[float, str]] = set()
    for m in _QTY_DIGITS.finditer(text):
        out.add((float(m.group(1).replace(",", ".")), _canon_unit(m.group(2))))
    for m in _QTY_WORDS.finditer(text):
        out.add((float(_NUM_WORDS[m.group(1).lower()]), _canon_unit(m.group(2))))
    for m in _HALF.finditer(text):
        out.add((_NUM_WORDS[m.group(1).lower()] + 0.5, _canon_unit(m.group(2))))
    return out


@dataclass
class CitationReport:
    text: str
    citations: list[Citation] = field(default_factory=list)
    invalid_indices: list[int] = field(default_factory=list)
    unverified_articles: list[str] = field(default_factory=list)
    unverified_quantities: list[str] = field(default_factory=list)
    has_citations: bool = False

    @property
    def warnings(self) -> list[str]:
        w = []
        if self.invalid_indices:
            w.append(f"Citations invalides retirées : {', '.join(f'[{i}]' for i in self.invalid_indices)}.")
        if self.unverified_articles:
            w.append(
                "Article(s) mentionné(s) sans figurer dans les sources retrouvées (à vérifier) : "
                + ", ".join(self.unverified_articles) + "."
            )
        if self.unverified_quantities:
            w.append(
                "Valeur(s) absente(s) des sources retrouvées (possible erreur du modèle, à vérifier) : "
                + ", ".join(self.unverified_quantities) + "."
            )
        if not self.has_citations:
            w.append("La réponse ne cite aucune source : à considérer avec prudence.")
        return w


def _expand(group: str) -> list[int]:
    out: list[int] = []
    for part in re.split(r"\s*[,;]\s*", group):
        if re.search(r"[-–]", part):
            a, b = [int(x) for x in re.split(r"\s*[-–]\s*", part)]
            out.extend(range(min(a, b), max(a, b) + 1))
        elif part.strip():
            out.append(int(part))
    return out


def check_citations(answer: str, sources: list[ScoredChunk]) -> CitationReport:
    n = len(sources)
    used: list[int] = []
    invalid: list[int] = []

    def repl(m: re.Match) -> str:
        idx = _expand(m.group(1))
        good = [i for i in idx if 1 <= i <= n]
        invalid.extend(i for i in idx if not 1 <= i <= n)
        for i in good:
            if i not in used:
                used.append(i)
        return "".join(f"[{i}]" for i in good)

    cleaned = _CITE.sub(repl, answer)
    cleaned = _LONE_CITATION_BULLET.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    # articles mentionnés dans la réponse vs articles présents dans le contexte
    context_refs: set[str] = set()
    for sc in sources:
        if sc.chunk.article_num:
            context_refs.add(sc.chunk.article_num)
        context_refs.update(find_article_refs(sc.chunk.text))
    answer_refs = find_article_refs(normalize_article_refs(cleaned))
    unverified = [r for r in answer_refs if r not in context_refs]

    # fidélité numérique : quantités de la réponse absentes de toutes les sources
    source_qty: set[tuple[float, str]] = set()
    for sc in sources:
        # embed_text = en-tête (titres de section) + texte : « Contrat entre 1 mois et 2 mois » est un titre
        source_qty |= extract_quantities(sc.chunk.embed_text or sc.chunk.text)
    answer_qty = extract_quantities(cleaned)
    unverified_qty = sorted(f"{v:g} {u}" for v, u in answer_qty - source_qty)

    citations = []
    for i in used:
        c = sources[i - 1].chunk
        quote = c.text[:220].rsplit(" ", 1)[0] + ("…" if len(c.text) > 220 else "")
        citations.append(Citation(index=i, label=c.label, url=c.url, chunk_id=c.chunk_id, quote=quote))
    return CitationReport(cleaned, citations, sorted(set(invalid)), unverified, unverified_qty, has_citations=bool(used))
