"""Utilitaires linguistiques : références d'articles, tokenisation BM25 française."""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

# « L. 1221-19 », « article L1221-19 », « R.4624-10 », « l 3121-27 », « D 3171-16 » -> « L1221-19 »
ARTICLE_REF = re.compile(r"\b([LRD])\s*\.?\s*(\d{3,4}(?:\s*-\s*\d+){1,3})\b", re.I)


# traits d'union typographiques produits par les LLM (insécable U+2011, demi-cadratin…) -> « - »
_DASHES = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2212": "-"})


def normalize_article_refs(text: str) -> str:
    text = text.translate(_DASHES)
    return ARTICLE_REF.sub(lambda m: m.group(1).upper() + re.sub(r"\s+", "", m.group(2)), text)


def find_article_refs(text: str) -> list[str]:
    """Références d'articles normalisées, dans l'ordre d'apparition, sans doublon."""
    seen: dict[str, None] = {}
    for m in ARTICLE_REF.finditer(text.translate(_DASHES)):
        seen[m.group(1).upper() + re.sub(r"\s+", "", m.group(2))] = None
    return list(seen)


_TOKEN = re.compile(r"[lrd]\d{3,4}(?:-\d+)+|\d+(?:[.,]\d+)?|[a-zà-ÿœæ]+", re.I)

# Mots vides français + termes trop fréquents dans le corpus pour être discriminants.
_EXTRA_STOP = {"article", "articles", "code", "travail", "dispositions", "présent", "présente", "conditions"}


@lru_cache(maxsize=1)
def _stopwords() -> frozenset[str]:
    from bm25s.stopwords import STOPWORDS_FRENCH

    return frozenset(_strip_accents(w) for w in STOPWORDS_FRENCH) | frozenset(_EXTRA_STOP)


@lru_cache(maxsize=1)
def _stemmer():
    import Stemmer

    return Stemmer.Stemmer("french")


def _strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def bm25_tokenize(text: str) -> list[str]:
    """Tokenisation pour BM25 : refs d'articles conservées, mots vides retirés, racinisation Snowball."""
    text = normalize_article_refs(text).lower().replace("’", "'")
    stop = _stopwords()
    stem = _stemmer()
    out = []
    for tok in _TOKEN.findall(text):
        if re.fullmatch(r"[lrd]\d{3,4}(?:-\d+)+", tok):
            out.append(tok)  # référence d'article : jeton exact
            continue
        bare = _strip_accents(tok)
        if bare in stop or len(bare) < 2:
            continue
        out.append(stem.stemWord(bare))
    return out


# ---------------------------------------------------------------------------
# Expansion de requête : vocabulaire courant -> terminologie juridique.
# Les justiciables écrivent « mon patron veut me virer », le Code dit « l'employeur
# envisage de licencier ». Ni BM25 ni un petit modèle d'embedding ne comblent bien
# cet écart ; un lexique ciblé, déterministe et explicable, le fait à coût nul.
# ---------------------------------------------------------------------------
_LEXICON: list[tuple[str, str]] = [
    (r"\b(vir(er|é|ée|e|és)|renvoy(er|é|ée)|mis(e)? à la porte|lourd(er|é))\b", "licenciement licencier"),
    (r"\b(patron|boss|chef|n\+1)\b", "employeur"),
    (r"\b(boulot|job|taf)\b", "emploi travail"),
    (r"\bheures? sup\b", "heures supplémentaires"),
    (r"\b(arr[eê]t maladie|malade)\b", "arrêt de travail maladie suspension du contrat"),
    (r"\b(vacances|rtt)\b", "congés payés"),
    (r"\b(fiche|bulletin|feuille) de (paie|paye|salaire)\b", "bulletin de paie"),
    (r"\b(bosser|bosse|bossé)\b", "travailler"),
    (r"\b(prud'?hom\w*)\b", "conseil de prud'hommes action en justice prescription"),
    (r"\b(d[ée]missionner|quitter mon (poste|emploi))\b", "démission"),
    (r"\b(rupture conv\w*|rc)\b", "rupture conventionnelle"),
    (r"\b(harc[eè]l\w*)\b", "harcèlement moral sexuel"),
    (r"\b(enceinte|grossesse|b[ée]b[ée])\b", "maternité congé de maternité grossesse"),
    (r"\b(t[ée]l[ée]travail|remote|à distance)\b", "télétravail"),
    (r"\b(cam[ée]ras?|film\w*)\b", "vidéosurveillance"),
    (r"\b(smic|salaire minimum)\b", "salaire minimum interprofessionnel de croissance"),
    (r"\b(p[ée]riode d'essai|essai)\b", "période d'essai"),
    (r"\b(pr[ée]avis)\b", "préavis délai-congé"),
    (r"\b(pause)\b", "temps de pause"),
    (r"\b(dimanche)\b", "repos dominical"),
    (r"\b(nuit)\b", "travail de nuit"),
    (r"\b(cdd)\b", "contrat à durée déterminée"),
    (r"\b(cdi)\b", "contrat à durée indéterminée"),
    (r"\b(cse|d[ée]l[ée]gu[ée]s? du personnel)\b", "comité social et économique"),
    (r"\b(sanction|avertissement|mise à pied)\b", "sanction disciplinaire procédure disciplinaire"),
    (r"\b(accident (du|de) travail)\b", "accident du travail"),
]
_LEXICON_RE = [(re.compile(p, re.I), exp) for p, exp in _LEXICON]


def expand_query(query: str) -> str:
    """Ajoute entre parenthèses les termes juridiques correspondant au vocabulaire courant."""
    extra: list[str] = []
    low = query.lower()
    for rx, expansion in _LEXICON_RE:
        if rx.search(low):
            for term in expansion.split():
                if term not in low and term not in extra:
                    extra.append(term)
    return f"{query} ({' '.join(extra)})" if extra else query


# ---------------------------------------------------------------------------
# Normalisation de la sortie des LLM. Certains modèles (gpt-oss) emploient une typographie
# fine — espaces insécables (U+00A0, U+202F), traits d'union insécables (U+2011) — et des
# crochets pleine chasse pour les citations (« 【1】 »). Sans normalisation, la vérification
# des citations, des articles et des valeurs chiffrées serait contournée.
# ---------------------------------------------------------------------------
_SPACES_MAP = str.maketrans({"\u00a0": " ", "\u202f": " ", "\u2009": " ", "\u2007": " "})
_FULLWIDTH_CITE = re.compile(r"【\s*(\d+(?:\s*[,;†\-–]\s*\d+)*)[^】]*】")


def normalize_llm_text(text: str) -> str:
    text = text.translate(_DASHES).translate(_SPACES_MAP)
    return _FULLWIDTH_CITE.sub(lambda m: "[" + re.sub(r"[†\s]", "", m.group(1)) + "]", text)
