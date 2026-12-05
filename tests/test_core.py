"""Tests unitaires des briques déterministes (pas de modèle à télécharger)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from legal_rag.chunking import TokenChunker, build_header  # noqa: E402
from legal_rag.citations import check_citations, extract_quantities  # noqa: E402,F401
from legal_rag.ingest.cleaning import clean_section_path, normalize_text  # noqa: E402
from legal_rag.ingest.html import parse_html  # noqa: E402
from legal_rag.schema import Chunk, ScoredChunk, Section  # noqa: E402
from legal_rag.text_utils import bm25_tokenize, expand_query, find_article_refs, normalize_article_refs  # noqa: E402


def _word_count(text: str) -> int:
    return len(text.split())


def _sc(article: str | None, text: str, source_id: str = "code_travail") -> ScoredChunk:
    c = Chunk(chunk_id=f"{article}#0", doc_id=str(article), source_id=source_id, source_type="code",
              source_title="Code du travail", text=text, embed_text=text, article_num=article)
    return ScoredChunk(c, 1.0)


# --------------------------------------------------------------------------- text_utils
def test_article_refs_are_normalized():
    assert normalize_article_refs("voir l'article L. 1221-19 et R.4624-10") == "voir l'article L1221-19 et R4624-10"
    assert find_article_refs("articles L1237-11, L. 1237-13 et L1237-11") == ["L1237-11", "L1237-13"]
    assert find_article_refs("l'article L 1242-8-1") == ["L1242-8-1"]


def test_bm25_tokenizer_keeps_article_numbers_and_stems():
    toks = bm25_tokenize("Les licenciements prévus à l'article L. 1232-2")
    assert "l1232-2" in toks
    assert "les" not in toks
    assert any(t.startswith("licenci") for t in toks)


def test_query_expansion_maps_colloquial_terms():
    q = expand_query("Mon patron peut-il me virer ?")
    assert "employeur" in q and "licenciement" in q
    # pas de dérive : « congé de maternité » ne doit pas devenir « congés payés »
    assert "payés" not in expand_query("Quelle est la durée du congé de maternité ?")


# --------------------------------------------------------------------------- cleaning
def test_normalize_text_fixes_hyphenation_and_entities():
    assert normalize_text("rému-\nnération &amp; primes  ") == "rémunération & primes"


def test_clean_section_path():
    raw = "Partie législative   &gt; Livre II : Le contrat &gt; Section 4 : Période d'essai."
    assert clean_section_path(raw) == ["Partie législative", "Livre II : Le contrat", "Section 4 : Période d'essai"]


def test_html_parser_builds_heading_path_and_drops_noise():
    html = """
    <html><body><nav>menu</nav><main>
      <h1>Titre</h1>
      <h2>Durée</h2><p>La durée maximale est de <button class="glossary-tooltips">deux mois</button> pour un employé.</p>
      <h3>Cadre</h3><p>Pour un cadre, la durée maximale est de quatre mois selon le texte applicable.</p>
      <footer>pied</footer>
    </main></body></html>"""
    secs = parse_html(html * 1, "x", "cnil", "Guide", None, min_chars=10)
    assert [s.heading_path for s in secs] == [["Durée"], ["Durée", "Cadre"]]
    assert "deux mois" in secs[0].text
    assert all("menu" not in s.text and "pied" not in s.text for s in secs)


# --------------------------------------------------------------------------- chunking
def test_short_article_is_one_chunk_with_context_header():
    sec = Section(doc_id="code:L1", source_id="code", source_type="code", source_title="Code du travail",
                  text="Le salarié a droit à un congé.", heading_path=["Partie législative", "Section 1 : Congés"],
                  article_num="L1")
    chunks = TokenChunker(_word_count, max_tokens=50, overlap_tokens=5).chunk_section(sec)
    assert len(chunks) == 1
    assert chunks[0].embed_text.startswith(build_header(sec))
    assert "Section 1 : Congés" in chunks[0].embed_text
    assert chunks[0].text == sec.text


def test_long_section_is_split_with_overlap_and_budget():
    paras = [f"Alinéa {i} " + "mot " * 20 for i in range(12)]
    sec = Section(doc_id="g:0", source_id="g", source_type="cnil", source_title="Guide", text="\n".join(paras))
    chunker = TokenChunker(_word_count, max_tokens=80, overlap_tokens=25, min_tokens=5)
    chunks = chunker.chunk_section(sec)
    assert len(chunks) > 2
    assert all(c.n_tokens <= 80 for c in chunks)
    # chevauchement : le dernier alinéa d'un chunk est repris au début du suivant
    assert chunks[0].text.split("\n")[-1] == chunks[1].text.split("\n")[0]


# --------------------------------------------------------------------------- citations
def test_citations_validated_and_hallucinated_articles_flagged():
    sources = [_sc("L1221-19", "durée maximale de quatre mois"), _sc("L1221-21", "renouvelée une fois")]
    report = check_citations("La durée est de 4 mois [1], renouvelable [2][5]. Voir aussi l'article L9999-1.", sources)
    assert [c.index for c in report.citations] == [1, 2]
    assert report.invalid_indices == [5]
    assert "[5]" not in report.text
    assert report.unverified_articles == ["L9999-1"]
    assert report.has_citations


def test_citation_ranges_and_missing_citations():
    sources = [_sc(f"L{i}", "texte") for i in range(1, 4)]
    assert [c.index for c in check_citations("Voir [1-3].", sources).citations] == [1, 2, 3]
    assert not check_citations("Aucune source.", sources).has_citations


def test_numeric_faithfulness_detects_invented_values():
    sources = [_sc("L1221-19", "Pour les cadres, de quatre mois. Délai de quarante-huit heures."),
               _sc("L3141-3", "un congé de deux jours et demi ouvrables par mois")]
    ok = check_citations("Cadre : 4 mois [1], prévenance 48 heures [1], 2,5 jours par mois [2].", sources)
    assert ok.unverified_quantities == []
    bad = check_citations("La période d'essai est de 8 jours maximum [1].", sources)
    assert bad.unverified_quantities == ["8 jour"]
    assert any("Valeur" in w for w in bad.warnings)


def test_lone_citation_bullets_are_removed():
    sources = [_sc("L1", "texte")]
    rep = check_citations("**Détails** :\n- [1]\n- Une vraie phrase [1].", sources)
    assert "- [1]\n" not in rep.text and "Une vraie phrase [1]." in rep.text


def test_french_number_words():
    q = extract_quantities("trente-six mois, soixante-dix jours, vingt et un ans et quatre-vingt-dix minutes")
    assert {(36.0, "mois"), (70.0, "jour"), (21.0, "an"), (90.0, "minute")} <= q


def test_quantities_in_section_titles_count_as_grounded():
    c = Chunk(chunk_id="g#0", doc_id="g", source_id="sp", source_type="service_public", source_title="Fiche",
              text="La période d'essai est de 3 jours maximum.",
              embed_text="Fiche › Contrat entre 1 mois et 2 mois\nLa période d'essai est de 3 jours maximum.")
    rep = check_citations("Pour un contrat de 1 à 2 mois, 3 jours maximum [1].", [ScoredChunk(c, 1.0)])
    assert rep.unverified_quantities == []


def test_typographic_hyphens_in_article_refs():
    # gpt-oss écrit « L1221\u201119 » avec un trait d'union insécable
    assert find_article_refs("article L1221\u201119 et L\u00a01234\u20139") == ["L1221-19", "L1234-9"]
    sources = [_sc("L1221-19", "texte")]
    assert check_citations("Selon l'article L9999\u20111 [1].", sources).unverified_articles == ["L9999-1"]


def test_llm_output_normalization():
    from legal_rag.text_utils import normalize_llm_text
    out = normalize_llm_text("48\u202fheures【1】【3†L5-L9】, article L1221\u201119, trente\u2011cinq heures")
    assert out == "48 heures[1][3], article L1221-19, trente-cinq heures"


def test_fractions_are_not_durations():
    assert (4.0, "mois") not in extract_quantities("un quart de mois : 1/4 mois de salaire par année")
    assert (8.0, "mois") in extract_quantities("au moins 8 mois d'ancienneté")


def test_condense_prompt_only_sees_user_questions():
    from legal_rag.prompts import build_condense_messages
    hist = [{"role": "user", "content": "Combien de congés payés par mois ?"},
            {"role": "assistant", "content": "2,5 jours ouvrables par mois [1]."}]
    msg = build_condense_messages("Et dès l'embauche ?", hist)[0]["content"]
    assert "Combien de congés payés" in msg and "2,5 jours" not in msg


# --------------------------------------------------------------------------- jurisprudence
def test_jurisprudence_label_and_header():
    from types import SimpleNamespace

    from legal_rag.ingest.juri import decision_title

    title = decision_title(SimpleNamespace(decision_date="2020-03-01", number="18-21.345"))
    assert title == "Cass. soc., 1er mars 2020, n° 18-21.345"
    sec = Section(doc_id="juri:x", source_id="juri_cass_soc", source_type="juri", source_title=title,
                  text="La renonciation doit intervenir au départ effectif du salarié.",
                  heading_path=["contrat de travail, rupture", "clause de non-concurrence"])
    assert build_header(sec) == f"{title} › contrat de travail, rupture › clause de non-concurrence"
    c = Chunk(chunk_id="juri:x#0", doc_id="juri:x", source_id="juri_cass_soc", source_type="juri",
              source_title=title, text=sec.text, embed_text=sec.text, heading_path=sec.heading_path)
    assert c.label == title  # pas de fil d'Ariane des thèmes dans la citation
