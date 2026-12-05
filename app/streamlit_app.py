"""Interface web du chatbot juridique (Streamlit).

Lancement :  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from legal_rag.prompts import DISCLAIMER  # noqa: E402

st.set_page_config(page_title="JuriTravail — Chatbot droit du travail", page_icon="⚖️", layout="wide")

SOURCE_LABELS = {"code": "Code du travail", "juri": "Jurisprudence", "service_public": "Fiches Service-Public.fr",
                 "cnil": "Guides CNIL"}
CONF_STYLE = {
    "élevée": ("#1b7f4b", "Confiance élevée"),
    "moyenne": ("#b7791f", "Confiance moyenne"),
    "faible": ("#c0392b", "Confiance faible"),
    "nulle": ("#6b7280", "Hors périmètre"),
}
EXAMPLES = [
    "Quelle est la durée maximale de la période d'essai pour un cadre en CDI ?",
    "Mon patron peut-il me virer sans entretien préalable ?",
    "Combien de temps l'employeur peut-il garder les images de vidéosurveillance ?",
    "Que dit la jurisprudence sur la renonciation à la clause de non-concurrence ?",
    "Que dit l'article L1237-11 ?",
    "Quelle est la recette de la tarte tatin ?",
]

SOURCE_ICONS = {"code": "📕", "juri": "⚖️", "service_public": "🏛️", "cnil": "🔐"}

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1050px;}
      header[data-testid="stHeader"] {background: transparent;}

      /* ---- Hero ---- */
      .hero {background: linear-gradient(135deg, #0f1f35 0%, #1e3a5f 100%); color: #fff;
             border-radius: 16px; padding: 28px 32px; margin-bottom: 1.4rem;
             box-shadow: 0 8px 24px rgba(15,31,53,.18);}
      .hero h1 {color:#fff !important; font-size: 1.9rem; margin: 0 0 6px 0; padding: 0; font-weight: 700;}
      .hero h1 .gold {color:#c9a227 !important;}
      .hero p {color:#cbd5e1; margin: 0 0 14px 0; font-size: .95rem; line-height: 1.5;}
      .chip {display:inline-block; background: rgba(255,255,255,.1); border:1px solid rgba(255,255,255,.18);
             color:#e5e9f0; padding:4px 12px; border-radius:999px; font-size:.78rem; margin:0 6px 6px 0;}

      .section-title {font-size:.8rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase;
                      color:#64748b; margin: .4rem 0 .6rem 0;}

      /* ---- Example buttons as cards ---- */
      div[data-testid="stMainBlockContainer"] div.stButton > button {
          background:#fff; border:1px solid #e2e8f0; border-radius:12px; padding: 14px 16px;
          text-align:left; justify-content:flex-start; color:#1f2937; min-height: 64px;
          box-shadow: 0 1px 2px rgba(0,0,0,.04); transition: all .15s ease;}
      div[data-testid="stMainBlockContainer"] div.stButton > button p {
          white-space: normal; text-align:left; overflow: visible; text-overflow: clip;}
      div[data-testid="stMainBlockContainer"] div.stButton > button div {justify-content:flex-start; overflow: visible;}
      div[data-testid="stMainBlockContainer"] div.stButton > button:hover {
          border-color:#c9a227; box-shadow: 0 4px 12px rgba(30,58,95,.12); transform: translateY(-1px);}

      /* ---- Sidebar ---- */
      section[data-testid="stSidebar"] .brand {display:flex; align-items:center; gap:10px; margin-bottom:4px;}
      section[data-testid="stSidebar"] .brand-logo {width:40px; height:40px; border-radius:10px; background:#c9a227;
          display:flex; align-items:center; justify-content:center; font-size:1.3rem;}
      section[data-testid="stSidebar"] .brand-name {font-size:1.25rem; font-weight:700; color:#fff; line-height:1.1;}
      section[data-testid="stSidebar"] .brand-sub {font-size:.75rem; color:#94a3b8;}
      section[data-testid="stSidebar"] .side-label {font-size:.72rem; font-weight:700; letter-spacing:.08em;
          text-transform:uppercase; color:#94a3b8; margin: 1rem 0 .4rem 0;}
      section[data-testid="stSidebar"] .stat-grid {display:grid; grid-template-columns:1fr 1fr; gap:8px; margin:6px 0 10px 0;}
      section[data-testid="stSidebar"] .stat {background:#1a2e4a; border-radius:10px; padding:10px 12px;}
      section[data-testid="stSidebar"] .stat b {display:block; color:#fff; font-size:1.05rem;}
      section[data-testid="stSidebar"] .stat span {color:#94a3b8; font-size:.72rem;}
      section[data-testid="stSidebar"] .kv {font-size:.8rem; color:#cbd5e1; margin:4px 0;}
      section[data-testid="stSidebar"] .kv code {background:#1a2e4a; color:#e5c76b; font-size:.75rem;}
      section[data-testid="stSidebar"] hr {border-color: rgba(255,255,255,.1);}

      /* ---- Answers ---- */
      .badge {display:inline-block; padding:2px 10px; border-radius:999px; color:white; font-size:0.78rem; font-weight:600;}
      .meta {color:#6b7280; font-size:0.8rem;}
      .src-label {font-weight:600;}
      .cited {color:#1b7f4b; font-weight:700;}
      .disclaimer {color:#6b7280; font-size:0.78rem; border-left:3px solid #c9a227; padding-left:8px; margin-top:6px;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Chargement des index et des modèles…")
def get_rag():
    from legal_rag.pipeline import LegalRAG

    rag = LegalRAG()
    rag.retriever.retrieve("échauffement")  # charge les modèles une fois pour toutes
    return rag


def log_feedback(entry: dict) -> None:
    path = ROOT / "logs" / "feedback.jsonl"
    path.parent.mkdir(exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **entry}, ensure_ascii=False) + "\n")


def render_answer(ans, key: str, show_debug: bool) -> None:
    color, label = CONF_STYLE.get(ans.confidence, ("#6b7280", ans.confidence))
    st.markdown(ans.text)
    if ans.status == "answered":
        st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)
    meta = f'<span class="badge" style="background:{color}">{label}</span>'
    meta += f' <span class="meta">· {ans.timings.get("total", 0):.1f} s · {ans.backend}</span>'
    st.markdown(meta, unsafe_allow_html=True)
    for w in ans.warnings:
        st.warning(w, icon="⚠️")

    if ans.sources and ans.status != "smalltalk":
        cited = {c.chunk_id for c in ans.citations}
        title = f"Sources ({len(ans.citations)} citée(s) sur {len(ans.sources)} passages retrouvés)"
        with st.expander(title, expanded=False):
            for i, s in enumerate(ans.sources, start=1):
                mark = '<span class="cited">✔ citée</span>' if s.chunk.chunk_id in cited else ""
                link = f" — [ouvrir]({s.chunk.url})" if s.chunk.url else ""
                st.markdown(f'**[{i}]** <span class="src-label">{s.chunk.label}</span> {mark}{link}', unsafe_allow_html=True)
                if s.chunk.heading_path:
                    st.caption(" › ".join(s.chunk.heading_path[-4:]))
                st.text(s.chunk.text[:900] + (" […]" if len(s.chunk.text) > 900 else ""))
                if show_debug:
                    st.caption(
                        f"rerank={s.rerank_score if s.rerank_score is None else round(s.rerank_score, 2)} · "
                        f"rang BM25={s.bm25_rank} · rang dense={s.dense_rank} · "
                        f"cos={None if s.dense_score is None else round(s.dense_score, 3)} · exact={s.exact_match}"
                    )
    if show_debug and ans.search_query:
        st.caption(f"Requête de recherche : « {ans.search_query} » · timings : "
                   + ", ".join(f"{k}={v:.2f}s" for k, v in ans.timings.items()))

    if ans.status in ("answered", "insufficient"):
        c1, c2, _ = st.columns([1, 1, 8])
        if c1.button("👍", key=f"up_{key}", help="Réponse utile"):
            log_feedback({"question": ans.question, "rating": 1, "status": ans.status})
            st.toast("Merci pour votre retour !")
        if c2.button("👎", key=f"down_{key}", help="Réponse incorrecte ou inutile"):
            log_feedback({"question": ans.question, "rating": -1, "status": ans.status})
            st.toast("Retour enregistré : il servira à améliorer le système.")


def export_markdown(messages: list[dict]) -> str:
    lines = ["# Conversation JuriTravail", ""]
    for m in messages:
        if m["role"] == "user":
            lines += [f"**Vous :** {m['content']}", ""]
        else:
            ans = m["answer"]
            lines += [f"**JuriTravail** ({ans.status}, confiance {ans.confidence}) :", "", ans.text, ""]
            for c in ans.citations:
                lines.append(f"- [{c.index}] {c.label}" + (f" — {c.url}" if c.url else ""))
            lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- sidebar
rag = get_rag()
def fmt_int(n: int) -> str:
    return f"{n:,}".replace(",", " ")


with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="brand-logo">⚖️</div>'
        '<div><div class="brand-name">JuriTravail</div>'
        '<div class="brand-sub">Assistant droit du travail · RAG</div></div></div>',
        unsafe_allow_html=True,
    )

    if st.button("＋ Nouvelle conversation", use_container_width=True, type="primary"):
        st.session_state.messages = []
        st.rerun()

    st.markdown('<div class="side-label">Sources consultées</div>', unsafe_allow_html=True)
    chosen = st.pills(
        "Sources", list(SOURCE_LABELS), selection_mode="multi", default=list(SOURCE_LABELS),
        format_func=lambda k: f"{SOURCE_ICONS[k]} {SOURCE_LABELS[k]}", label_visibility="collapsed",
    ) or []

    with st.expander("⚙️ Paramètres avancés"):
        top_k = st.slider("Passages transmis au LLM", 3, 10, int(rag.settings.get("retrieval.final_top_k", 6)),
                          help="Nombre de passages (top-k) donnés au modèle comme contexte.")
        use_rerank = st.toggle("Re-ranking (cross-encoder)", value=rag.retriever.reranker is not None,
                               disabled=rag.retriever.reranker is None,
                               help="Reclasse les passages retrouvés pour améliorer la pertinence.")
        show_debug = st.toggle("Afficher les scores (mode expert)", value=False)

    m = rag.retriever.store.manifest
    reranker = rag.settings.get("reranker.model").split("/")[-1] if rag.retriever.reranker else "désactivé"
    with st.expander("ℹ️ À propos du système"):
        st.markdown(
            f'<div class="stat-grid">'
            f'<div class="stat"><b>{fmt_int(m["n_chunks"])}</b><span>passages indexés</span></div>'
            f'<div class="stat"><b>{fmt_int(m["n_docs"])}</b><span>documents</span></div></div>'
            f'<div class="kv">LLM <code>{rag.backend_name}</code></div>'
            f'<div class="kv">Embeddings <code>{m["embedding_model"].split("/")[-1]}</code></div>'
            f'<div class="kv">Re-ranker <code>{reranker}</code></div>',
            unsafe_allow_html=True,
        )
    if rag.llm is None:
        st.info("Aucun LLM configuré : mode extractif (les passages pertinents sont affichés et cités).", icon="ℹ️")

    if st.session_state.get("messages"):
        st.download_button("⬇️ Exporter la conversation", export_markdown(st.session_state.messages),
                           file_name="conversation_juritravail.md", use_container_width=True)

# --------------------------------------------------------------------------- chat
st.markdown(
    '<div class="hero"><h1>Chatbot juridique — <span class="gold">droit du travail</span></h1>'
    "<p>Posez votre question en langage courant. Chaque réponse s'appuie sur des textes officiels et cite ses sources ; "
    "hors de ce périmètre, l'assistant indique qu'il ne sait pas.</p>"
    + "".join(f'<span class="chip">{SOURCE_ICONS[k]} {v}</span>' for k, v in SOURCE_LABELS.items())
    + "</div>",
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []

pending = None
examples = st.empty()  # vidé dès la première question
if not st.session_state.messages:
    with examples.container():
        st.markdown('<div class="section-title">Exemples de questions</div>', unsafe_allow_html=True)
        cols = st.columns(2)
        for i, ex in enumerate(EXAMPLES):
            if cols[i % 2].button(ex, key=f"ex_{i}", use_container_width=True):
                pending = ex

for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "⚖️"):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_answer(msg["answer"], key=str(i), show_debug=show_debug)

question = st.chat_input("Posez votre question en droit du travail…") or pending
if question:
    if not chosen:
        st.error("Sélectionnez au moins une source dans la barre latérale.")
        st.stop()
    examples.empty()
    history = [
        {"role": m["role"], "content": m["content"] if m["role"] == "user" else m["answer"].text}
        for m in st.session_state.messages
    ]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(question)
    with st.chat_message("assistant", avatar="⚖️"):
        with st.spinner("Recherche dans les textes et rédaction de la réponse…"):
            ans = rag.answer(
                question,
                history=history,
                top_k=top_k,
                source_types=None if len(chosen) == len(SOURCE_LABELS) else set(chosen),
                rerank=use_rerank,
            )
        render_answer(ans, key=str(len(st.session_state.messages)), show_debug=show_debug)
    st.session_state.messages.append({"role": "assistant", "content": ans.text, "answer": ans})
