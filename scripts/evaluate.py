#!/usr/bin/env python
"""Évaluation quantitative du chatbot.

Trois volets (résultats dans eval/results/, figures dans docs/report/figures/) :

1. **Retrieval** (sans LLM) — ablation BM25 / dense / hybride RRF / + re-ranking / + expansion
   de requête. Métriques sur les questions « dans le périmètre » : Hit@1, Hit@3, Hit@6, MRR@10.
   Un passage est pertinent si son article ∈ gold ou si sa source (``src:<id>``) ∈ gold.
2. **Garde-fou hors périmètre** — distribution du score du meilleur passage (cross-encoder)
   pour les questions dans / hors périmètre, et choix du seuil maximisant l'exactitude équilibrée.
3. **Bout en bout** (avec le LLM configuré) — statut de la réponse, refus corrects, présence des
   faits attendus, citation d'une source attendue, validité des citations, latence.

Usage :
    python scripts/evaluate.py                  # retrieval + garde-fou
    python scripts/evaluate.py --generation     # + évaluation bout en bout (LLM requis)
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import statistics
import time
from pathlib import Path

from _bootstrap import ROOT, setup

from legal_rag.config import load_settings
from legal_rag.retriever import HybridRetriever
from legal_rag.schema import Chunk
from legal_rag.text_utils import normalize_llm_text

log = logging.getLogger("evaluate")
RESULTS = ROOT / "eval" / "results"
FIGURES = ROOT / "docs" / "report" / "figures"


def load_questions() -> list[dict]:
    with open(ROOT / "eval" / "questions.jsonl", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def is_relevant(chunk: Chunk, gold: list[str]) -> bool:
    return (chunk.article_num in gold) or (f"src:{chunk.source_id}" in gold)


def first_relevant_rank(chunks: list[Chunk], gold: list[str]) -> int | None:
    for rank, c in enumerate(chunks, start=1):
        if is_relevant(c, gold):
            return rank
    return None


# --------------------------------------------------------------------------- 1. retrieval
CONFIGS = {
    "BM25": dict(mode="bm25", rerank=False, expand=False),
    "Dense": dict(mode="dense", rerank=False, expand=False),
    "Hybride RRF": dict(mode="hybrid", rerank=False, expand=False),
    "Hybride + rerank": dict(mode="hybrid", rerank=True, expand=False),
    "Hybride + rerank + expansion": dict(mode="hybrid", rerank=True, expand=True),
}


def _filter_for(q: dict) -> set[str] | None:
    """Questions dont la réponse attendue est un article : on mesure la capacité à retrouver
    *la base légale* (recherche restreinte au Code). Les fiches pratiques, qui répondent souvent
    aussi, ne sont donc ni pénalisées ni comptées comme pertinentes."""
    return {"code"} if all(not g.startswith("src:") for g in q["gold"]) else None


def eval_retrieval(retriever: HybridRetriever, questions: list[dict]) -> dict:
    in_scope = [q for q in questions if q["gold"]]
    report: dict = {}
    for name, kw in CONFIGS.items():
        ranks, per_q, latencies = [], {}, []
        for q in in_scope:
            t = time.perf_counter()
            res = retriever.retrieve(q["question"], top_k=10, source_types=_filter_for(q), **kw)
            latencies.append(time.perf_counter() - t)
            # on mesure sur la liste classée complète (avant diversité) tronquée à 10
            ranked = [s.chunk for s in res.candidates][:10] if res.candidates else [s.chunk for s in res.results]
            r = first_relevant_rank(ranked, q["gold"])
            ranks.append(r)
            per_q[q["id"]] = r
        n = len(ranks)
        report[name] = {
            "hit@1": sum(1 for r in ranks if r and r <= 1) / n,
            "hit@3": sum(1 for r in ranks if r and r <= 3) / n,
            "hit@6": sum(1 for r in ranks if r and r <= 6) / n,
            "mrr@10": sum(1 / r for r in ranks if r) / n,
            "latency_ms_median": 1000 * statistics.median(latencies[1:] or latencies),
            "per_question": per_q,
        }
        log.info("%-30s hit@1=%.2f hit@3=%.2f hit@6=%.2f mrr=%.3f", name, report[name]["hit@1"],
                 report[name]["hit@3"], report[name]["hit@6"], report[name]["mrr@10"])
    return report


# --------------------------------------------------------------------------- 2. garde-fou
def eval_guardrail(retriever: HybridRetriever, questions: list[dict]) -> dict:
    scores = []
    for q in questions:
        res = retriever.retrieve(q["question"])
        s = retriever.confidence_score(res)
        scores.append({"id": q["id"], "in_scope": bool(q["gold"]), "score": None if s is None else min(s, 50.0)})
    ins = [x["score"] for x in scores if x["in_scope"]]
    outs = [x["score"] for x in scores if not x["in_scope"]]
    candidates = sorted({round(s, 2) for s in ins + outs})
    best = None
    for i in range(len(candidates)):
        # seuil au milieu de deux scores consécutifs
        thr = candidates[i] if i == 0 else (candidates[i - 1] + candidates[i]) / 2
        tpr = sum(1 for s in ins if s >= thr) / len(ins)          # questions légitimes acceptées
        tnr = sum(1 for s in outs if s < thr) / len(outs)         # hors-sujet refusées
        bal = (tpr + tnr) / 2
        # à exactitude égale, on préfère le seuil le plus bas (moins de faux refus)
        if best is None or bal > best["balanced_accuracy"] + 1e-9:
            best = {"threshold": round(thr, 2), "in_scope_accepted": tpr, "out_of_scope_rejected": tnr, "balanced_accuracy": bal}
    log.info("Seuil maximisant l'exactitude équilibrée : %s", best)
    thr = float(retriever_threshold) if (retriever_threshold := _configured_threshold()) is not None else best["threshold"]
    configured = {
        "threshold": thr,
        "in_scope_accepted": sum(1 for s in ins if s >= thr) / len(ins),
        "out_of_scope_rejected": sum(1 for s in outs if s < thr) / len(outs),
    }
    configured["balanced_accuracy"] = (configured["in_scope_accepted"] + configured["out_of_scope_rejected"]) / 2
    log.info("Seuil configuré : %s", configured)
    return {"scores": scores, "best": best, "configured": configured}


def _configured_threshold() -> float | None:
    return load_settings().get("guardrails.min_rerank_score")


# --------------------------------------------------------------------------- 3. bout en bout
def eval_generation(questions: list[dict], settings) -> dict:
    from legal_rag.pipeline import LegalRAG

    rag = LegalRAG(settings)
    log.info("Backend : %s", rag.backend_name)
    rows = []
    for q in questions:
        ans = rag.answer(q["question"])
        text = normalize_llm_text(ans.text).lower()
        facts_ok = all(re.search(f.lower(), text) for f in q["facts"]) if q["facts"] else None
        cited_gold = any(
            (s.chunk.article_num in q["gold"]) or (f"src:{s.chunk.source_id}" in q["gold"])
            for c in ans.citations for s in ans.sources if s.chunk.chunk_id == c.chunk_id
        ) if q["gold"] else None
        rows.append({
            "id": q["id"], "category": q["category"], "question": q["question"], "status": ans.status,
            "confidence": ans.confidence, "facts_ok": facts_ok, "cited_gold": cited_gold,
            "n_citations": len(ans.citations), "warnings": ans.warnings,
            "latency_s": round(ans.timings.get("total", 0), 2), "answer": ans.text,
            "citations": [c.label for c in ans.citations],
        })
        log.info("%s %-12s %-12s facts=%s cited_gold=%s", q["id"], q["category"], ans.status, facts_ok, cited_gold)

    ins = [r for r in rows if r["category"] != "out_of_scope"]
    outs = [r for r in rows if r["category"] == "out_of_scope"]
    answered = [r for r in ins if r["status"] == "answered"]
    summary = {
        "backend": rag.backend_name,
        "n_questions": len(rows),
        "in_scope_answered_rate": len(answered) / len(ins),
        "out_of_scope_refusal_rate": sum(1 for r in outs if r["status"] in ("out_of_scope", "insufficient")) / len(outs),
        "facts_accuracy_on_answered": _rate([r["facts_ok"] for r in answered]),
        "facts_accuracy_overall": _rate([bool(r["facts_ok"]) for r in ins]),
        "gold_source_cited_on_answered": _rate([r["cited_gold"] for r in answered]),
        "answers_with_citations": _rate([r["n_citations"] > 0 for r in answered]),
        "answers_with_unverified_article": _rate([any("sans figurer" in w for w in r["warnings"]) for r in answered]),
        "answers_with_unverified_value": _rate([any("Valeur" in w for w in r["warnings"]) for r in answered]),
        # parmi les réponses aux faits erronés, part signalée par un avertissement (utilité du contrôle)
        "wrong_answers_flagged": _rate([bool(r["warnings"]) for r in answered if r["facts_ok"] is False]),
        "latency_s_median": statistics.median(r["latency_s"] for r in rows),
        # réponses où le LLM a échoué (quota, réseau) et où le pipeline a basculé en mode extractif
        "llm_failures": sum(1 for r in rows if any("LLM indisponible" in w for w in r["warnings"])),
        "by_category": {},
    }
    for cat in sorted({r["category"] for r in rows}):
        sub = [r for r in rows if r["category"] == cat]
        summary["by_category"][cat] = {
            "n": len(sub),
            "answered": sum(1 for r in sub if r["status"] == "answered"),
            "facts_ok": sum(1 for r in sub if r["facts_ok"]),
        }
    return {"summary": summary, "rows": rows}


def _rate(values: list) -> float | None:
    vals = [v for v in values if v is not None]
    return sum(1 for v in vals if v) / len(vals) if vals else None


# --------------------------------------------------------------------------- figures
def make_figures(retrieval: dict, guard: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    names = list(retrieval)
    metrics = ["hit@1", "hit@3", "mrr@10"]
    colors = ["#2a6f97", "#61a5c2", "#a9d6e5"]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    width = 0.26
    for j, m in enumerate(metrics):
        vals = [retrieval[n][m] for n in names]
        xs = [i + (j - 1) * width for i in range(len(names))]
        bars = ax.bar(xs, vals, width, label=m.upper().replace("@", "@"), color=colors[j])
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.replace(" + ", "\n+ ") for n in names], fontsize=8.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("score")
    ax.set_title("Ablation du retrieval (50 questions annotées)")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "retrieval_ablation.png", dpi=180)
    plt.close(fig)

    ins = [x["score"] for x in guard["scores"] if x["in_scope"] and x["score"] is not None]
    outs = [x["score"] for x in guard["scores"] if not x["in_scope"] and x["score"] is not None]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bins = [i * 0.5 for i in range(-24, 25)]
    ax.hist([min(s, 11.9) for s in ins], bins=bins, alpha=0.75, label="dans le périmètre", color="#2a6f97")
    ax.hist(outs, bins=bins, alpha=0.75, label="hors périmètre", color="#e07a5f")
    best = guard["best"]["threshold"]
    thr = guard["configured"]["threshold"]
    ax.axvline(thr, color="black", ls="--", lw=1.2)
    ax.text(thr - 0.2, ax.get_ylim()[1] * 0.9, f"seuil retenu = {thr:.1f}", fontsize=9, ha="right")
    if abs(best - thr) > 0.05:
        ax.axvline(best, color="#9ca3af", ls=":", lw=1)
        ax.text(best + 0.2, ax.get_ylim()[1] * 0.75, f"optimum « équilibré » = {best:.2f}", fontsize=8, color="#6b7280")
    ax.set_xlabel("score du meilleur passage (logit cross-encoder)")
    ax.set_ylabel("nombre de questions")
    ax.set_title("Séparation dans / hors périmètre par le score de re-ranking")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "guardrail_scores.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--generation", action="store_true", help="évaluer aussi la génération (LLM requis)")
    parser.add_argument("--skip-retrieval", action="store_true")
    parser.add_argument("--tag", default="", help="suffixe des fichiers de résultats (comparaison de modèles)")
    args = parser.parse_args()

    settings = load_settings()
    questions = load_questions()
    RESULTS.mkdir(parents=True, exist_ok=True)

    if not args.skip_retrieval:
        retriever = HybridRetriever.from_settings(settings)
        retriever.retrieve("échauffement du modèle")  # exclut le chargement des modèles des latences
        retrieval = eval_retrieval(retriever, questions)
        guard = eval_guardrail(retriever, questions)
        sfx = f"_{args.tag}" if args.tag else ""
        (RESULTS / f"retrieval{sfx}.json").write_text(json.dumps(retrieval, indent=2, ensure_ascii=False), encoding="utf-8")
        (RESULTS / f"guardrail{sfx}.json").write_text(json.dumps(guard, indent=2, ensure_ascii=False), encoding="utf-8")
        if not args.tag:
            make_figures(retrieval, guard)
        print("\nRETRIEVAL (questions dans le périmètre)")
        print(f"{'configuration':32s} {'Hit@1':>6s} {'Hit@3':>6s} {'Hit@6':>6s} {'MRR@10':>7s} {'ms':>6s}")
        for name, m in retrieval.items():
            print(f"{name:32s} {m['hit@1']:6.2f} {m['hit@3']:6.2f} {m['hit@6']:6.2f} {m['mrr@10']:7.3f} {m['latency_ms_median']:6.0f}")
        print(f"\nGARDE-FOU (optimum) : {guard['best']}")
        print(f"GARDE-FOU (retenu)  : {guard['configured']}")

    if args.generation:
        gen = eval_generation(questions, settings)
        backend = re.sub(r"[^a-zA-Z0-9]+", "_", gen["summary"]["backend"]).strip("_")
        (RESULTS / f"generation_{backend}.json").write_text(json.dumps(gen, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\nBOUT EN BOUT")
        print(json.dumps(gen["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    setup()
    main()
