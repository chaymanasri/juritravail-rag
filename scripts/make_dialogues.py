#!/usr/bin/env python
"""Génère eval/dialogues.md : exemples de conversations couvrant les cas d'usage demandés
(question simple, langage courant, article précis, guide CNIL, cas ambigu, question de suivi,
hors périmètre).

Usage : python scripts/make_dialogues.py
"""

from __future__ import annotations

import json
import time

from _bootstrap import ROOT, setup

SCENARIOS: list[tuple[str, str, list[str]]] = [
    ("Question simple", "Réponse factuelle appuyée sur un article du Code.",
     ["Quelle est la durée maximale de la période d'essai pour un cadre en CDI ?"]),
    ("Langage courant", "Vocabulaire familier (« patron », « virer ») ramené à la terminologie juridique.",
     ["Mon patron peut-il me virer sans entretien préalable ?"]),
    ("Article précis", "L'article demandé est retrouvé par correspondance exacte.",
     ["Que dit l'article L1237-13 ?"]),
    ("Guide CNIL", "Question relevant des données personnelles des salariés.",
     ["Combien de temps l'employeur peut-il conserver les images de vidéosurveillance ?"]),
    ("Cas ambigu", "La réponse dépend de la situation : le chatbot doit présenter les cas.",
     ["Quelle est la durée de la période d'essai ?"]),
    ("Conversation avec suivi", "La 2ᵉ question n'a de sens qu'avec l'historique : elle est reformulée.",
     ["Combien de jours de congés payés acquiert-on par mois ?", "Et peut-on les prendre dès l'embauche ?"]),
    ("Hors périmètre (sans rapport)", "Le garde-fou refuse sans appeler le LLM.",
     ["Quelle est la recette de la tarte tatin ?"]),
    ("Hors périmètre (autre domaine du droit)", "Question juridique, mais hors droit du travail.",
     ["Comment résilier mon bail de location ?"]),
]


def main() -> None:
    from legal_rag.pipeline import LegalRAG

    rag = LegalRAG()
    out = [
        "# Exemples de dialogues",
        "",
        f"*Générés automatiquement le {time.strftime('%d/%m/%Y')} par `scripts/make_dialogues.py` — "
        f"LLM : `{rag.backend_name}`.*",
        "",
    ]
    structured = {"backend": rag.backend_name, "date": time.strftime("%Y-%m-%d"), "scenarios": []}
    for title, note, turns in SCENARIOS:
        out += [f"## {title}", "", f"_{note}_", ""]
        history: list[dict] = []
        scen = {"title": title, "note": note, "turns": []}
        structured["scenarios"].append(scen)
        for q in turns:
            ans = rag.answer(q, history=history)
            scen["turns"].append({
                "question": q, "search_query": ans.search_query, "status": ans.status,
                "confidence": ans.confidence, "latency": ans.timings.get("total", 0), "answer": ans.text,
                "citations": [{"index": c.index, "label": c.label, "url": c.url} for c in ans.citations],
                "warnings": ans.warnings,
            })
            out += [f"**👤 Utilisateur :** {q}", ""]
            if ans.search_query and ans.search_query != q:
                out += [f"> *Requête de recherche reformulée :* {ans.search_query}", ""]
            out += [f"**⚖️ JuriTravail** — statut `{ans.status}`, confiance **{ans.confidence}**, "
                    f"{ans.timings.get('total', 0):.1f} s", "", ans.text, ""]
            if ans.citations:
                out.append("*Sources citées :*")
                out += [f"- [{c.index}] {c.label}" + (f" — <{c.url}>" if c.url else "") for c in ans.citations]
                out.append("")
            for w in ans.warnings:
                out.append(f"> ⚠️ {w}")
            out += ["", "---", ""]
            history += [{"role": "user", "content": q}, {"role": "assistant", "content": ans.text}]
    path = ROOT / "eval" / "dialogues.md"
    path.write_text("\n".join(out), encoding="utf-8")
    (ROOT / "eval" / "dialogues.json").write_text(json.dumps(structured, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Écrit : {path}")


if __name__ == "__main__":
    setup()
    main()
