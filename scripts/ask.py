#!/usr/bin/env python
"""Chatbot en ligne de commande.

Usage :
    python scripts/ask.py                                  # mode conversationnel
    python scripts/ask.py "Durée de la période d'essai d'un cadre ?"   # question unique
    python scripts/ask.py --show-sources --backend extractive "…"

Commandes en mode conversationnel : /reset (oublie l'historique), /sources (détail des
passages de la dernière réponse), /quit.
"""

from __future__ import annotations

import argparse
import os
import re
import textwrap

from _bootstrap import setup

BOLD, DIM, CYAN, YELLOW, RED, GREEN, RESET = "\033[1m", "\033[2m", "\033[36m", "\033[33m", "\033[31m", "\033[32m", "\033[0m"
CONF_COLOR = {"élevée": GREEN, "moyenne": YELLOW, "faible": RED, "nulle": DIM}


def render(ans, show_sources: bool) -> None:
    from legal_rag.prompts import DISCLAIMER

    print()
    print(re.sub(r"\*\*(.+?)\*\*", BOLD + r"\1" + RESET, ans.text))
    if ans.citations:
        print(f"\n{BOLD}Sources citées{RESET}")
        for c in ans.citations:
            print(f"  [{c.index}] {c.label}" + (f"  {DIM}{c.url}{RESET}" if c.url else ""))
    for w in ans.warnings:
        print(f"{YELLOW}⚠ {w}{RESET}")
    color = CONF_COLOR.get(ans.confidence, "")
    t = ans.timings.get("total", 0)
    print(f"{DIM}statut={ans.status} · confiance={RESET}{color}{ans.confidence}{RESET}{DIM} · {t:.1f}s · {ans.backend}{RESET}")
    if ans.status == "answered":
        print(f"{DIM}{DISCLAIMER}{RESET}")
    if show_sources:
        print_sources(ans)


def print_sources(ans) -> None:
    print(f"\n{BOLD}Passages retrouvés{RESET} (requête : {ans.search_query!r})")
    for i, s in enumerate(ans.sources, start=1):
        rr = f"rerank={s.rerank_score:.2f}" if s.rerank_score is not None else f"rrf={s.rrf_score:.3f}"
        print(f"{CYAN}[{i}] {s.chunk.label}{RESET} {DIM}({rr}, bm25#{s.bm25_rank}, dense#{s.dense_rank}){RESET}")
        print(textwrap.indent(textwrap.shorten(s.chunk.text, 300), "    "))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="*", help="question (sinon : mode conversationnel)")
    parser.add_argument("--backend", choices=["openai", "hf", "extractive"], help="force le backend LLM")
    parser.add_argument("--show-sources", action="store_true", help="affiche les passages retrouvés")
    parser.add_argument("--top-k", type=int, default=None)
    args = parser.parse_args()
    if args.backend:
        os.environ["LLM_BACKEND"] = args.backend

    from legal_rag.pipeline import LegalRAG

    rag = LegalRAG()
    print(f"{DIM}JuriTravail — backend : {rag.backend_name}{RESET}")

    if args.question:
        render(rag.answer(" ".join(args.question), top_k=args.top_k), args.show_sources)
        return

    history: list[dict] = []
    last = None
    print("Posez votre question en droit du travail (/reset, /sources, /quit).")
    while True:
        try:
            q = input(f"\n{BOLD}Vous ›{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q in {"/quit", "/exit", "/q"}:
            break
        if q == "/reset":
            history.clear()
            print(f"{DIM}Historique effacé.{RESET}")
            continue
        if q == "/sources":
            if last:
                print_sources(last)
            continue
        last = rag.answer(q, history=history, top_k=args.top_k)
        render(last, args.show_sources)
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": last.text}]


if __name__ == "__main__":
    setup(level=30)
    main()
