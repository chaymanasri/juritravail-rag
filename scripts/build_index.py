#!/usr/bin/env python
"""Pipeline d'indexation complet : extraction -> nettoyage -> chunking -> embeddings -> FAISS + BM25.

Usage :
    python scripts/build_index.py                 # utilise les fichiers de data/raw/
    python scripts/build_index.py --download      # télécharge d'abord les sources manquantes
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import time

from _bootstrap import setup

from legal_rag.chunking import TokenChunker, tokenizer_counter
from legal_rag.config import load_settings
from legal_rag.embeddings import make_embedder
from legal_rag.index import IndexStore
from legal_rag.ingest import corpus_fingerprint, download_sources, load_sections

log = logging.getLogger("build_index")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--download", action="store_true", help="télécharger les sources manquantes avant l'indexation")
    args = parser.parse_args()

    settings = load_settings()
    t_start = time.perf_counter()
    if args.download:
        for sid, st in download_sources(settings).items():
            log.info("source %-30s %s", sid, st)

    # 1. Extraction & nettoyage
    sections = load_sections(settings)
    if not sections:
        raise SystemExit("Aucune section extraite : vérifiez data/raw/ (ou utilisez --download).")
    log.info("%d sections extraites", len(sections))

    # 2. Chunking contextuel mesuré en tokens du modèle d'embedding
    emb_model = settings.get("embeddings.model")
    ck = settings.get("chunking")
    chunker = TokenChunker(tokenizer_counter(emb_model), ck["max_tokens"], ck["overlap_tokens"], ck["min_tokens"])
    chunks = chunker.chunk_all(sections)
    sizes = [c.n_tokens for c in chunks]
    stats = {
        "n_sections": len(sections),
        "n_chunks": len(chunks),
        "tokens_mean": round(statistics.mean(sizes), 1),
        "tokens_median": statistics.median(sizes),
        "tokens_max": max(sizes),
        "articles_split": sum(1 for c in chunks if c.article_num and c.position == 1),
    }
    log.info("Chunking : %s", stats)

    chunks_path = settings.path("paths.chunks")
    chunks_path.parent.mkdir(parents=True, exist_ok=True)
    with open(chunks_path, "w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")

    # 3. Embeddings + index
    embedder = make_embedder(settings)
    IndexStore.build(
        chunks,
        embedder,
        settings.path("paths.index_dir"),
        extra_manifest={"chunking": ck, "chunk_stats": stats, "corpus_fingerprint": corpus_fingerprint(sections)},
    )
    log.info("Terminé en %.1f s", time.perf_counter() - t_start)


if __name__ == "__main__":
    setup()
    main()
