#!/usr/bin/env python
"""Télécharge les sources déclarées dans data/sources.yaml vers data/raw/.

Usage :
    python scripts/download_sources.py            # ne re-télécharge pas les fichiers présents
    python scripts/download_sources.py --force    # force le rafraîchissement
"""

from __future__ import annotations

import argparse
import logging

from _bootstrap import setup

from legal_rag.config import load_settings
from legal_rag.ingest import download_sources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="re-télécharger même si le fichier existe")
    args = parser.parse_args()
    settings = load_settings()
    status = download_sources(settings, force=args.force)
    width = max(map(len, status))
    for sid, st in status.items():
        print(f"  {sid:<{width}}  {st}")
    failures = [s for s in status.values() if s.startswith("ÉCHEC")]
    if failures:
        logging.warning("%d source(s) en échec — l'index sera construit sans elles.", len(failures))


if __name__ == "__main__":
    setup()
    main()
