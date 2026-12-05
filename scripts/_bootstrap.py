"""Rend le paquet ``legal_rag`` importable depuis scripts/ sans installation, et configure les logs."""

from __future__ import annotations

import logging
import os
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def setup(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)-7s %(name)s — %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpx2", "faiss", "faiss.loader", "bm25s", "sentence_transformers", "urllib3", "huggingface_hub", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    warnings.filterwarnings("ignore", category=FutureWarning)
