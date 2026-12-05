"""legal_rag — Chatbot juridique (droit du travail français) fondé sur un pipeline RAG.

Modules principaux :
    config      chargement de la configuration (YAML + variables d'environnement)
    schema      structures de données partagées (Document, Chunk, Answer…)
    ingest      extraction & nettoyage des sources (Légifrance, PDF, HTML)
    chunking    segmentation contextuelle tenant compte des tokens
    index       construction / chargement des index FAISS (dense) et BM25 (lexical)
    retriever   recherche hybride + fusion RRF + re-ranking cross-encoder
    llm         backends de génération (API compatible OpenAI, transformers local, extractif)
    pipeline    orchestration RAG : garde-fous, génération, vérification des citations
"""

__version__ = "1.0.0"
