# ⚖️ JuriTravail — Chatbot juridique en droit du travail (RAG)

Projet NLP — Master DSSD (WI) — **Projet 1 : Chatbot juridique avec RAG**.

JuriTravail répond à des questions simples de **droit du travail français** en s'appuyant
exclusivement sur des textes officiels, et **cite systématiquement ses sources** (articles du
Code du travail avec lien Légifrance, guides CNIL, fiches Service-Public.fr). Lorsqu'une
question sort de son périmètre, il répond qu'il ne sait pas — **sans même appeler le LLM**.

| | |
|---|---|
| **Corpus** | 9 707 articles en vigueur du Code du travail (base LEGI) · 2 référentiels PDF CNIL · 10 fiches CNIL « Travail & données personnelles » · 8 fiches Service-Public.fr → **11 411 passages** |
| **Retrieval** | hybride BM25 + dense (`multilingual-e5-small`) → fusion RRF → re-ranking cross-encoder multilingue |
| **Génération** | LLM au choix : API Groq (`openai/gpt-oss-120b`, offre gratuite, avec modèle de repli), Ollama local, modèle HF local, ou mode extractif sans LLM |
| **Fiabilité** | garde-fou hors périmètre calibré, citations `[n]` vérifiées, détection des articles « inventés », score de confiance |
| **Interfaces** | Streamlit (chat, sources, filtres, feedback, export) et ligne de commande |
| **Évaluation** | 62 questions annotées : ablation du retrieval, calibration du garde-fou, évaluation bout en bout |

> ⚠️ Information juridique générale à visée pédagogique — ne remplace pas l'avis d'un professionnel.

---

## 1. Architecture

![Architecture](docs/report/figures/architecture.svg)

```
question ─► reformulation (si suivi) ─► expansion lexicale ─► BM25 ∥ dense ∥ article exact
         ─► fusion RRF (30) ─► cross-encoder ─► diversité ─► garde-fou ─► LLM ─► vérif. citations ─► réponse
```

Le détail des choix (modèles, paramètres, justifications) est dans le **rapport** :
[`docs/report/rapport.pdf`](docs/report/rapport.pdf).

## 2. Structure du dépôt

```
├── app/streamlit_app.py        # interface web
├── config.yaml                 # tous les paramètres (modèles, k, seuils…)
├── data/
│   ├── sources.yaml            # manifeste des sources (URL, licence)
│   └── index/                  # index prêt à l'emploi (FAISS + BM25 + chunks) — versionné
├── docs/report/                # rapport.pdf, modèle HTML, figures, build_pdf.sh
├── notebooks/demo.ipynb        # démonstration exécutée pas à pas (sans clé API ni GPU)
├── eval/
│   ├── questions.jsonl         # 62 questions annotées (articles attendus, faits attendus)
│   ├── results/                # résultats chiffrés des évaluations
│   └── dialogues.md            # exemples de conversations (simple, ambigu, hors périmètre…)
├── scripts/
│   ├── download_sources.py     # téléchargement du corpus
│   ├── build_index.py          # extraction → chunking → embeddings → index
│   ├── ask.py                  # chatbot en ligne de commande
│   ├── evaluate.py             # évaluation (retrieval, garde-fou, bout en bout)
│   └── make_dialogues.py       # génère eval/dialogues.md
├── src/legal_rag/
│   ├── ingest/                 # legi.py (Légifrance), pdf.py, html.py, cleaning.py
│   ├── chunking.py             # segmentation contextuelle en tokens
│   ├── embeddings.py           # bi-encoder + cross-encoder
│   ├── index.py                # FAISS + BM25
│   ├── retriever.py            # recherche hybride, RRF, re-ranking
│   ├── llm.py                  # backends LLM interchangeables
│   ├── prompts.py              # prompts système (ancrage, citations, refus)
│   ├── citations.py            # vérification post-génération
│   └── pipeline.py             # orchestration + garde-fous + journalisation
└── tests/                      # tests unitaires (pytest)
```

## 3. Prérequis

- **Python 3.10 à 3.12**
- ~2 Go de disque (modèles d'embedding et de re-ranking téléchargés au premier lancement)
- **Aucun GPU requis.** Sur CPU : ~1 à 3 s pour la recherche + temps du LLM.
- Pour le LLM : une clé API **Groq gratuite** (recommandé), *ou* [Ollama](https://ollama.com) installé en local, *ou* rien (mode extractif).

## 4. Installation

```bash
git clone <url-du-depot> juritravail && cd juritravail
python -m venv .venv && source .venv/bin/activate        # Windows : .venv\Scripts\activate

# Machine sans GPU : installer d'abord PyTorch CPU (≈ 200 Mo au lieu de ≈ 3 Go)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### Configurer le LLM

```bash
cp .env.example .env
```

Puis éditer `.env` :

- **Option A — Groq (recommandée, gratuite, sans GPU)** : créer une clé sur
  <https://console.groq.com/keys> et la coller dans `GROQ_API_KEY=`.
- **Option B — Ollama (hors ligne)** : `ollama pull qwen2.5:3b`, puis décommenter le bloc Ollama.
- **Option E — sans LLM** : `LLM_BACKEND=extractive` (le chatbot affiche les extraits pertinents, cités).

Sans clé ni Ollama, le chatbot bascule automatiquement en mode extractif.

## 5. Exécution

L'index est **fourni dans le dépôt** (`data/index/`) : on peut lancer le chatbot directement.

```bash
# Interface web (http://localhost:8501)
streamlit run app/streamlit_app.py

# Ligne de commande
python scripts/ask.py                                     # conversation
python scripts/ask.py --show-sources "Quelle est la durée de la période d'essai d'un cadre ?"

# Notebook de démonstration (recherche pas à pas, garde-fou, vérification des citations)
pip install notebook && jupyter notebook notebooks/demo.ipynb
```

Reconstruire le corpus et l'index depuis les sources officielles (~5 min sur CPU pour les
embeddings, ~2 min avec GPU) :

```bash
python scripts/download_sources.py
python scripts/build_index.py
```

Évaluation et tests :

```bash
python scripts/evaluate.py                # ablation du retrieval + calibration du garde-fou (sans LLM)
python scripts/evaluate.py --generation   # + évaluation bout en bout avec le LLM configuré
python scripts/make_dialogues.py          # régénère eval/dialogues.md
pytest -q                                 # tests unitaires
./docs/report/build_pdf.sh                # régénère le rapport PDF avec les derniers résultats
```

## 6. Résultats (extrait)

Jeu d'évaluation : **62 questions annotées** (`eval/questions.jsonl`) — 50 dans le périmètre
(article ou source attendus, faits attendus) et 12 hors périmètre (dont d'autres domaines du droit).

**Retrieval** (`python scripts/evaluate.py`) — l'article attendu est-il retrouvé ?

| Configuration | Hit@1 | Hit@3 | Hit@6 | MRR@10 | Latence CPU |
|---|---:|---:|---:|---:|---:|
| BM25 seul | 0,48 | 0,56 | 0,64 | 0,533 | < 1 ms |
| Dense seul (e5-small) | 0,56 | 0,68 | 0,78 | 0,641 | 11 ms |
| Hybride RRF | 0,52 | 0,68 | 0,76 | 0,610 | 11 ms |
| Hybride + re-ranking | 0,66 | 0,82 | 0,86 | 0,742 | 1,9 s |
| **Hybride + re-ranking + expansion (retenu)** | **0,68** | **0,84** | **0,90** | **0,770** | 2,0 s |

**Garde-fou hors périmètre** : avec le seuil retenu (−1,3), 98 % des questions légitimes passent
et 83 % des questions hors sujet sont refusées *sans appel au LLM* ; les cas limites
(fiscalité, droit pénal) sont ensuite refusés par le LLM (`NON_TROUVÉ`).

**Bout en bout** (`python scripts/evaluate.py --generation`) :

| Indicateur | Groq gpt-oss-120b (recommandé) | Qwen2.5-3B local (4 bits) |
|---|---:|---:|
| Questions hors périmètre correctement refusées | **12/12** | **12/12** |
| Questions légitimes traitées (non refusées) | **44/50** | 38/50 |
| Réponses donnant le fait attendu | **44/44** | 38/38 (vérif. manuelle) |
| Réponses citant leurs sources | 100 % | 100 % |
| Articles / valeurs non vérifiables (signalés à l'utilisateur) | 1 / 1 (faux positif, corrigé) | 0 / 2 (vraies erreurs) |
| Latence médiane | 8,0 s | 6,2 s (GPU 6 Go) |

Les 6 refus de gpt-oss-120b viennent tous de la recherche (article attendu absent du contexte ou mal classé)
ou de questions trop vagues ; le modèle 3B refuse en plus 7 questions par excès de prudence.

Détails, figures et analyse des erreurs : rapport, § 5. Exemples de conversations : `eval/dialogues.md` (gpt-oss-120b) et `eval/dialogues_qwen3b.md` (modèle local).

## 7. Limites connues

- Corpus limité au Code du travail, à des fiches choisies et aux guides CNIL : pas de
  **jurisprudence** ni de **conventions collectives** (qui modifient souvent les règles légales).
- Les réponses ne valent qu'à la date d'extraction du corpus (cf. `data/index/manifest.json`).
- Le garde-fou repose sur un seuil de score : une question *proche* du domaine mais non couverte
  peut passer le seuil — le LLM doit alors répondre `NON_TROUVÉ`.
- La qualité rédactionnelle dépend du LLM choisi (un modèle 3B local est nettement moins
  fiable qu'un modèle de 120 B via API).
- Les fournisseurs d'API retirent des modèles (Groq a retiré `llama-3.3-70b-versatile` le
  16/08/2026) : le chatbot bascule alors sur `LLM_FALLBACK_MODELS`, mais il faut tenir la liste à jour.

## 8. Sources et licences

Code du travail : Légifrance / base LEGI (DILA), Licence Ouverte 2.0, via le jeu de données
Hugging Face [`louisbrulenaudet/code-travail`](https://huggingface.co/datasets/louisbrulenaudet/code-travail).
Guides et fiches CNIL, fiches Service-Public.fr : Licence Ouverte 2.0. Détail : `data/sources.yaml`.
