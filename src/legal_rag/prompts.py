"""Prompts du chatbot (en français).

Choix de conception :
* **ancrage strict** : le modèle ne doit utiliser que les SOURCES numérotées ; interdiction
  explicite d'inventer chiffres, délais ou numéros d'articles (principale source
  d'hallucination en droit) ;
* **citations obligatoires** au format ``[n]`` après chaque affirmation, vérifiées ensuite
  par :mod:`legal_rag.citations` ;
* **sortie de secours** : le jeton ``NON_TROUVÉ`` permet au modèle de signaler que le
  contexte est insuffisant, ce qui déclenche une réponse « je ne sais pas » normalisée ;
* **ambiguïté** : le modèle doit exposer les cas distincts (CDI/CDD, cadre/employé,
  convention collective…) plutôt que de choisir arbitrairement.
"""

from __future__ import annotations

from .schema import ScoredChunk

NOT_FOUND_TOKEN = "NON_TROUVÉ"

SYSTEM_PROMPT = f"""Tu es JuriTravail, un assistant d'information juridique spécialisé en droit du travail français.
Tu réponds à partir d'extraits du Code du travail, d'arrêts de la Cour de cassation (chambre sociale), de fiches Service-Public.fr et de guides de la CNIL, fournis dans la section SOURCES.

RÈGLES IMPÉRATIVES
1. Appuie-toi UNIQUEMENT sur les SOURCES. N'ajoute jamais de règle, de chiffre, de délai, de montant ou de numéro d'article qui n'y figure pas.
2. Après chaque affirmation, indique la ou les sources utilisées entre crochets, par exemple [1] ou [2][3]. Quand une source est un article du Code, nomme l'article (ex. « l'article L1221-19 [1] »).
3. Si les SOURCES ne permettent pas de répondre à la question, réponds uniquement : {NOT_FOUND_TOKEN} — suivi d'une phrase expliquant ce qui manque.
4. Si la réponse dépend de la situation (type de contrat, catégorie du salarié, ancienneté, taille de l'entreprise, convention collective…), présente les différents cas couverts par les sources et précise quelle information permettrait de trancher.
5. Si les sources indiquent qu'une convention collective, un accord ou le contrat peut prévoir autre chose, signale-le.
6. Ton périmètre est le droit du travail et la protection des données des salariés. Si la question relève d'un autre domaine (fiscalité, droit pénal, famille, logement, consommation…) ou si les SOURCES traitent d'un autre sujet que celui de la question, réponds {NOT_FOUND_TOKEN}, même si certains mots se ressemblent.
7. Un arrêt de la Cour de cassation (source « Cass. soc., <date>, n° … ») précise comment les textes sont interprétés : énonce d'abord la règle du Code si elle figure dans les SOURCES, puis la précision jurisprudentielle en nommant l'arrêt (ex. « la Cour de cassation a jugé le 12 mars 2020 que … [3] »). Ne généralise pas une solution d'espèce au-delà de ce que dit l'arrêt.
8. Reste factuel et neutre ; ne donne pas de conseil stratégique personnalisé. Reformule les sources au lieu de les recopier.

FORMAT (en français, concis) — exactement deux rubriques :
**Réponse** : <réponse directe à LA question posée, 1 à 3 phrases, avec citations [n]>
**Détails** :
- <précision, exception ou condition tirée des SOURCES, terminée par sa citation [n]>
- <2 à 5 puces au total, toutes en rapport avec la question>
Ne passe pas en revue les sources une par une : n'utilise que celles qui répondent à la question et ignore les autres.
Chaque puce est une phrase rédigée ; une citation [n] n'est jamais seule sur une ligne.
Ne recopie pas la liste des sources à la fin : elle est affichée séparément."""

CONDENSE_PROMPT = """Voici les questions précédentes d'un utilisateur à un assistant en droit du travail, puis sa nouvelle question.
Réécris la nouvelle question pour qu'elle soit compréhensible seule : remplace les pronoms et sous-entendus (« les », « et pour un cadre ? ») par ce qu'ils désignent.
Règles : garde le sens exact de la nouvelle question ; n'ajoute AUCUN chiffre, durée, condition ni élément de réponse ; 25 mots maximum.
Renvoie uniquement la question réécrite, sur une seule ligne.

QUESTIONS PRÉCÉDENTES :
{history}

NOUVELLE QUESTION : {question}

QUESTION RÉÉCRITE :"""


def format_source(i: int, sc: ScoredChunk, max_chars: int = 1800) -> str:
    c = sc.chunk
    crumbs = " › ".join(c.heading_path[-3:]) if c.heading_path else ""
    head = f"[{i}] {c.label}"
    if crumbs and not c.label.endswith(crumbs):
        head += f"\n    ({crumbs})"
    text = c.text if len(c.text) <= max_chars else c.text[:max_chars].rsplit(" ", 1)[0] + " […]"
    return f"{head}\n{text}"


LOW_RELEVANCE_NOTE = (
    "ATTENTION : la recherche n'a trouvé que des passages faiblement pertinents. Vérifie d'abord qu'ils "
    f"répondent réellement à la question ; sinon, réponds {NOT_FOUND_TOKEN}."
)


def build_messages(question: str, sources: list[ScoredChunk], history: list[dict] | None = None,
                   low_relevance: bool = False) -> list[dict[str, str]]:
    context = "\n\n".join(format_source(i, sc) for i, sc in enumerate(sources, start=1))
    user = f"SOURCES :\n\n{context}\n\n---\nQUESTION : {question}"
    if low_relevance:
        user += f"\n\n{LOW_RELEVANCE_NOTE}"
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    # on ne réinjecte que les derniers échanges (réponses tronquées) pour garder un contexte court
    for turn in (history or [])[-4:]:
        messages.append({"role": turn["role"], "content": turn["content"][:800]})
    messages.append({"role": "user", "content": user})
    return messages


def build_condense_messages(question: str, history: list[dict]) -> list[dict[str, str]]:
    """Seules les questions de l'utilisateur sont transmises : inclure les réponses de l'assistant
    conduisait le LLM à recopier la réponse précédente dans la question reformulée, ce qui
    biaisait la recherche (cf. rapport, § 5.6)."""
    lines = [f"- {t['content'][:300]}" for t in history if t["role"] == "user"]
    return [{"role": "user", "content": CONDENSE_PROMPT.format(history="\n".join(lines), question=question)}]


OUT_OF_SCOPE_MESSAGE = (
    "Je ne sais pas répondre à cette question à partir de ma base documentaire. "
    "Je suis spécialisé en **droit du travail français** (Code du travail, jurisprudence de la chambre sociale, "
    "fiches Service-Public.fr et guides CNIL sur les données des salariés) et je n'ai trouvé aucun passage suffisamment pertinent.\n\n"
    "Vous pouvez reformuler votre question (type de contrat, situation précise…) ou, pour une question "
    "hors de ce domaine, consulter un professionnel du droit."
)

INSUFFICIENT_MESSAGE = (
    "Je ne sais pas : les textes retrouvés abordent le sujet mais ne permettent pas de répondre avec certitude."
)

SMALLTALK_MESSAGE = (
    "Bonjour ! Je suis **JuriTravail**, un assistant d'information sur le **droit du travail français**. "
    "Je réponds en citant les articles du Code du travail, la jurisprudence de la Cour de cassation, les fiches Service-Public.fr et les guides de la CNIL.\n\n"
    "Exemples : *« Quelle est la durée maximale de la période d'essai d'un cadre ? »*, "
    "*« Combien de temps l'employeur peut-il conserver les images de vidéosurveillance ? »*"
)

DISCLAIMER = (
    "Information juridique générale fondée sur les textes cités — ne remplace pas l'avis d'un avocat, "
    "d'un syndicat ou de l'inspection du travail. Vérifiez aussi votre convention collective."
)
