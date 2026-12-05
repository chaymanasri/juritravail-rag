# Exemples de dialogues — LLM local Qwen2.5-3B (comparaison ; voir dialogues.md pour la configuration recommandée)

*Générés automatiquement le 30/11/2026 par `scripts/make_dialogues.py` — LLM : `hf:Qwen/Qwen2.5-3B-Instruct`.*

## Question simple

_Réponse factuelle appuyée sur un article du Code._

**👤 Utilisateur :** Quelle est la durée maximale de la période d'essai pour un cadre en CDI ?

**⚖️ JuriTravail** — statut `answered`, confiance **élevée**, 19.9 s

**Réponse** : La durée maximale de la période d'essai pour un cadre en CDI est de 4 mois.

**Détails** :
- [4] Le contrat de travail à durée indéterminée peut comporter une période d'essai dont la durée maximale est : 4 mois pour les cadres.
- [1] Indique que la période d'essai pour un cadre en CDI est de 4 mois, conformément au Code du travail.
- [3] Confirme également que la durée maximale de la période d'essai pour un cadre en CDI est de 4 mois.
- [2] Mentionne que la durée maximale de la période d'essai pour un cadre en CDI est de 4 mois, mais précise que c'est pour les employés et les agents de maîtrise, ce qui est différent de la définition donnée dans [4].
- [6] Ne concerne pas la durée de la période d'essai pour un cadre en CDI, car il s'agit d'un contrat à durée déterminée.

*Sources citées :*
- [4] Code du travail, art. L1221-19 — <https://www.legifrance.gouv.fr/codes/article_lc/LEGIARTI000019071113>
- [1] Service-Public.fr — Période d'essai pour un salarié — CDI › Cadre — <https://www.service-public.gouv.fr/particuliers/vosdroits/F1643>
- [3] Service-Public.fr — Période d'essai pour un salarié — CDI › Agent de maîtrise ou technicien — <https://www.service-public.gouv.fr/particuliers/vosdroits/F1643>
- [2] Service-Public.fr — Période d'essai pour un salarié — CDI › Employé ou ouvrier — <https://www.service-public.gouv.fr/particuliers/vosdroits/F1643>
- [6] Code du travail, art. L1242-10 — <https://www.legifrance.gouv.fr/codes/article_lc/LEGIARTI000006901204>


---

## Langage courant

_Vocabulaire familier (« patron », « virer ») ramené à la terminologie juridique._

**👤 Utilisateur :** Mon patron peut-il me virer sans entretien préalable ?

**⚖️ JuriTravail** — statut `insufficient`, confiance **faible**, 6.1 s

Je ne sais pas : les textes retrouvés abordent le sujet mais ne permettent pas de répondre avec certitude.


---

## Article précis

_L'article demandé est retrouvé par correspondance exacte._

**👤 Utilisateur :** Que dit l'article L1237-13 ?

**⚖️ JuriTravail** — statut `answered`, confiance **élevée**, 13.2 s

**Réponse** : L'article L1237-13 du Code du travail définit les conditions de la rupture conventionnelle. Il stipule que cette rupture ne peut intervenir avant le lendemain du jour de l'homologation. De plus, la convention de rupture doit fixer la date de rupture du contrat de travail, qui ne peut intervenir avant le lendemain du jour de l'homologation. Cette date est également la date à partir de laquelle chacune des parties dispose d'un délai de quinze jours calendaires pour exercer son droit de rétractation.

**Détails** :
- [1] : L'article L1237-13 du Code du travail définit les conditions de la rupture conventionnelle.
- [2] : Conformément aux dispositions du X de l'article 40 et du III de l'article 10 de l'ordonnance n° 2017-1387 du 22 septembre 2017, ces dispositions entreront en vigueur à la date de publication des décrets d'application, au plus tard le 1er janvier 2018.
- [3] : Par dérogation aux dispositions de l'article L. 1237-14, la rupture conventionnelle est soumise à l'autorisation de l'inspecteur du travail dans les conditions prévues au chapitre Ier du titre Ier du livre IV, à la section 1 du chapitre Ier et au chapitre II du titre II du livre IV de la deuxième partie.
- [4] : Le bilan de la mise en œuvre de l'accord portant rupture conventionnelle collective est transmis au directeur régional des entreprises, de la concurrence, de la consommation, du travail et de l'emploi compétent.
- [5] : L'autorité administrative valide l'accord collectif dès lors qu'elle s'est assurée de sa conformité, de la présence des clauses prévues et du caractère précis et concret des mesures prévues.

*Sources citées :*
- [1] Code du travail, art. L1237-13 — <https://www.legifrance.gouv.fr/codes/article_lc/LEGIARTI000019071182>
- [2] Code du travail, art. L1237-19-10 — <https://www.legifrance.gouv.fr/codes/article_lc/LEGIARTI000035623990>
- [3] Code du travail, art. L1237-15 — <https://www.legifrance.gouv.fr/codes/article_lc/LEGIARTI000024396475>
- [4] Code du travail, art. D1237-12 — <https://www.legifrance.gouv.fr/codes/article_lc/LEGIARTI000036247496>
- [5] Code du travail, art. L1237-19-3 — <https://www.legifrance.gouv.fr/codes/article_lc/LEGIARTI000036762161>


---

## Guide CNIL

_Question relevant des données personnelles des salariés._

**👤 Utilisateur :** Combien de temps l'employeur peut-il conserver les images de vidéosurveillance ?

**⚖️ JuriTravail** — statut `answered`, confiance **élevée**, 21.4 s

**Réponse** : L'employeur doit définir la durée de conservation des images issues des caméras. Cette durée doit être en lien avec l'objectif poursuivi par les caméras. En principe, cette durée n'excède pas un mois. En règle générale, conserver les images quelques jours suffit, sauf circonstances exceptionnelles à effectuer les vérifications nécessaires en cas d'incident et permet d'enclencher d'éventuelles procédures disciplinaires ou pénales. Si de telles procédures sont engagées, les images sont alors extraites du dispositif (après consignation de cette opération dans un cahier spécifique) et conservées pour la durée de la procédure.

**Détails** :
- [1] : L’employeur doit définir la durée de conservation des images issues des caméras. Cette durée doit être en lien avec l'objectif poursuivi par les caméras. En principe, cette durée n'excède pas un mois. En règle générale, conserver les images quelques jours suffit, sauf circonstances exceptionnelles à effectuer les vérifications nécessaires en cas d'incident et permet d'enclencher d'éventuelles procédures disciplinaires ou pénales. Si de telles procédures sont engagées, les images sont alors extraites du dispositif (après consignation de cette opération dans un cahier spécifique) et conservées pour la durée de la procédure.
- [2] : Vidéosurveillance à des fins de sécurisation des biens et des personnes. Images de vidéosurveillance. 1 mois à compter de la captation des images. À noter : en règle générale, conserver les images quelques jours suffit à effectuer les vérifications nécessaires en cas d’incident, et permet d’enclencher d’éventuelles procédures disciplinaires ou pénales. Si une procédure disciplinaire ou pénale est engagée, les images sont extraites du dispositif (après consignation de cette opération sur un support spécifique) et conservées pour la durée de la procédure dans un autre traitement ayant des finalités et des durées de conservation propres.
- [3] : Le temps de procéder à la vérification ou au contrôle. 5 ans à compter de la vérification ou du contrôle et en tout état de cause, conserver les informations relatives aux deux derniers contrôles et vérifications. Ce cas concerne la gestion des accidents du travail, ce qui est différent de la vidéosurveillance pour la sécurité des biens et des personnes.
- [4] : Ne pas utiliser d’outil de surveillance permanente. De tels procédés sont particulièrement invasifs et s’analysent en une surveillance permanente et disproportionnée des activités des employés. Cela concerne la surveillance permanente, ce qui est différent de la vidéosurveillance pour la sécurité des biens et des personnes.
- [5] : Les données relatives à un salarié/agent sont conservées le temps de sa présence dans l’organisme. Une fois le salarié/agent parti, certaines informations doivent être conservées par l’employeur sur un support d’archive (par exemple, 5 ans après le départ du salarié pour les bulletins de paie). Cela concerne la gestion du personnel, ce qui est différent de la vidéosurveillance pour la sécurité des biens et des personnes.

*Sources citées :*
- [1] CNIL — La vidéosurveillance-vidéoprotection au travail — Pendant combien de temps conserver les images ? — <https://www.cnil.fr/fr/la-videosurveillance-videoprotection-au-travail>
- [2] CNIL — Référentiel des durées de conservation (gestion des ressources humaines) — Sécurisation des personnes et des biens (p. 7) — <https://www.cnil.fr/sites/default/files/2026-04/referentiel_durees_de_conservation_gestion_des_ressources_humaines.pdf>
- [3] CNIL — Référentiel des durées de conservation (gestion des ressources humaines) — Gestion des accidents du travail (p. 12) — <https://www.cnil.fr/sites/default/files/2026-04/referentiel_durees_de_conservation_gestion_des_ressources_humaines.pdf>
- [4] CNIL — Questions-réponses sur le télétravail — L’employeur peut-il surveiller constamment ses salariés ? › Ne pas utiliser d’outil de surveillance permanente — <https://www.cnil.fr/fr/les-questions-reponses-de-la-cnil-sur-le-teletravail>
- [5] CNIL — Les règles pour la gestion du personnel — Quelles garanties pour la vie privée ? › Une durée de conservation limitée — <https://www.cnil.fr/fr/les-regles-pour-la-gestion-du-personnel>


---

## Cas ambigu

_La réponse dépend de la situation : le chatbot doit présenter les cas._

**👤 Utilisateur :** Quelle est la durée de la période d'essai ?

**⚖️ JuriTravail** — statut `answered`, confiance **élevée**, 12.0 s

**Réponse** : La durée de la période d'essai varie selon le type de contrat et les dispositions conventionnelles. Pour un intérim, si le contrat est de 1 à 2 mois, la période d'essai est de 3 jours maximum. Si le contrat est supérieur à 2 mois, la période d'essai est de 5 jours maximum. Pour un CDI, la période d'essai maximale est de 4 mois. Pour un contrat à durée déterminée, la période d'essai ne peut excéder une durée calculée à raison d'un jour par semaine, dans la limite de deux semaines pour un contrat de 6 mois ou un mois pour les autres cas.

**Détails** :
- [1] : La durée de la période d'essai est de 3 jours maximum pour un contrat de 1 à 2 mois d'intérim.
- [2] : La durée de la période d'essai est de 5 jours maximum pour un contrat supérieur à 2 mois d'intérim.
- [3] : La durée maximale de la période d'essai pour un CDI est de 4 mois.
- [4] : La durée de la période d'essai pour un contrat de 1 mois maximum d'intérim est de 2 jours maximum.
- [5] : Pour un contrat à durée déterminée, la période d'essai ne peut excéder une durée calculée à raison d'un jour par semaine, dans la limite de deux semaines pour un contrat de 6 mois ou un mois pour les autres cas.
- [6] : Pour un contrat à durée déterminée, la période d'essai ne peut excéder une durée calculée à raison d'un jour par semaine, dans la limite de deux semaines pour un contrat de 6 mois ou un mois pour les autres cas.

*Sources citées :*
- [1] Service-Public.fr — Période d'essai pour un salarié — Intérim › Contrat entre 1 mois et 2 mois — <https://www.service-public.gouv.fr/particuliers/vosdroits/F1643>
- [2] Service-Public.fr — Période d'essai pour un salarié — Intérim › Contrat supérieur à 2 mois — <https://www.service-public.gouv.fr/particuliers/vosdroits/F1643>
- [3] Service-Public.fr — Période d'essai pour un salarié — CDI › Cadre — <https://www.service-public.gouv.fr/particuliers/vosdroits/F1643>
- [4] Service-Public.fr — Période d'essai pour un salarié — Intérim › Contrat de 1 mois maximum — <https://www.service-public.gouv.fr/particuliers/vosdroits/F1643>
- [5] Code du travail, art. L1221-21 — <https://www.legifrance.gouv.fr/codes/article_lc/LEGIARTI000019071109>
- [6] Code du travail, art. L1242-10 — <https://www.legifrance.gouv.fr/codes/article_lc/LEGIARTI000006901204>


---

## Conversation avec suivi

_La 2ᵉ question n'a de sens qu'avec l'historique : elle est reformulée._

**👤 Utilisateur :** Combien de jours de congés payés acquiert-on par mois ?

**⚖️ JuriTravail** — statut `answered`, confiance **faible**, 8.6 s

**Réponse** : Le salarié acquiert droit à 2,5 jours ouvrables par mois de travail effectif chez le même employeur.

**Détails** :
- [1] : Le salarié a droit à un congé de deux jours et demi ouvrables par mois de travail effectif chez le même employeur.
- [4] : Par dérogation, la durée du congé est de deux jours ouvrables par mois, dans la limite d'une attribution de vingt-quatre jours ouvrables par période de référence.
- [6] : Sont assimilées à un mois de travail effectif pour la détermination de la durée du congé les périodes équivalentes à quatre semaines ou vingt-quatorze jours de travail.

**Interprétation** : Les articles [1] et [4] consistent en une dérogation à la règle générale énoncée dans [1], tandis que [6] précise que ces périodes équivalentes à un mois de travail effectif sont considérées pour déterminer la durée du congé. Les articles [1] et [4] sont cohérents car ils consistent tous deux à définir la durée du congé à 2,5 jours ouvrables par mois de travail effectif.

*Sources citées :*
- [1] Code du travail, art. L3141-3 — <https://www.legifrance.gouv.fr/codes/article_lc/LEGIARTI000033020826>
- [4] Code du travail, art. L3141-5-1 — <https://www.legifrance.gouv.fr/codes/article_lc/LEGIARTI000049459068>
- [6] Code du travail, art. L3141-4 — <https://www.legifrance.gouv.fr/codes/article_lc/LEGIARTI000033020822>

> ⚠️ Valeur(s) absente(s) des sources retrouvées (possible erreur du modèle, à vérifier) : 14 jour.

---

**👤 Utilisateur :** Et peut-on les prendre dès l'embauche ?

> *Requête de recherche reformulée :* Et peut-on bénéficier des congés payés dès la date d'embauche ?

**⚖️ JuriTravail** — statut `answered`, confiance **élevée**, 6.9 s

**Réponse** : Oui, le salarié bénéficie des congés payés dès son embauche dans l'entreprise, quelle que soit son ancienneté.

**Détails** :
- Le salarié bénéficie des congés payés dès son embauche, comme le stipule l'article L3141-12 du Code du travail [2].
- Cette règle s'applique indépendamment des règles de détermination de la période de prise des congés et de l'ordre des départs, ainsi que des règles de fractionnement du congé, qui sont fixées dans les conditions prévues à la présente section [1].
- Cependant, le salarié doit respecter la période de prise de congés et l'ordre des départs fixés par l'employeur [1].

*Sources citées :*
- [2] Code du travail, art. L3141-12 — <https://www.legifrance.gouv.fr/codes/article_lc/LEGIARTI000033020775>
- [1] Service-Public.fr — Congés payés du salarié dans le secteur privé — Autre situation — <https://www.service-public.gouv.fr/particuliers/vosdroits/F2258>


---

## Hors périmètre (sans rapport)

_Le garde-fou refuse sans appeler le LLM._

**👤 Utilisateur :** Quelle est la recette de la tarte tatin ?

**⚖️ JuriTravail** — statut `out_of_scope`, confiance **nulle**, 0.3 s

Je ne sais pas répondre à cette question à partir de ma base documentaire. Je suis spécialisé en **droit du travail français** (Code du travail, fiches Service-Public.fr et guides CNIL sur les données des salariés) et je n'ai trouvé aucun passage suffisamment pertinent.

Vous pouvez reformuler votre question (type de contrat, situation précise…) ou, pour une question hors de ce domaine, consulter un professionnel du droit.

> ⚠️ Score du meilleur passage (-4.76) sous le seuil.

---

## Hors périmètre (autre domaine du droit)

_Question juridique, mais hors droit du travail._

**👤 Utilisateur :** Comment résilier mon bail de location ?

**⚖️ JuriTravail** — statut `out_of_scope`, confiance **nulle**, 0.3 s

Je ne sais pas répondre à cette question à partir de ma base documentaire. Je suis spécialisé en **droit du travail français** (Code du travail, fiches Service-Public.fr et guides CNIL sur les données des salariés) et je n'ai trouvé aucun passage suffisamment pertinent.

Vous pouvez reformuler votre question (type de contrat, situation précise…) ou, pour une question hors de ce domaine, consulter un professionnel du droit.

> ⚠️ Score du meilleur passage (-2.78) sous le seuil.

---
