# Guide de l'oral : la logique et les concepts derrière chaque phrase

Ce document suit le script ([ORAL_SCRIPT.md](ORAL_SCRIPT.md)) slide par slide. Pour chaque slide :
- **L'idée** : ce que la slide doit faire comprendre au jury, en une phrase.
- **Concepts** : les notions à maîtriser pour pouvoir les réexpliquer avec tes mots.
- **Pourquoi ce choix** : la logique de la décision et les alternatives écartées.
- **Si on te demande** : les questions probables et une réponse courte.

Les décisions détaillées sont dans [DECISIONS.md](DECISIONS.md) (D01 à D22), les chiffres dans [EXPERIMENTS.md](EXPERIMENTS.md).

---

## La trame en 6 phrases

1. Le prix horaire du BTC est presque une marche aléatoire : la tendance est 70 fois plus petite que le bruit.
2. Donc le danger principal n'est pas « l'agent n'apprend pas », c'est « **on prend du hasard pour un gain** ».
3. La baseline DQN le montre : son meilleur checkpoint est un tirage chanceux, et ses Q-values sont presque égales.
4. Chaque optimisation vise un symptôme précis. Ce qui marche le mieux, c'est plus de données. Ce qui donne plus de capacité au réseau (normalisation, features) le fait sur-apprendre.
5. Des règles écrites **avant** de voir les résultats ont empêché deux fois de retenir un faux gain : le +13.7 %, puis les runs du tour 5.
6. Sur le test, R4 gagne +11 % mais ne bat pas le marché (+21 %). L'écart avec la baseline est dans la marge d'incertitude mesurée à l'avance.

Le fil rouge, à répéter : **le vrai défi est de distinguer un vrai gain du hasard**.

---

## Slide 1 · Le problème

**L'idée** : poser le problème comme un problème de RL (état, action, reward), et dire ce qu'on cherche à maximiser.

**Concepts**
- **MDP** (Markov Decision Process). À chaque pas `t` (une heure), l'agent observe un état `s_t`, choisit une action `a_t` et reçoit une reward `r_t`. Il cherche la politique qui maximise la somme des rewards futures, actualisées par `γ`.
- **État** : les 5 features du notebook (calculées sur la bougie courante : close, open, high, low, volume, rapportés les uns aux autres) plus 2 features de position (position actuelle, position réelle). Soit 7 nombres.
- **Actions** : un index dans `[-1, 0, 0.5, 1, 2]`. Ce sont des positions cibles, en fraction du portefeuille :
  - −1 = short, on emprunte du BTC pour le vendre (on gagne si le prix baisse, avec des intérêts d'emprunt) ;
  - 0 = cash ;
  - 0.5 = moitié du portefeuille en BTC ;
  - 1 = tout en BTC (= Buy & Hold) ;
  - 2 = levier ×2, on emprunte des dollars pour acheter deux fois plus de BTC (gains et pertes doublés).
- **Reward = log-rendement** `ln(V_t / V_{t−1})`, où `V` est la valeur du portefeuille. La somme se télescope : `Σ ln(V_t/V_{t−1}) = ln(V_T/V_0)`. Maximiser la somme des rewards revient donc exactement à maximiser le rendement total. Les frais sont déduits de `V`, donc ils sont dans la reward.
- **Épisode** : un passage complet de l'agent sur une série de prix, du début à la fin. L'évaluation lance 10 épisodes sur le même mois. Ils ne diffèrent que par la **position initiale**, tirée au hasard par l'environnement.

**Si on te demande**
- *Pourquoi le log-rendement plutôt que le rendement simple ?* Les log-rendements s'additionnent dans le temps, alors que les rendements simples se multiplient. La somme des rewards (ce que le RL maximise) est donc exactement le rendement total.

---

## Slide 2 · Donnée, baselines, protocole

**L'idée** : il y a très peu de signal, rester en cash est déjà dur à battre, et on ne triche pas avec le test.

**Concepts**
- **Drift** (tendance) : le rendement horaire moyen, ≈ −0.007 %/h sur nos données.
- **Bruit** (volatilité) : l'écart-type du rendement horaire, σ ≈ 0.47 %.
  - Rapport ≈ 70. Une heure donnée ne dit presque rien sur la tendance : c'est ce qu'on appelle une quasi **marche aléatoire**.
  - Pour qu'un agent gagne, il doit trouver des états où le rendement futur moyen est différent de ce drift. Ces écarts sont minuscules devant le bruit.
- **Baselines triviales** : des stratégies sans apprentissage, qui donnent un point de comparaison.
  - *Random* (une action au hasard chaque heure) : −18 %, presque entièrement à cause des frais, car il change de position sans arrêt.
  - *Buy & Hold* (position 1 tout le temps) : −4.3 %, c'est le rendement du marché sur la val.
  - *Flat* (position 0) : ≈ 0 %. C'est la barre : un agent qui fait moins que zéro ferait mieux de ne rien faire.
- **Train / validation / test**
  - *Train* : les données sur lesquelles le réseau apprend.
  - *Validation* (17/06 → 17/08/2026, 1 464 h) : sert à **comparer** les expériences et **choisir**. Elle est prise juste avant le test, pour que les conditions de marché soient proches.
  - *Test* = la période d'évaluation imposée (17/08 → 17/09/2026, 744 h). On ne le regarde qu'une fois, à la fin.
- **Pourquoi ne jamais choisir sur le test ?** Si on essaie 20 configurations et qu'on garde la meilleure sur le test, le score retenu est optimiste par construction : on a sélectionné la configuration qui a eu de la chance **sur ce mois-là**. C'est le **biais de sélection**. Le test ne mesure plus la performance réelle.

**Si on te demande**
- *Votre val est utilisée ≈ 15 fois, elle n'est donc plus fiable ?* Oui, elle est optimiste pour la même raison. C'est pour ça que le test est resté fermé jusqu'au bout, et que c'est listé dans les limites.
- *Avez-vous regardé le test pendant le projet ?* Une fois, par accident : un script de vérification a affiché le rendement du marché sur la période (D04). C'est documenté. Aucun modèle n'a été entraîné ou choisi dessus, et le script a été corrigé.

---

## Slide 3 · Choix de l'algorithme (A1)

**L'idée** : DQN est le choix naturel pour 5 actions discrètes et une seule série historique ; Double DQN corrige un défaut que ce problème rend grave ; PPO sert de contrepoint.

**Concepts**
- **Q-value** `Q(s, a)` : la somme des rewards futures attendue si on fait l'action `a` dans l'état `s` puis qu'on suit la politique. La politique de DQN est simplement `argmax_a Q(s, a)`.
- **Cible de Bellman** (DQN) : `y = r + γ · max_a Q_target(s′, a)`. Le réseau apprend à prédire `y` (MSE loss). On estime la valeur d'aujourd'hui avec la reward obtenue plus la valeur estimée de demain (*bootstrapping*).
- Les 3 ingrédients de DQN (TD3) :
  - **Replay buffer** : on stocke les transitions `(s, a, r, s′)` et on entraîne sur des mini-batchs tirés au hasard, ce qui casse la corrélation entre heures successives et réutilise chaque transition plusieurs fois ;
  - **Target network** : une copie du réseau, gelée et mise à jour tous les 250 pas, pour calculer `y`. Sans elle, la cible bouge à chaque mise à jour et l'apprentissage diverge ;
  - **ε-greedy** : avec une probabilité ε, une action au hasard (exploration). ε décroît de 1 vers 0.01 (×0.95 par épisode).
- **Off-policy** : DQN peut apprendre à partir de transitions générées par une autre politique (les anciennes, celles du buffer). C'est un vrai avantage ici : on n'a qu'**une** série historique, on la réutilise au maximum. PPO est **on-policy** : il jette ses données après chaque mise à jour.
- **Surestimation du max** : si toutes les vraies Q-values sont égales mais que les estimations sont bruitées, le `max` choisit systématiquement l'estimation qui a le plus gros bruit positif. Formellement, `E[max] ≥ max E`. Avec le bootstrapping, cette erreur se propage d'un pas à l'autre. Notre signal est très faible et le bruit fort, donc c'est le pire cas.
- **Double DQN** : `y = r + γ · Q_target(s′, argmax_a Q_online(s′, a))`. Le réseau online **choisit** l'action, le réseau target **l'évalue**. Leurs erreurs sont en partie indépendantes, donc le bruit positif qui a fait choisir l'action n'est plus celui qui l'évalue. Dans le code, seule `compute_target` change.
- **PPO** (TD6) : il apprend directement une politique stochastique π(a|s), avec un réseau acteur-critique :
  - l'**acteur** donne les probabilités des actions, le **critique** estime V(s) ;
  - **GAE** calcule l'avantage, c'est-à-dire de combien une action a fait mieux que prévu ;
  - le **ratio clippé** (ε = 0.2) empêche la nouvelle politique de trop s'éloigner de l'ancienne à chaque mise à jour.

**Pourquoi ce choix / alternatives écartées**
- *Tabulaire* (Q-learning, SARSA) : les états sont continus, il faudrait les discrétiser grossièrement.
- *REINFORCE* : il utilise le retour complet de l'épisode (Monte Carlo). Sur 7 300 pas, la variance de ce retour est énorme.
- *Offline RL* (CQL, IQL) : utile quand on ne peut pas interagir avec l'environnement. Ici on a un simulateur, donc pas nécessaire.

**Si on te demande**
- *Pourquoi pas PPO comme agent final ?* Il a été testé. Son meilleur score (+1.2 %) venait d'un biais short qui collait à une val baissière, et il perd sur toutes les fenêtres haussières passées (slide 5).

---

## Slide 4 · Résultats initiaux → idées d'optimisation (A2 + A3)

**L'idée** : la baseline ne « marche » pas, et on comprend précisément pourquoi grâce à trois symptômes chiffrés. Chaque optimisation vise l'un d'eux.

**Concepts**
- **Checkpoint** : une sauvegarde des poids du réseau à un moment de l'entraînement.
  - `model_best` = celui qui a le meilleur score de val sur les 100 épisodes ;
  - `model_last` = celui de la fin.
- **Pourquoi `model_best` est trompeur** : le score de val varie d'environ 15 points d'un épisode à l'autre (σ ≈ 14.6 %, moyenne ≈ −9 %). Le maximum de 100 tirages aussi bruités est mécaniquement autour de la moyenne + 2.5σ, soit ≈ +27 %. Le +21 % n'est pas une compétence, c'est le maximum du bruit.
  - D'où le **critère retenu** (D13) : la moyenne de la val sur les 10 derniers épisodes, qui lisse ce bruit.
- **Écart de Q entre actions ≈ 0.0002** : dans chaque état, les 5 Q-values sont presque identiques. L'argmax est alors décidé par de minuscules erreurs d'approximation du réseau, pas par une préférence apprise.
  - Conséquence : selon la seed, la politique finale est **presque constante** (une seed reste à 0.5, une autre à −1, etc.). Elle n'a pas appris à réagir à l'état.
- **Q réaliste ≈ −0.007** : avec γ = 0.99, l'horizon effectif est `1/(1−γ) = 100` heures. Une Q-value réaliste vaut donc à peu près le drift × 100 = −0.00007 × 100 = −0.007. Le réseau donnait +0.04 : il est trop optimiste, c'est la surestimation de la slide 3.
- **Les leviers** et leur justification :

| Symptôme | Levier | Logique |
|---|---|---|
| Q surestimées | Double DQN | Corrige le biais du max (slide 3). |
| Features d'échelles très différentes (≈ 0.005 contre ≈ 1) | Normalisation z-score | `(x − moyenne) / écart-type`, avec moyenne et écart-type calculés **sur le train seulement** (sinon fuite d'information). Le réseau voit des entrées comparables. |
| Frais, sur-trading | Pénalité de turnover | Reward d'entraînement `r − λ·|Δposition|`, avec λ = 5e-4. Changer de position coûte, donc l'agent ne bascule que si le gain attendu dépasse ce coût. |
| 1 an, un seul régime (train −44 %) | Données depuis 2022 | Plus d'exemples et plusieurs régimes (krach, creux, range, hausses). |
| Écarts de Q minuscules | Reward ×100, puis features enrichies | Rendre les différences entre actions plus grandes que le bruit d'approximation, ou donner à l'agent de quoi distinguer les états. |
| Pertes amplifiées par short et levier | Positions `[0, 0.5, 1]` | Moins de risque. |

- **Protocole** : une seule variable à la fois (sinon on ne sait pas ce qui a causé l'effet), plusieurs seeds (sinon on confond l'effet avec la variance de l'initialisation), comparaison toujours sur la val.

**Si on te demande**
- *Qu'est-ce qu'une seed ?* Le germe du générateur aléatoire. Il fixe l'initialisation du réseau, l'exploration et l'ordre des mini-batchs. Deux seeds = deux entraînements différents de la même configuration. Si le résultat change beaucoup d'une seed à l'autre, la configuration n'est pas fiable.

---

## Slide 5 · Expériences, tours 1 à 3 (A4)

**L'idée** : présenter les réussites **et** les échecs, avec la raison de chaque échec. La conclusion : la donnée compte plus que l'algorithme.

**Concepts et lecture de chaque run**
- **E1, Double DQN** : Q moyen 0.043 → 0.0043 (÷10), val −9.3 → −3.8 %. Le symptôme visé est corrigé.
  - Prudence : avec 3 seeds, le t de Welch ≈ 2. C'est un indice, pas une preuve.
- **E2, normalisation** : train ≈ +102 000 %, val −12 %. C'est le **sur-apprentissage** (*overfitting*) :
  - le réseau apprend par cœur les mouvements du train, heure par heure ;
  - la normalisation lui donne des entrées plus exploitables, il s'en sert pour mémoriser, y compris le bruit ;
  - le signe distinctif est l'énorme écart entre le score train et le score val.
- **E3, γ = 0.9** : horizon de 10 h au lieu de 100. Les Q sont à la bonne échelle, mais le gain reste dans le bruit.
- **P0, PPO** : +1.2 %, le seul au-dessus de Flat. Mais le contrôle de robustesse (EXPERIMENTS.md, « Vérifications de robustesse » : fenêtres de 2022 à 2024 que le modèle n'a jamais vues) montre qu'il perd dans **toutes** les fenêtres haussières (−24 % quand le marché fait +68 %).
  - Il a appris un biais short sur un train baissier (−44 %), et ce biais colle par chance à une val baissière. C'est un **pari directionnel**, pas une compétence de trading.
- **R2b, Double DQN + turnover** : score à peu près inchangé, mais résultats bien plus réguliers entre seeds (écart-type 15.5 → 2.0 %).
- **R3c, + données 2022+** : −1.5 %, le meilleur DQN, avec moitié moins de trades. Train +11 % seulement : il ne sur-apprend plus.
  - Les épisodes sont des **sous-épisodes de 7 296 pas** tirés au hasard dans 4.5 ans, pour garder la même longueur d'épisode qu'avant.
- **R3b (PPO + normalisation + 2022+)** : le sur-apprentissage de PPO disparaît (train −1 % contre +207 % sur 1 an). Le sur-apprentissage venait du manque de données.

**Nuance à connaître** : pour la famille DQN **normalisée**, plus de données ne suffit pas. R5c (tour 5) sur-apprend encore avec 2022+ (+1 184 % en train). La phrase « la donnée compte plus que l'algorithme » reste vraie (c'est le seul levier qui a amélioré la val), mais elle ne règle pas le sur-apprentissage dû à la normalisation.

**Si on te demande**
- *Pourquoi pas combiner tout ce qui marche ?* On l'a fait au tour 2. Les effets ne s'additionnent pas : DDQN + γ = 0.9 est pire que DDQN seul, car DDQN corrigeait déjà ce que γ = 0.9 corrigeait.

---

## Slide 6 · Ensemble et rigueur (A4)

**L'idée** : le moment où la méthode a évité une erreur. Puis R4, adopté de façon propre mais avec sa fragilité affichée.

**Concepts**
- **Ensemble de seeds** : on entraîne plusieurs seeds de la même config. À chaque heure, on **moyenne leurs Q-values** puis on prend l'argmax. L'idée est de réduire la variance : les erreurs indépendantes de chaque réseau se compensent.
- **Ce qui s'est passé**
  - Ensemble de 3 seeds de R3c : +13.7 % en val. Il restait en cash et passait à ×2 pendant une heure juste après une forte chute horaire.
  - Ce signal de rebond existe dans les données : après une baisse < −3 %, l'heure suivante vaut +0.14 % en moyenne. Mais sur la val, il ne se produit que 1 à 3 fois.
  - La règle écrite avant (D19) imposait 5 seeds. Avec 5 : −2.8 %, et le comportement « rebond » disparaît.
- **Artefact de composition** : chaque seed est une politique presque constante, mais pas la même (×2 à 85 %, 0.5 à 99 %, cash à 94 %…). La moyenne de 3 de ces politiques donne un comportement, la moyenne de 5 en donne un autre. Le score dépend du **choix des membres**, pas d'une stratégie apprise.
  - Preuve complémentaire : changer seulement la règle d'agrégation (vote majoritaire, Q normalisés) fait varier le score de −27 % à +9.5 %.
- **Règle fixée a priori (pré-enregistrement)** : on écrit et on commite le critère de décision **avant** de voir les résultats.
  - Sans ça, on est tenté d'essayer des variantes (3 seeds, 4 seeds, vote…) jusqu'à trouver celle qui donne un bon score. C'est le même biais de sélection que `model_best`, mais au niveau des choix d'analyse.
  - Le commit git horodaté prouve que la règle précède le résultat.
- **R4, reward ×100** : la cause racine est que les Q des 5 actions sont presque égales. Hypothèse :
  - les erreurs d'approximation du réseau ont une taille à peu près fixe, liée au pas d'Adam ;
  - multiplier la reward par 100 rend les vrais écarts entre actions plus grands que ces erreurs.
  - La pénalité de turnover est multipliée aussi, donc le rapport gain/coût reste le même.
  - Résultat : +5.30 % en ensemble de 5, règle D20 satisfaite (> −2.64 %, et au moins 3 seeds sur 5 non constantes : 4 sur 5).
- **Ce qui n'est pas démontré** : les Q sont multipliées par environ 100, exactement comme la reward. L'écart **relatif** entre actions n'a donc pas changé. Le seul effet observable est que les politiques sont moins constantes, sans qu'on puisse en isoler la cause. À dire honnêtement si on te pose la question.
- **Leave-one-out (LOO)** : on refait l'ensemble 5 fois, en retirant à chaque fois une seed différente (ensembles de 4). Si le score bouge beaucoup, il dépend de la composition.
  - R4 : de −9.4 % à +9.7 %, moyenne −0.7 % (contre −5.7 % pour R3c). C'est mieux que R3c, mais fragile.
  - Ce n'est pas une sélection : aucun sous-ensemble n'est retenu, on mesure juste la stabilité.

**Si on te demande**
- *Adam est invariant à l'échelle des gradients, alors pourquoi ×100 changerait quelque chose ?* Justement : Adam fait des pas de taille ≈ lr quelle que soit l'échelle. Les poids bougent donc autant à chaque pas, mais les sorties doivent être 100 fois plus grandes. La dynamique relative change, c'est l'hypothèse. Le mécanisme exact n'est pas démontré : seul l'effet « politiques moins constantes » est observé.
- *Le ±0.30 % affiché par `evaluate_agent`, c'est l'incertitude ?* Non. Les 10 épisodes ne diffèrent que par la position initiale, et la politique est déterministe. Ce ±std ne mesure que l'effet de la position de départ. La vraie incertitude se mesure entre seeds (LOO).

---

## Slide 7 · Tour 5

**L'idée** : deux dernières hypothèses, testées proprement avec un témoin, et une conclusion claire : plus d'information = plus de sur-apprentissage.

**Concepts**
- **Plan d'expérience avec témoin** :
  - R5a vs R4 → effet du short et du levier ;
  - R5c vs R4 → effet de la normalisation seule ;
  - R5b vs R5c → effet des **nouvelles features**, à normalisation égale.
  - R5c est le **témoin** : on doit normaliser pour ajouter les features (échelles très différentes). Sans R5c, on ne saurait pas si un effet vient des features ou de la normalisation.
- **Features enrichies** :
  - `ret_6h / 24h / 168h` : rendements passés sur 6 h, 1 jour, 1 semaine (tendance, ou au contraire retour à la moyenne) ;
  - `vol_24h` : volatilité des 24 dernières heures (marché calme ou agité) ;
  - `hour_sin / hour_cos` : l'heure de la journée encodée sur un cercle. Avec 23 h et 0 h codées comme 23 et 0, le réseau les croirait éloignées ; sur le cercle, elles sont voisines.
  - Toutes sont **causales** : elles n'utilisent que le passé (pas de *look-ahead*). 168 h = les 7 jours de warm-up déjà téléchargés, donc aucune ligne perdue.
- **Lecture des résultats**
  - **R5a** : sans short ni levier, il reste à 84 % en cash et perd 5.3 %. Le gain de R4 venait de ses phases à ×2 : retirer le levier retire la seule exposition qui rapportait sur cette val.
  - **R5c et R5b** : train +1 184 % et +3 893 %, val −9.9 % et −12.0 %. Les écarts de Q deviennent 6 à 25 fois plus grands que pour R4 : le réseau est très « sûr de lui », mais sur des motifs du train qui ne se répètent pas.
  - **R5b vs R5c** : un critère dit pire (−12.0 contre −9.9), l'autre dit mieux (LOO −5.9 contre −10.8). Différence dans le bruit, donc aucune preuve que les features aident.
- **Pourquoi plus d'information fait sur-apprendre** (compromis biais / variance) :
  - plus l'état est riche, plus le réseau peut distinguer de situations, et donc associer chaque situation du train à son résultat exact ;
  - si le vrai lien entre état et rendement futur est très faible (rapport 70), ce que le réseau apprend en plus est surtout du bruit.
- **Facteur confondant** : la val est plus calme que le train (volatilité 24 h moyenne à −0.5σ du train). C'est un **changement de distribution**. Comme le z-score est calculé sur le train, la val est décalée dans l'espace normalisé. Ça peut pénaliser R5b et R5c en plus du sur-apprentissage.

**Si on te demande**
- *Pourquoi ne pas avoir ajouté de régularisation (dropout, réseau plus petit) ?* Faute de temps avant le rendu (D21). C'est la suite logique, listée en slide 9.
- *Pourquoi pas de tour combinant R5a et R5b ?* Même raison. Et aucun des deux ne passait seul.

---

## Slide 8 · Performance finale (A5)

**L'idée** : présenter le résultat sur le test honnêtement, avec la comparaison demandée (baseline) et l'incertitude mesurée.

**Concepts**
- **Une seule ouverture** (D22) : R4 a été soumis tel qu'adopté par la règle, sans aucun changement après avoir vu le test.
- **Excess return** = rendement de l'agent − rendement du marché (Buy & Hold). R4 : 11.0 − 21.1 = −10.2 %.
- **Deux façons de lire B1**
  - B1 tel qu'utilisé en val : moyenne des seeds isolées, +2.0 % (+7.4 / +16.1 / −17.6) ;
  - B1 en ensemble de 3 seeds, pour une comparaison à méthode égale avec R4 : +13.7 %.
  - On montre les deux, pour ne pas choisir la comparaison qui nous arrange.
- **Ce que montre la courbe** :
  - R4 est en cash du 17 au 21 août, alors que le BTC monte d'environ 20 % : la majorité de la hausse du mois est ratée ;
  - ensuite, il alterne cash et ×2, et rattrape une partie.
  - C'est cohérent avec ce qu'il a appris en val (période baissière) : beaucoup de cash, du levier par moments.
- **Pourquoi l'écart n'est pas significatif** : en retirant une seed, R4 va de +0.5 % à +20.8 % sur ce mois, soit 20 points d'étendue. C'est l'ordre de grandeur mesuré en val (19 points) **avant** d'ouvrir le test. Un écart de quelques points avec B1 est bien plus petit que cette marge.

**Si on te demande**
- *Votre agent est donc inutile ?* Il bat Flat (la barre fixée en val), Random et la baseline seed par seed. Mais il ne bat pas le marché, et on ne peut pas affirmer qu'il bat la baseline. Le résultat principal du projet est la méthode qui permet de le dire avec certitude.
- *Pourquoi pas soumettre B1 en ensemble, puisqu'il fait mieux ?* Ce serait choisir sur le test : exactement le biais que tout le protocole évite.

---

## Slide 9 · Conclusion

**L'idée** : relier les observations à la donnée, reconnaître les limites, proposer une suite cohérente avec les résultats.

**Concepts**
- **Q presque égales = reflet de la donnée** : si le rendement futur moyen ne dépend presque pas de l'état, la vraie valeur des 5 actions est presque la même. Le réseau a raison de ne pas les distinguer. Ce n'est pas un bug du code.
- **Limites**
  - *Variance entre seeds* : le résultat dépend fortement de l'initialisation ;
  - *Val utilisée ≈ 15 fois* : elle est devenue optimiste (biais de sélection) ;
  - *Test de 744 h* : quelques grands mouvements (comme le 18-21 août) décident du score.
- **Suite**
  - *Plus de seeds* : réduire la variance de l'ensemble et rendre le LOO plus stable ;
  - *Validation glissante (walk-forward)* : au lieu d'une seule val, on enchaîne plusieurs fenêtres (entraîner jusqu'à t, valider sur le mois suivant, avancer d'un mois, recommencer). On mesure la performance sur plusieurs régimes, ce qui aurait détecté tout de suite le biais short de PPO ;
  - *Régulariser avant d'enrichir l'état* : dropout, réseau plus petit, weight decay, pour pouvoir ajouter des features sans que le réseau les utilise pour mémoriser.

---

## Glossaire express

| Terme | En une ligne |
|---|---|
| Drift | Rendement moyen par heure (la tendance). |
| Volatilité σ | Écart-type du rendement par heure (le bruit). |
| Épisode | Un passage complet de l'agent sur une série de prix. |
| Batch | Les 64 transitions tirées du replay buffer pour une mise à jour du réseau. |
| Train / val / test | Apprendre / comparer et choisir / mesurer une seule fois. |
| Biais de sélection | Garder le meilleur de N essais bruités donne un score optimiste. |
| Sur-apprentissage | Le modèle apprend le bruit du train : très bon en train, mauvais ailleurs. |
| Turnover | Somme des changements de position, donc le volume échangé, donc les frais. |
| Ensemble | Moyenne des Q de plusieurs seeds, puis argmax. |
| LOO | Refaire l'ensemble en retirant une seed à chaque fois, pour mesurer sa stabilité. |
| Pré-enregistrement | Écrire la règle de décision avant de voir le résultat. |
| Excess return | Rendement de l'agent − rendement du marché. |
| Changement de distribution | Les données de val ou de test ne ressemblent pas à celles du train. |
