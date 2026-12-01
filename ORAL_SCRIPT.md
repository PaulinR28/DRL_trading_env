# Script de l'oral (7 min)

Environ 1 100 mots : 7 min à débit d'oral fluide (≈ 160 mots/min). Marge jusqu'à 10 min.
`[→]` = passage à la slide suivante. **Gras** = mots sur lesquels appuyer. ⟨ ⟩ = phrase coupable si tu dépasses 7 min en répétition (≈ 30 s au total).

---

## 1 · Titre (0:25)

Bonjour. Ce projet consiste à entraîner un agent de deep reinforcement learning à trader le Bitcoin.
Chaque heure, l'agent choisit une position parmi cinq : **short**, **cash**, une demi-position, une position pleine, ou un **levier ×2**.
Sa reward est le log-rendement du portefeuille : maximiser la somme des rewards revient donc à maximiser le **rendement total, frais compris**.
L'évaluation se fait sur un mois fixe, du 17 août au 17 septembre 2026.

Avant de choisir un algorithme, il fallait comprendre la donnée et fixer une barre à battre. `[→]`

## 2 · Donnée, baselines, protocole (0:45)

Premier constat : la tendance moyenne est d'environ −0,007 % par heure, alors que le bruit est de 0,47 %.
Le bruit est **70 fois plus grand** que le signal. ⟨À l'échelle de l'heure, le prix ressemble presque à une marche aléatoire.⟩

Ensuite, trois baselines sans apprentissage fixent la barre. Un agent aléatoire perd 18 %, surtout à cause des frais.
Buy and Hold perd 4 % sur notre période de validation, qui est baissière.
Et rester en cash fait zéro : **c'est ça qu'il faut battre**.

Enfin le protocole : je découpe une période de **validation** dans les données d'entraînement.
Toutes les comparaisons se font dessus, et le **test n'est ouvert qu'une seule fois**, à la fin.

Avec cinq actions discrètes et une seule série historique, quel algorithme choisir ? `[→]`

## 3 · Choix de l'algorithme (0:45)

Les actions sont discrètes, donc la famille **DQN** est naturelle : le réseau estime une Q-value par action, et on prend la plus grande.
Surtout, DQN est **off-policy** : son replay buffer réutilise plusieurs fois les transitions, ce qui compte quand on n'a qu'une seule série historique.

J'ai prévu **Double DQN** dès le départ. Avec un signal aussi bruité, le max dans la cible **surestime** les Q-values.
Double DQN découple les rôles : le réseau online choisit l'action, le réseau target l'évalue.

**PPO** sert de comparaison policy-based.
⟨J'ai écarté le tabulaire, car les états sont continus, et REINFORCE, dont la variance serait énorme sur des épisodes de 7 000 pas.⟩

Voici ce que donne la baseline DQN, et pourquoi le premier chiffre était trompeur. `[→]`

## 4 · Résultats initiaux → idées d'optimisation (1:10)

Premier piège : le meilleur checkpoint sur la validation fait **+21 %**, mais le dernier fait **−4 %**.
D'un épisode à l'autre, le score de validation varie d'environ 15 points. Prendre le meilleur de 100 épisodes, c'est **sélectionner un tirage chanceux**.
J'ai donc abandonné ce critère : je compare la moyenne des 10 derniers épisodes.

Deuxième constat : l'agent n'a presque rien appris. Ses cinq Q-values ne diffèrent que de **0,0002**.
C'est le bruit d'approximation qui choisit l'action.

Troisième constat : les Q-values sont **surestimées**, +0,04 alors qu'une valeur réaliste serait proche de −0,007.

Chaque symptôme appelle un levier, résumé dans ce tableau : Double DQN contre la surestimation, la normalisation, une pénalité de turnover contre les frais, plus de données, et une reward amplifiée pour les écarts de Q minuscules.

Règle : **une variable à la fois**, plusieurs seeds, et toujours sur la validation.

Voici ce qui a marché, et surtout ce qui n'a pas marché. `[→]`

## 5 · Expériences, tours 1 à 3 (0:55)

Double DQN fait ce qu'on attendait : les Q-values sont **divisées par 10**, et le score passe de −9 à −4 %.

La normalisation est un **échec instructif** : +102 000 % sur le train, −12 % en validation. Le réseau mémorise le bruit d'une seule année, heure par heure.

PPO est le seul à passer au-dessus de zéro, +1,2 %. Mais en le testant sur des fenêtres passées, je vois qu'il a surtout appris à être **short** :
ça marche sur une validation baissière, ⟨et il perd dans toutes les périodes haussières⟩.

La pénalité de turnover stabilise Double DQN.
Et étendre l'entraînement à 2022 apporte quatre ans et demi de données et plusieurs régimes de marché : c'est le meilleur DQN, à −1,5 %.

Conclusion de ces trois tours : ce qui a le plus aidé, **c'est la donnée, pas l'algorithme**.

Et puis on a cru tenir un +13,7 %. `[→]`

## 6 · Ensemble et rigueur (0:50)

En combinant trois seeds dans un ensemble, c'est-à-dire en moyennant leurs Q-values, j'obtenais **+13,7 %** en validation.
Mais j'avais fixé une règle **avant de regarder** : cinq seeds. Avec cinq, on tombe à **−2,8 %**.
Chaque seed est une politique presque constante, et le score dépendait uniquement de celles qu'on choisissait.
Sans cette règle écrite à l'avance, j'aurais soumis un résultat dû au hasard.

J'ai alors attaqué la cause : des Q-values presque égales. En multipliant la reward par 100, **R4 atteint +5,3 %**, adopté selon une règle écrite avant les résultats.
Mais en retirant une seed à la fois, le score va de −9 à +10 % : le gain est réel, mais **fragile**.

R4 tient, mais il ne voit que la bougie courante. Deux dernières pistes. `[→]`

## 7 · Tour 5 (0:50)

Dernier tour, deux questions.

**Moins de risque** d'abord : R5a retire le short et le levier. Il reste surtout en cash et perd quand même 5 % : le gain de R4 venait justement de ses phases à ×2.

**Plus d'information** ensuite : R5c normalise les features, et R5b ajoute en plus du contexte : rendements sur 6, 24 et 168 heures, volatilité, heure de la journée.
Résultat : sur le train, **+1 200 % et +3 900 %**. En validation, −10 et −12 %.
Les écarts de Q deviennent bien plus grands, mais c'est de la **mémorisation**, pas du signal.

Aucun run ne passe la règle : **R4 reste l'agent final**. Plus d'information, ici, c'est plus de sur-apprentissage.

Une seule ouverture du test, avec l'agent retenu par la règle. `[→]`

## 8 · Performance finale (0:40)

Le mois de test est très haussier : le marché fait **+21 %**.
R4 gagne **+11 %**, avec seulement 9 trades.
Il bat le cash et la baseline DQN prise seed par seed, à +2 %, mais pas le marché, ⟨ni un ensemble de la baseline à +14 %⟩.

La courbe montre pourquoi : il était **en cash pendant la grosse hausse** du 18 au 21 août, puis a rattrapé une partie avec le levier.

Surtout, en retirant une seed, R4 varie de +0,5 à +21 % sur ce même mois. C'est l'incertitude déjà mesurée en validation : **l'écart avec la baseline n'est pas significatif**.

Ce que ça nous apprend. `[→]`

## 9 · Conclusion (0:30)

Les Q-values presque égales n'étaient pas un bug : elles reflètent une donnée où la tendance horaire est 70 fois plus petite que le bruit.
Ce qui a le plus aidé, c'est la donnée, et ce qui m'a protégé, ce sont les **règles fixées à l'avance**.

Limites : la variance entre seeds, une validation utilisée une quinzaine de fois, et un test d'un seul mois.
Pour aller plus loin : plus de seeds, une validation glissante, et régulariser avant d'enrichir l'état.

Le vrai défi n'était pas de trouver un bon score, mais de **distinguer un vrai gain du hasard**. Merci.
