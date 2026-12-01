# Plan de l'oral : 9 slides, script de 7 min (10 min max)

Deck (9 slides) : https://claude.ai/artifact/ANPQoX7M5paMTRXTxj5eju (privé). Slides 7 et 8 = squelettes, champs `[__]` à remplir.

**Fil rouge** : *« Avec un signal très bruité, le vrai défi n'est pas de trouver un bon score, c'est de distinguer un vrai gain du hasard. »*

Attendus du sujet : **A1** choix de l'algo · **A2** résultats initiaux · **A3** idées d'optimisation et justification · **A4** expériences · **A5** performance vs baseline.

| # | Slide | Attendu | Durée | Dépend des runs |
|---|---|---|---|---|
| 1 | Titre + problème | — | 0:25 | non |
| 2 | Donnée, baselines, protocole train/val/test | contexte | 0:45 | non |
| 3 | Choix de l'algorithme (DQN → DDQN, PPO) | A1 | 0:45 | non |
| 4 | Résultats initiaux → idées d'optimisation | A2 + A3 | 1:10 | non |
| 5 | Expériences, tours 1 à 3 | A4 | 0:55 | non |
| 6 | Ensemble et rigueur (+13.7 → −2.8 %, R4) | A4 | 0:50 | non |
| 7 | Tour 5 : positions restreintes et features enrichies | A4 | 0:50 | **R5a/b/c** |
| 8 | Performance finale vs baseline (éval) | A5 | 0:40 | **J6** |
| 9 | Conclusions, limites, suite | — | 0:30 | partiellement |

Total ≈ 6 min 50, soit 3 min de marge.

---

## Contenu par slide

### 1 · Titre + problème
- À chaque heure, l'agent choisit une position parmi `[-1, 0, 0.5, 1, 2]`. Reward = log-rendement du portefeuille. Éval sur 17/08 → 17/09/2026, 10 épisodes.
- **Message** : battre le marché après frais.
- → *« Avant de choisir un algorithme, il fallait comprendre la donnée et fixer une barre à battre. »*

### 2 · Donnée, baselines, protocole
- Drift horaire (−0.007 %/h) **70× plus petit** que le bruit (σ ≈ 0.47 %).
- Baselines sur la val : Random −18.2 %, B&H −4.27 %, **Flat ≈ 0 %, la barre à battre**.
- Split train / **val** / test ; test ouvert une seule fois.
- **Notions** : signal / bruit, biais de sélection.
- → *« Avec 5 actions discrètes et une seule série historique, quel algorithme ? »*

### 3 · Choix de l'algorithme (A1)
- **DQN** : actions discrètes ; off-policy, donc le replay buffer réutilise la série unique.
- **DDQN** : corrige la surestimation du `max` (le réseau online choisit l'action, le réseau target l'évalue).
- **PPO** : comparaison *policy-based*.
- Écartés : tabulaire, REINFORCE, offline RL.
- → *« Voici ce que donne la baseline DQN… et pourquoi le premier chiffre était trompeur. »*

### 4 · Résultats initiaux → idées d'optimisation (A2 + A3)
- **Symptômes de B1** :
  - `model_best` +21 % contre `model_last` −4 %, donc du bruit sélectionné ;
  - écart de Q entre actions ≈ 0.0002, donc l'argmax est décidé par le bruit ;
  - Q +0.04 contre une valeur réaliste ≈ −0.007, donc une surestimation.
- **Tableau symptôme → levier** :
  - surestimation → DDQN ;
  - échelles hétérogènes → normalisation ;
  - frais → pénalité de turnover ;
  - un seul régime → données 2022+ ;
  - écarts de Q minuscules → reward ×100 et features enrichies ;
  - risque → positions restreintes.
- **Protocole** : une variable à la fois, 3 à 5 seeds, critère = val sur les 10 derniers épisodes.
- → *« Voici ce qui a marché, et surtout ce qui n'a pas marché. »*

### 5 · Expériences, tours 1 à 3 (A4)
- DDQN −9.3 → −3.8 % (Q ÷10).
- Normalisation : train +102 000 %, val −12 %, donc sur-apprentissage.
- PPO +1.2 %, mais grâce à un biais short qui colle à une val baissière ; il perd dans toutes les fenêtres haussières passées.
- Données 2022+ → R3c −1.5 %.
- **Message** : le facteur limitant, c'est la donnée, pas l'algorithme.
- → *« On a cru tenir un +13.7 %… »*

### 6 · Ensemble et rigueur (A4)
- Ensemble de 3 seeds +13.7 % → règle « 5 seeds » fixée *a priori* → **−2.8 %** : artefact de composition.
- R4 (reward ×100) : +5.3 %, adopté par une règle pré-enregistrée.
- Ensembles leave-one-out à 4 seeds : de −9.4 % à +9.7 %.
- **Message** : la méthode nous a empêchés de soumettre un faux résultat.
- → *« R4 tient, mais il ne voit que la bougie courante : deux dernières pistes. »*

### 7 · Tour 5 (A4), à compléter avec R5a/b/c
- **Question** : faut-il donner plus d'information à l'agent, ou lui faire prendre moins de risque ?
- **Grille de lecture** :
  - R5a vs R4 : apport du short et du levier ;
  - R5c vs R4 : normalisation sur les données 2022+ ;
  - R5b vs R5c : information apportée par les nouvelles features.
- **Règle D21** : ensemble > +5.30 % **et** moyenne leave-one-out > −0.7 %.
- **Selon les résultats** :
  - aucun run ne passe → « même avec du contexte, le signal horaire est trop faible » ;
  - R5b passe → « le manque d'information dans l'état était la cause racine » ;
  - R5a passe → un gain de gestion du risque, pas de prédiction ;
  - R5c passe seul → « avec assez de données, la normalisation ne sur-apprend plus ».
- → *« Une seule ouverture du test, avec l'agent retenu par la règle. »*

### 8 · Performance finale vs baseline (A5), à compléter au J6
- Agent final vs B1 vs B&H vs Flat sur l'éval : rendement, excess return, trades. Capture du Renderer.
- Lecture avec l'incertitude mesurée sur la val (fourchette leave-one-out).
- Il faut aussi évaluer B1 sur le test, dans un CSV séparé : c'est du reporting, pas une sélection.

### 9 · Conclusions, limites, suite
- **Ce qu'on a appris** : écarts de Q minuscules ↔ drift 70× plus petit que le bruit ; la donnée compte plus que l'algorithme ; la méthode (val + règles a priori).
- **Limites** : variance entre seeds ; val utilisée environ 15 fois, donc optimiste ; éval de 744 h.
- **Suite** : features plus riches, plus de seeds, validation glissante (*walk-forward*).
- La conclusion sur la cause racine dépend de R5.

## Ce qu'il faudra mettre à jour après R5 et le J6
- **Slide 6** : si un R5 est adopté, R4 devient une étape intermédiaire.
- **Slide 8** : nom et config de l'agent final, puis les chiffres de l'éval.
- **Slide 9** : la conclusion sur la cause racine.
