# Journal des décisions

Chaque décision : **quoi**, **alternatives écartées**, **justification / preuve**. Sert d'argumentaire pour l'oral et les slides.
Les résultats chiffrés des expériences sont dans [EXPERIMENTS.md](EXPERIMENTS.md).

---

## Setup & méthodologie

### D01 · Code en modules + scripts CLI (2026-11-29)
- **Choix** : `src/rl_trading/` (data, env, agents, train, evaluate) + `scripts/` + `configs/*.json` + `runs/`.
- **Écarté** : notebooks seuls (format des TDs).
- **Pourquoi** : une expérience = un fichier de config versionné → reproductible et comparable ; pas de code dupliqué entre expériences.

### D02 · Python 3.12 géré par uv, versions figées (2026-11-29)
- **Choix** : environnement recréé en 3.12 (l'ancien était en 3.15), versions exactes du sujet + `torch==2.15.0`, figées dans `uv.lock`.
- **Pourquoi** : le sujet impose Python 3.12 et des versions précises ; même environnement que celui vérifié par l'enseignant.

### D03 · Split de validation pris dans l'année de training (2026-11-29)
- **Choix** : train = 2025-08-17 → 2026-06-17 (7 296 h) · **val = 2026-06-17 → 2026-08-17 (1 464 h)** · éval = 2026-08-17 → 2026-09-17 (744 h, fixe).
- **Écarté** : comparer les expériences directement sur la période d'éval.
- **Pourquoi** : choisir une config sur le test biaise son score à la hausse (biais de sélection). Avec 20 configs testées sur 744 h, l'une d'elles brillera par hasard. Le test est ouvert **une seule fois**, à la fin.
- **Option ouverte** : ré-entraînement final sur train + val (`train_full`), à décider au J6.

### D04 · Exposition accidentelle au test, transparence (2026-11-29)
- **Fait** : `inspect_data.py` a affiché une fois le rendement du BTC sur la période d'éval (corrigé : la valeur est maintenant masquée).
- **Impact** : aucun modèle entraîné ni sélectionné dessus. Risque de biais humain → **toute décision doit être justifiée par le train ou la val uniquement**.

### D05 · Pipeline de données et features identiques au notebook pour la baseline (2026-11-29)
- **Choix** : téléchargement, validation et 5 features du notebook inchangés.
- **Pourquoi** : la baseline doit refléter le point de départ du sujet ; toute modification des features est une expérience mesurée.
- **Constats sur le train** : échelles hétérogènes (`feature_close` ≈ 0 ± 0.005, `feature_open/high/low` ≈ 1 ± 0.004, `volume` 0.18 ± 0.16, positions dans [−1, 2]) ; `feature_open` ≈ 1/(1 + `feature_close`) (corrélation −1.00, feature redondante) ; dérive horaire ≈ −7e-5, 70× plus petite que le bruit (σ ≈ 0.47 %).

### D06 · Baselines triviales comme seuil (2026-11-29)
- **Choix** : Random, Buy & Hold, Flat, évaluées sur la val avec `evaluate_agent`.
- **Résultat** : Random −18.2 % (≈ 16.5 % rien qu'en frais), B&H −4.27 %, **Flat −0.01 % = barre à battre**.
- **Pourquoi** : sans référence, « +5 % » ne veut rien dire ; un agent qui perd de l'argent n'a rien appris d'utile.

### D07 · Comportement de TradingEnv vérifié dans le code source (v0.3.5) (2026-11-29)
- `initial_position='random'` est tiré via `np.random` global → c'est `np.random.seed`, pas `env.reset(seed)`, qui contrôle la reproductibilité.
- `terminated` = faillite ; `truncated` = fin des données. Trades exécutés au close courant, donc pas de look-ahead.
- L'import de la librairie transforme les warnings en erreurs.

---

## Agent

### D08 · Positions du notebook pour la baseline (Choix 1, 2026-11-29)
- **Choix** : `POSITIONS = [-1, 0, 0.5, 1, 2]`.
- **Écarté** : restreindre dès la baseline (sans short ni levier).
- **Pourquoi** : la baseline = configuration de départ du sujet ; restreindre les positions devient une expérience du J5, à justifier par le comportement observé sur la val.

### D09 · DQN en baseline, DDQN en optimisation, PPO en second algo (Choix 2, 2026-11-29)
- **Pourquoi la famille DQN** : états continus (7 dimensions) → le tabulaire est exclu ; actions discrètes (5) → `argmax` sur 5 Q-values ; *off-policy* → le replay buffer réutilise les transitions d'une **série historique unique**.
- **Pourquoi DDQN ensuite** : sur un signal aussi bruité, le `max` de la cible DQN surestime les Q-values ; DDQN découple la sélection (réseau online) de l'évaluation (réseau target). C'est une comparaison algorithmique motivée par un symptôme mesurable (`q_mean` loggé).
- **Pourquoi PPO en plus** : comparer une approche *policy-based* (politique stochastique, clipping, entropie) à l'approche *value-based*.
- **Écartés** : Q-learning tabulaire (états continus) ; REINFORCE (Monte Carlo sur environ 7 300 pas → variance énorme) ; IQL/CQL (offline, alors qu'on dispose d'un simulateur) ; RLHF (hors sujet).

### D10 · Implémentation fidèle au TD3, avec une isolation de la cible (2026-11-29)
- **Choix** : mêmes classes et méthodes que le TD3 ; le calcul de la cible est isolé dans `compute_target`, et `DoubleDQNAgent` ne redéfinit que cette méthode.
- **Pourquoi** : la différence DQN/DDQN tient en 5 lignes, ce qui la rend lisible sur une slide.
- Transitions stockées avec `done=terminated` : seule la faillite est un vrai terminal ; la fin des données est une troncature artificielle, donc on continue de bootstrapper.

### D11 · Hyperparamètres de la baseline DQN (2026-11-29)
- **Valeurs du TD3 conservées** : `lr=1e-4`, `gamma=0.99`, `batch_size=64`, `target_update_freq=250`, `replay_buffer_size=50 000`, `hidden_size=64`, `epsilon 1.0 → 0.01`.
- **Adaptés à la longueur d'épisode** (7 296 pas contre environ 200 dans CartPole) :
  - `episodes=100` (environ 730 000 pas, ≈ 5 min par seed) ;
  - `epsilon_decay=0.95` par épisode (epsilon vaut 0.08 à l'épisode 50, atteint 0.01 vers l'épisode 90). Avec 0.99, epsilon vaudrait encore 0.37 à l'épisode 100.
- **Leviers notés pour plus tard** : `gamma` (horizon 100 h contre 10 h avec 0.9), decay d'epsilon par pas.

### D12 · Protocole d'entraînement et de sélection (2026-11-29)
- 3 seeds par config (0, 1, 2), un processus par seed, CPU (petit MLP : le transfert vers MPS coûterait plus qu'il ne rapporte).
- Validation greedy après chaque épisode ; sauvegarde de `model_best.pth` (meilleur score sur la val) et `model_last.pth`.
- ⚠️ La val est très bruitée d'un épisode à l'autre (+7.7 % puis −14.1 % sur le test de timing) : le « meilleur checkpoint » est lui-même exposé au biais de sélection, à interpréter avec prudence.

---

## Analyse & optimisation

### D13 · Critère de comparaison : moyenne de la val sur les 10 derniers épisodes (2026-11-29)
- **Choix** : métrique principale = rendement greedy sur la val, moyenné sur les 10 derniers épisodes d'entraînement puis sur les 3 seeds. On rapporte aussi `model_last` (10 épisodes `evaluate_agent`). `model_best` n'est plus mis en avant.
- **Preuve** : baseline DQN → `model_best` +21.1 % contre `model_last` −3.95 % et val-last-10 −9.3 %. La val par épisode a un écart-type d'environ 14.6 % : le maximum de 100 tirages bruités tombe vers moyenne + 2.5σ ≈ +27 %, ce qui correspond aux +35 / +17 / +15 % observés. `model_best` est donc essentiellement du bruit sélectionné.
- **Écarté** : sélectionner le checkpoint de meilleur score sur la val (biais de sélection, même raisonnement que pour le test).

### D14 · Premier lot d'expériences J5 : E1 DDQN, E2 normalisation, E3 γ = 0.9, P0 PPO (Choix 3, 2026-11-29)
Chaque expérience modifie **une seule variable** par rapport à la baseline DQN (B1). Les gagnants seront combinés ensuite.

| Exp. | Changement | Symptôme ciblé (diagnostic B1) |
|---|---|---|
| E1 | `DoubleDQNAgent` | Q moyen de +0.04 à +0.15 alors que l'ordre de grandeur réaliste est ≈ −0.007 → surestimation due au `max` |
| E2 | z-score (moyenne et écart-type ajustés sur le train seul) + retrait de `feature_open` | écart entre actions ≈ 0.0002 ; signal noyé à la 3e décimale ; feature redondante (corr −1) |
| E3 | γ = 0.99 → 0.9 (horizon 100 h → 10 h) | les actions n'agissent pas sur le marché ; une échelle de Q plus petite limite l'accumulation de la surestimation |
| P0 | PPO, hyperparamètres du TD6 (lr 3e-4, clip 0.2, GAE λ 0.95, entropy 0.01, 10 epochs, rollout 2048, hidden 128), 100 épisodes | second algorithme (*policy-based*), imposé |

- **Reportés si le temps le permet** : reward ×100, features enrichies (multi-horizons, volatilité, heure), positions restreintes, mises à jour plus douces (lr plus faible, Huber, soft target).

### D15 · Conclusions du tour 1 (2026-11-29)
- **DDQN retenu** pour la suite de la famille DQN : il corrige le symptôme ciblé (Q moyen ÷10, 0.043 → 0.0043) et améliore le critère principal (−9.3 % → −3.8 %).
- **Normalisation seule rejetée** (E2) : sur-apprentissage massif (rendement train ≈ +102 000 %, val −12 %). Elle reste un levier si elle est accompagnée d'une régularisation (→ R2c). Échec présenté comme tel à l'oral.
- **γ = 0.9** : effet faible (−6.2 %, dans le bruit), testé en combinaison avec DDQN (→ R2a).
- **PPO** : meilleur agent du tour 1 (+1.2 %, seul au-dessus de Flat, environ 130 trades/épisode, ≈ 2 % de frais).
- **Pas de PER pour l'instant** : buffer uniforme du TD3. Le PER (Session 2) priorise les grosses erreurs TD ; ici, elles sont surtout dues aux grands mouvements de prix imprévisibles (le bruit). Il risque donc d'amplifier le bruit plutôt que le signal. Candidat d'expérience pour un tour 3 si le temps le permet.

### D16 · Tour 2 : combinaisons et régularisation (Choix 4, 2026-11-29)
| Run | Changement (référence) | Hypothèse |
|---|---|---|
| R2a | DDQN + γ = 0.9 (vs E1) | les gains de DDQN et de γ = 0.9 s'additionnent |
| R2b | DDQN + pénalité de turnover λ = 0.0005 (vs E1) | DDQN perd environ 12 % en frais à cause des bascules de politique → la pénalité stabilise la politique |
| R2c | DQN normalisé + pénalité λ = 0.0005 (vs E2) | la pénalité régularise : mémoriser le train exige de trader heure par heure |
| R2d | PPO + normalisation (vs P0) | PPO (stochastique, clippé) exploite les features normalisées sans sur-apprendre |
- **λ = 0.0005** = 5× les frais réels (0.0001 par unité de position échangée) : dissuade les allers-retours sans interdire de trader. La pénalité ne s'applique qu'à la reward d'**entraînement** ; la val et l'éval gardent la reward par défaut.

### D17 · Conclusions du tour 2 (2026-11-30)
- **Rejetés** : DDQN + γ = 0.9 (pas d'additivité) ; pénalité de turnover comme régularisation du modèle normalisé (sur-apprentissage aggravé) ; normalisation pour PPO (sur-apprentissage).
- **Retenu avec réserve** : pénalité de turnover sur DDQN (R2b), qui stabilise le checkpoint final sans améliorer le critère.
- **Diagnostic consolidé** : normaliser rend le signal exploitable, mais avec 1 an de données et un seul régime (baissier), les deux algorithmes mémorisent le bruit du train. Le facteur limitant est la **quantité et la diversité des données**, d'où la proposition d'étendre la plage d'entraînement.
- **Contrainte de calcul** : machine à 8 Go de RAM, donc une seule config (3 seeds) à la fois.

### D18 · Tour 3 : étendre la plage d'entraînement (Choix 5, 2026-11-30)
- **Choix** : train depuis **2022-01-01** (39 072 h au lieu de 7 296 h ; régimes 2022 −65 %, 2023 +156 %, 2024 +120 %, puis la baisse 2025-26). Val et éval strictement inchangées (vérifié).
- **Budget de calcul identique** : sous-épisodes aléatoires de 7 296 pas (`max_episode_duration`), 100 épisodes, même planning d'epsilon. Seule la plage de données change.
- **Données** : 1 heure manquante (2023-03-24 13:00, maintenance Binance), remplacée par une bougie plate. Le remplissage est limité aux heures d'entraînement : un trou en val/éval lèverait toujours une erreur.
- **Écarté** : début 2023-04-01 (pas d'heure à combler, mais sans le régime baissier 2022).
- **Runs** : R3a PPO + données étendues (vs P0) ; R3b R3a + normalisation (vs R3a) ; R3c DDQN + turnover + données étendues (vs R2b).
- **Reporté** : DDQN + PER (pronostic négatif motivé), si le temps le permet.
- **Justification** : le sur-apprentissage (E2, R2c, R2d) et le biais de régime (train −44 %) désignent les données comme facteur limitant. L'extension est autorisée par le sujet (« you can modify the training range ») et se justifie sans regarder le test.

### D19 · Agent final : ensemble de 5 seeds DDQN + turnover + données 2022+ (Choix 6, 2026-11-30)
- **Choix** : config R3c (`DoubleDQNAgent`, hyperparamètres TD3 adaptés, pénalité de turnover λ = 5e-4 sur la reward d'entraînement, train 2022-01-01 → 2026-06-17 en sous-épisodes de 7 296 pas), **`model_last` des seeds 0 à 4, agrégées par moyenne des Q-values puis argmax** (`EnsembleAgent`).
- **Preuves (val uniquement)** :
  - ensemble 3 seeds : +13.72 % ± 0.33 % (10 épisodes) contre −4.27 % pour Buy&Hold et ≈ 0 % pour Flat ;
  - comportement interprétable : flat 99 % du temps, levier ×2 pendant 1 h après une chute horaire forte (retour à la moyenne) ;
  - signal présent sur le train (67 chutes < −3 % : +0.144 % l'heure suivante, 60 % de hausses) ;
  - risque faible (drawdown −0.2 %), sans pari sur un régime de marché.
- **Écartés** :
  - P0 PPO : son +1.24 % s'explique par l'accord entre son biais short et une val baissière ; il perd dans toutes les fenêtres haussières passées.
  - Seeds isolées : instables (−11 % à +2 %).
- **Pas de ré-entraînement sur train + val** : +4 % de données seulement, au prix de la seule vérification du comportement final.
- **5 seeds au lieu de 3** : décidé *a priori* (plus de membres → vote moins variable), pas sélectionné en comparant les scores de val. Les seeds 3 et 4 sont entraînées avec la même config.
- **Limite assumée** : le gain de val repose sur 1 à 3 événements de chute forte → estimation fragile, à dire à l'oral.
- **Transparence** : ce choix ne s'appuie pas sur la connaissance accidentelle du régime de l'éval (D04). Un agent flat 99 % du temps ne peut pas profiter d'une tendance du marché.

### D20 · Tour 4 : reward ×100, ciblant la cause racine (Choix 6 bis, 2026-11-30)
- **Déclencheur** : le contrôle de D19 à 5 seeds donne −2.84 % ± 0.57 % sur la val (contre +13.72 % à 3 seeds). Ses membres sont des politiques quasi constantes, toutes différentes, et l'écart-type des Q entre actions vaut 0.00016 à 0.00035. Le +13.7 % était un **artefact de composition**. Le symptôme de B1 (Q quasi indifférents → l'argmax est décidé par le bruit) n'a jamais été traité.
- **Choix** : R4 = config R3c avec `reward.scale = 100`, une seule variable modifiée. La pénalité de turnover est multipliée elle aussi : son poids relatif est inchangé. Le `lr` n'est pas modifié, car Adam normalise l'amplitude des gradients. Il s'agit du levier E4, proposé dès le tour 1 et jamais testé.
- **Mécanisme attendu** : les écarts réels entre actions deviennent grands devant l'erreur d'approximation du réseau, donc l'argmax reflète le signal plutôt que le bruit.
- **Règle d'adoption fixée AVANT les résultats** : ensemble de 5 seeds (`model_last`, moyenne des Q). R4 est adopté **si et seulement si** :
  1. son score de val sur 10 épisodes est strictement meilleur que −2.84 % ;
  2. la majorité des seeds (≥ 3 sur 5) n'est **pas** une politique constante (aucune position > 90 % du temps en val).
  Sinon, on soumet D19 tel quel.
- **Écarté** : basculer sur P0 PPO (dépendance au régime, voir D19) ; choisir une autre règle d'agrégation au vu de la val (ce serait de la sélection sur la val).
- **Résultat (val)** : ensemble R4 à **+5.30 % ± 0.30 %** contre −2.64 % pour R3c avec le même script (seuil le plus strict retenu), et 4 seeds non constantes sur 5. **La règle est satisfaite, R4 devient l'agent final** : `model_last` des seeds 0 à 4, moyenne des Q.
- **Réserves documentées** :
  - les ensembles leave-one-out à 4 seeds vont de −9.4 % à +9.7 % (moyenne −0.7 %, contre −5.7 % pour R3c) ;
  - l'écart relatif des Q est inchangé (les Q sont multipliés par environ 100, comme la reward).
  - Gain réel mais fragile, voir EXPERIMENTS.md, tour 4.

### D21 · Tour 5 : positions restreintes et features enrichies (Choix 7, 2026-12-01)
- **Base** : R4 (agent adopté). Chaque run change une seule chose par rapport à R4. 5 seeds, même script de contrôle.
- **R5a** : positions `[0, 0.5, 1]`, sans short ni levier, qui amplifient les pertes. Écarté : `[0, 1]` (aucune nuance), `[-1, 0, 1]` (risque de reproduire le biais short de P0).
- **R5b** : features enrichies **et** z-score ajusté sur le train. Les features causales ajoutées :
  - `ret_6h/24h/168h` : rendements log multi-horizons (momentum ou retour à la moyenne) ;
  - `vol_24h` : volatilité réalisée sur 24 h (régime de marché) ;
  - `hour_sin/cos` : heure du jour (saisonnalité intrajournalière).
  L'observation passe de 7 à 13 dimensions. **Motivation** : les features du notebook ne décrivent que la bougie courante. Le manque d'information dans l'état est la cause racine probable des écarts de Q minuscules.
- **R5c (témoin)** : z-score seul, sans nouvelles features. Les échelles hétérogènes (≈ 0.005 contre ≈ 1) imposent de normaliser les nouvelles features ; R5c permet de séparer l'effet des features (R5b vs R5c) de celui de la normalisation (R5c vs R4). La normalisation n'a jamais été testée sur DDQN avec les données 2022+ (rejetée sur 1 an à cause du sur-apprentissage, D15).
- **Constat avant entraînement** : la val est plus calme que le train (`vol_24h` moyenne à −0.5σ, écarts-types des features normalisées ≈ 0.7). C'est un changement de distribution entre train et val.
- **Règle d'adoption fixée AVANT les résultats**, avec le même script que pour D20 :
  1. l'ensemble de 5 seeds dépasse **+5.30 %** en val (10 épisodes) ;
  2. **et** la moyenne des 5 ensembles leave-one-out à 4 seeds dépasse celle de R4 (**−0.7 %**).
  Si plusieurs runs passent, on garde la meilleure moyenne leave-one-out. Si aucun ne passe, R4 reste l'agent final.
- **Pas de tour de combinaison** (R5a + R5b) : faute de temps avant le rendu.
- **Résultat (val)** :
  - R5a −5.28 %, moyenne LOO −5.75 % ;
  - R5c −9.86 %, moyenne LOO −10.82 % ;
  - R5b −12.04 %, moyenne LOO −5.94 %.
  **Aucun run ne passe les deux seuils : R4 reste l'agent final**, comme prévu par la règle.
- **Lecture** : R5c et R5b sur-apprennent fortement (train +1 184 % et +3 893 % contre +41 % pour R4). Le levier de R4 était utile sur cette val (R5a). Détails dans EXPERIMENTS.md, tour 5.

### D22 · J6 : ouverture unique du test (2026-12-01)
- **Feu vert** de Paulin, après D21. Agent soumis : R4, sans aucun changement après l'ouverture.
- **Résultat** : +11.0 % ± 2.0 % (excess −10.2 %) dans un mois à +21 %. B1 : +2.0 % en moyenne des seeds, +13.7 % en ensemble.
- **Reporting** dans un fichier séparé (`eval/reporting/`) pour ne pas toucher au livrable. Aucune décision n'en découle : le test ne sert plus à rien choisir.

### D23 · Argument « donnée » de l'oral : prévisibilité plutôt que drift/σ (2026-12-03)
- **Constat** (remarque de Paulin) : « drift 70× plus petit que le bruit » compare la moyenne inconditionnelle à l'écart-type. Ça dit seulement qu'acheter et garder ne rapporte rien à l'heure. L'agent, lui, vise les mouvements heure par heure, qui sont grands : l'argument ne dit rien sur sa capacité à les exploiter. De plus, −0.007 %/h ne vaut que pour le train d'un an (+0.0009 %/h sur la plage 2022+ de R4).
- **Choix** : mesurer ce qui compte pour l'agent, la prévisibilité du prochain rendement à partir de l'état (R² et taux de bon signe d'un modèle linéaire ajusté sur le train, testé sur la val). Résultat : R² val 0.6 %, bon signe 50.2 %.
- **Alternatives** : garder le 70× (attaquable par le jury) ; tester un modèle non linéaire (plus long, et un réseau qui sur-apprend est déjà ce que montrent R5b/R5c).
- **Portée** : reformulation de l'explication uniquement. Aucune expérience, règle de sélection ni résultat ne change. La Q réaliste devient « ≤ 0 » (aucun gain prévisible ; cash = 0, long ≈ −0.008 sur le train de B1) au lieu de « ≈ −0.007 » : la conclusion de surestimation (+0.04) est inchangée.
