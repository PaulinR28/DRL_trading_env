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
