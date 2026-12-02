# Journal d'expériences

Règle : une variable modifiée à la fois, 3 seeds, comparaison sur la **validation** (jamais sur l'éval).

| ID | Hypothèse (symptôme observé) | Changement | Val return (mean ± std) | vs baseline | Décision |
|---|---|---|---|---|---|
| B0 | — | Baselines triviales sur val (seed 0, 10 ép.) | Random −18.2 % ± 8.6 % · B&H −4.27 % · Flat −0.01 % | — | Barre à battre : Flat ≈ 0 % |
| B1 | — | DQN baseline (TD3 hparams, 100 ép., ε-decay 0.95/ép.) | **last : −3.95 % ± 2.69 %** · best : +21.06 % ± 7.39 % (biaisé) | < Flat, ≈ B&H | Baseline de référence = `model_last` |

Décisions argumentées : voir [DECISIONS.md](DECISIONS.md).

## Notes méthodologiques
- **Exposition au test (2026-11-29)** : le rendement BTC de la période d'éval a été affiché une fois par `inspect_data.py` (corrigé, désormais masqué). Aucun modèle n'a été entraîné/sélectionné dessus ; toutes les décisions doivent être justifiées par train/val uniquement.
- Train = marché fortement baissier (−44 %), val ≈ plat (−4.3 %) → risque de politique biaisée short (non-stationnarité).
- `feature_open` ≈ 1/(1+`feature_close`) (corr −1.00) : feature redondante.
- Random : turnover 1 652× → ≈ 16.5 % de frais sur la val, les frais dominent.
- **Prévisibilité du rendement horaire (2026-12-03, `scripts/predictability.py`, train et val seulement)** : les mouvements sont grands (médiane |r| 0.20 % train, 0.16 % val ; 97 % des heures > frais 0.01 %), mais leur sens est quasi imprévisible depuis les 5 features. Modèle linéaire ajusté sur le train : R² 0.13 % (train), **0.60 % (val, hors échantillon)**, bon signe **50.2 %** en val ; autocorrélation lag-1 +0.006 (train) / −0.05 (val). Avec le train 2022+ : R² val 0.71 %, bon signe 51.5 %. Drift : −0.0079 %/h (train 1 an), +0.0009 %/h (train 2022+), −0.0030 %/h (val). Remplace l'argument « drift 70× plus petit que σ » (voir D23).

## B1 · Diagnostic DQN baseline (runs/baseline_dqn/analysis)
- Val par épisode très bruitée : moyenne −9.4 % ± 14.6 % (seed 0) ; meilleurs épisodes = 73, 48, 51 → le `model_best` est un pic chanceux (biais de sélection).
- Politique instable : de 0 à 1 500 trades sur la val d'un épisode à l'autre ; mélange de positions qui change complètement.
- **Écart entre actions minuscule** : sur les états de val, Q des 5 actions diffère de ≈ 0.0002 (médiane best − 2nd), pour un niveau de Q ≈ 0.04 → l'argmax est décidé par le bruit d'approximation.
- **Surestimation** : Q moyen +0.15 → +0.04 alors que l'ordre de grandeur réaliste est ≈ −0.007 (dérive −7e-5/h × horizon 100 h).
- Politiques finales quasi constantes et différentes selon la seed (0.5 à 94 %, 0.5 à 98 %, −1 à 99 %) → aucun signal dépendant de l'état n'a été appris.

## Tour 1 (J5) · une variable à la fois vs B1 — critère : val, moyenne des 10 derniers épisodes, 3 seeds

| run | seeds × ép. | **val last-10 (principal)** | model_last (10 ép.) | model_best (biaisé) | trades/ép. | frais model_last | Q moyen |
|---|---|---|---|---|---|---|---|
| B1 baseline_dqn | 3 × 100 | **−9.30 % ± 4.22 %** | −3.95 % ± 2.69 % | +21.06 % | 354 | ≈ 1.1 % | 0.043 |
| E1 DDQN | 3 × 100 | **−3.84 % ± 2.31 %** | −19.29 % ± 15.46 % | +14.51 % | 333 | ≈ 12.5 % | 0.0043 |
| E2 norm + sans feature_open | 3 × 100 | **−12.23 % ± 3.69 %** | −14.92 % ± 16.48 % | +21.03 % | 887 | ≈ 18.2 % | 0.230 |
| E3 γ = 0.9 | 3 × 100 | **−6.16 % ± 3.16 %** | −6.49 % ± 11.61 % | +28.63 % | 440 | ≈ 8.6 % | 0.0032 |
| P0 PPO (TD6) | 3 × 100 | **+1.24 % ± 2.35 %** | +3.51 % ± 4.48 % | +11.83 % | 131 | ≈ 1.9 % | — |

Lecture :
- **E1 DDQN** : symptôme ciblé corrigé (Q moyen ÷10, 0.043 → 0.0043) ; val-last-10 en hausse de 5.5 pts (t de Welch ≈ 2, n = 3 → indice, pas une preuve). Politique toujours instable : seed 2 `model_last` −41 % (turnover 3 418× → ≈ 34 % de frais).
- **E2 normalisation** : **sur-apprentissage massif**. Rendement train médian ≈ +102 000 % contre val −12 % ; Q monte à 0.23 (il reflète fidèlement les gains *sur le train*). Normaliser rend le signal exploitable… y compris le bruit du train, mémorisé heure par heure (887 trades/épisode). → **Échec instructif** : la normalisation ne se garde pas telle quelle, elle doit être accompagnée d'une régularisation.
- **E3 γ = 0.9** : Q à la bonne échelle, gain faible (+3 pts, dans le bruit).
- **P0 PPO** : seul agent au-dessus de Flat, avec peu de trades et peu de frais ; politiques stables d'un épisode à l'autre. Écart encore dans le bruit (± 2.35).
- Constante des variantes DQN : la part des frais dans les pertes de val est importante (8 à 18 % pour E1, E2, E3).

## Tour 2 (J5) · combinaisons et régularisation — même critère, 3 seeds, configs exécutées une par une

| run | réf. | **val last-10 (principal)** | model_last (10 ép.) | model_best (biaisé) | trades/ép. | train (médiane) |
|---|---|---|---|---|---|---|
| R2a DDQN + γ = 0.9 | E1 (−3.84 %) | **−6.64 % ± 2.89 %** | −0.83 % ± 8.60 % | +14.88 % | 378 | — |
| R2b DDQN + turnover λ = 5e-4 | E1 (−3.84 %) | **−3.46 % ± 2.26 %** | −0.90 % ± 2.03 % | +22.85 % | 362 | — |
| R2c DQN norm + turnover λ = 5e-4 | E2 (−12.23 %) | **−18.82 % ± 1.45 %** | −19.08 % ± 2.06 % | +33.74 % | 839 | ≈ +229 900 % |
| R2d PPO + norm | P0 (+1.24 %) | **−5.89 % ± 2.46 %** | −6.52 % ± 9.17 % | +14.31 % | 747 | ≈ +207 % |

Lecture :
- **R2a** : pas d'additivité ; DDQN corrige déjà la surestimation, γ = 0.9 n'apporte plus rien. Échec.
- **R2b** : critère principal inchangé, mais `model_last` beaucoup plus régulier (écart-type entre seeds de 15.5 % → 2.0 %). Trades sur la val non réduits : λ = 5e-4 reste faible devant le bruit de la reward (≈ 2.4e-3 par pas). Effet stabilisant modeste.
- **R2c** : la pénalité ne régularise pas, le sur-apprentissage est même pire (train +229 900 %). Elle rend la mémorisation plus sélective (trader seulement les heures gagnantes après coup) sans l'empêcher. Échec.
- **R2d** : la normalisation fait aussi sur-apprendre PPO (moins fort que DQN). → Le sur-apprentissage vient des **données** (1 an, un seul régime), pas de l'algorithme.
- Bilan : la famille DQN plafonne autour de −3.5 % ; **PPO (P0) reste le meilleur et le seul au-dessus de Flat**.
- Incident : 12 processus en parallèle (4 configs) ont saturé les 8 Go de RAM (227 s/épisode). Configs relancées une par une.

## Tour 3 (J5) · plage d'entraînement étendue (2022-01-01 → 2026-06-17, sous-épisodes de 7 296 pas)

| run | réf. | **val last-10 (principal)** | model_last (10 ép.) | trades/ép. | part short / levier (val) | train (médiane) |
|---|---|---|---|---|---|---|
| R3a PPO + données étendues | P0 (+1.24 %) | **−8.27 % ± 0.96 %** | −18.30 % ± 7.87 % | 351 | 0.09 / 0.38 (P0 : 0.45 / 0.04) | −32 % |
| R3b R3a + normalisation | R3a | **−8.84 % ± 6.23 %** | −5.47 % ± 15.34 % | 949 | 0.16 / 0.13 | −1 % (R2d : +207 %) |
| R3c DDQN + turnover + données étendues | R2b (−3.46 %) | **−1.54 % ± 2.75 %** | −7.39 % ± 6.63 % | 152 | 0.21 / 0.15 | +11 % |

Lecture :
- **R3a** : PPO perd son biais short (45 % → 9 % du temps) et prend du levier (4 % → 38 %) → sur une val baissière, il perd. Le +1.24 % de P0 venait en partie de l'**accord entre son biais (appris sur un train baissier) et le régime de la val**.
- **R3b** : plus de sur-apprentissage avec la normalisation (train −1 % contre +207 % en R2d) → **confirme que le sur-apprentissage venait du manque de données**. Mais sans gain sur la val.
- **R3c** : meilleur DQN (+1.9 pt vs R2b, dans le bruit), moitié moins de trades.

## Vérifications de robustesse (sans entraînement, sans la période d'éval) — `scripts/robustness.py`
**Fenêtres passées hors échantillon** (2022-2024, jamais vues par les modèles entraînés sur 1 an), rendement en % :

| modèle | val | 2022-05/06 crash | 2022-11/12 creux | 2023-06/07 range | 2024-02/03 hausse | 2024-10/11 hausse |
|---|---|---|---|---|---|---|
| P0 PPO, ensemble 3 seeds | +5.2 | −4.6 | −10.8 | −5.7 | −24.0 | −14.1 |
| R2b DDQN, ensemble 3 seeds | −8.3 | +47.9 | −18.3 | −14.9 | −46.4 | −4.4 |
| E1 DDQN, ensemble 3 seeds | −7.4 | −62.2 | −57.8 | +10.6 | +104.1 | +82.5 |
| Buy & Hold | −4.3 | −47.1 | −19.1 | +8.0 | +67.8 | +51.7 |

→ Les agents entraînés sur 1 an font des **paris directionnels dépendants du régime**, pas un trading compétent : P0 perd dans toutes les fenêtres haussières, E1 et R2b se comportent comme du levier long ou short selon la seed.

**Ensemble de seeds (moyenne des Q ou des probas, puis argmax) sur la val** :
- **R3c ensemble : +13.72 % ± 0.33 % (10 épisodes)**, alors que ses seeds seules font −11.1 / +1.9 / −13.2 %. Flat 99.3 % du temps, 16 trades, max drawdown −0.16 %.
- Comportement inspecté pas à pas : l'ensemble reste flat et passe **en levier ×2 pendant une heure juste après une forte chute horaire** (ex. 2026-06-25 13:00, −4.8 %, puis rebond de +2.0 % → +4.0 % pour le portefeuille). C'est une stratégie de **retour à la moyenne après un krach horaire**. Pas de look-ahead : la décision utilise le close observé et s'exécute à ce close.
- Signal vérifié sur le train (2022-2026) : après une baisse horaire < −3 % (n = 67), l'heure suivante vaut en moyenne **+0.144 %** (60 % de hausses), contre +0.002 % sans condition. Sur la val, seulement 1 à 3 événements → **le +13.7 % repose sur une poignée de trades** et doit être lu comme fragile.
- Pourquoi l'ensemble fait mieux que ses membres : les seeds seules ont des Q quasi égaux et basculent sans arrêt. En moyenne, ces bascules s'annulent, sauf là où toutes les seeds s'accordent (après les chutes).

## Contrôle de l'ensemble à 5 seeds (D19) — l'effet « +13.7 % » ne résiste pas
- Seeds 3 et 4 seules (val) : −8.5 % (2× en permanence), −9.5 % (position 1 à 98 %).
- **Ensemble 5 seeds (moyenne des Q, règle fixée a priori) : −2.84 % ± 0.57 % (10 épisodes)**, excess +1.42 %. Comportement : long 1.0 à 61 %, levier 21 %, 128 trades. → Le comportement « flat + rebond après krach » a disparu.
- **Diagnostic** : chaque membre est une politique **quasi constante, différente selon la seed** (seed 0 : 2× à 85 % ; seed 1 : 0.5 à 99 % ; seed 2 : 0 à 94 % ; seed 3 : 2× à 100 % ; seed 4 : 1 à 98 %). L'écart des Q entre actions reste minuscule (écart-type de 0.00016 à 0.00035), soit **le symptôme de B1, jamais résolu**. Moyenner des membres presque indifférents produit un comportement qui dépend de la composition de l'ensemble, pas d'une stratégie apprise.
- Lu à titre de diagnostic seulement (non utilisé pour choisir, pour éviter de multiplier les essais sur la val) : vote majoritaire à 5 → −26.7 % ; moyenne des Q z-scorés à 5 → −1.4 % ; à 3 → +9.5 %. Résultat qui dépend entièrement de la règle d'agrégation → confirme le diagnostic.
- **Conclusion** : le +13.7 % de l'ensemble à 3 était un **artefact de composition**. La règle fixée a priori (5 seeds) a joué son rôle : elle a empêché de soumettre un résultat sélectionné par chance. Le signal de retour à la moyenne existe dans les données (train : n = 67), mais l'agent ne l'a pas appris de façon fiable.

## Tour 4 · R4 = R3c + reward ×100 (D20), sur la val uniquement

Même script de contrôle pour R3c et R4 : `model_last`, positions initiales tirées avec `set_seed(0)`. Avec ce script, R3c donne −2.64 % (contre −2.84 % au contrôle précédent : seule la séquence aléatoire des positions initiales change). Le seuil retenu est le plus strict des deux, **−2.64 %**.

| | Ensemble 5 seeds (val, 10 éps) | Seeds non constantes (≤ 90 %) | Écart-type des Q entre actions | Comportement de l'ensemble |
|---|---|---|---|---|
| R3c (D19) | −2.64 % ± 0.55 % | 2/5 | ≈ 0.0003 | 61 % long, 21 % ×2, 128 trades |
| **R4** | **+5.30 % ± 0.30 %** (excess +9.56 %) | **4/5** | 0.014 à 0.058 | 82 % flat, 18 % ×2, 16 trades, DD −9.3 % |

Seeds isolées de R4 (1 rollout) : −4.0 %, −8.7 %, +0.9 %, −5.5 %, +6.3 %. Moyenne des 10 derniers épisodes de val : −4.8 %, −6.2 %, +1.2 %, −5.1 %, −12.2 %.

**Règle D20 → R4 adopté** : +5.30 % > −2.64 %, et 4 seeds non constantes sur 5.

**Diagnostic de fragilité : ensembles « leave-one-out » à 4 seeds** (mesure de stabilité, aucun sous-ensemble n'est sélectionné) :

| Seed retirée | 0 | 1 | 2 | 3 | 4 | Moyenne | Étendue |
|---|---|---|---|---|---|---|---|
| R3c | −3.2 % | −17.4 % | −11.2 % | +12.1 % | −8.9 % | −5.7 % | 29 pts |
| R4 | −9.4 % | +1.8 % | −8.6 % | +3.0 % | +9.7 % | −0.7 % | 19 pts |

Lecture :
- R4 améliore le niveau et réduit la dispersion, mais **la dépendance à la composition reste forte**.
- L'écart-type des Q est multiplié par environ 100, exactement comme la reward. **L'écart relatif entre actions n'a donc pas changé.** Le mécanisme espéré (« l'écart grandit devant le bruit ») n'est pas démontré.
- Le seul effet observable est que les politiques sont moins constantes. Sa cause n'est pas isolée : ce peut être l'interaction avec la dynamique d'Adam ou un simple effet de variance.

À dire à l'oral : la règle a été appliquée telle qu'elle avait été écrite, et la limite principale du projet est la variance entre seeds.

## Tour 5 · R5a / R5c / R5b vs R4 (D21), sur la val uniquement

Même script de contrôle que pour D20 (`model_last`, ensemble par moyenne des Q, 10 épisodes, `set_seed(0)`).

| Run | Changement vs R4 | Ensemble 5 seeds (val) | Moyenne LOO (étendue) | Seeds non constantes | Écart-type des Q | Train, 10 derniers éps | Trades (ensemble) |
|---|---|---|---|---|---|---|---|
| **R4** | — | **+5.30 %** | **−0.7 %** (−9.4 → +9.7) | 4/5 | 0.014 à 0.058 | +41 % | 16 |
| R5a | positions `[0, 0.5, 1]` | −5.28 % (excess −1.0 %) | −5.75 % (−9.1 → −2.8) | 3/5 | 0.006 à 0.018 | +35 % | 53 |
| R5c | z-score seul | −9.86 % (DD −24.5 %) | −10.82 % (−19.3 → +3.1) | 5/5 | 0.057 à 0.067 | **+1 184 %** | 336 |
| R5b | z-score + 6 features | −12.04 % | −5.94 % (−15.9 → +2.0) | 5/5 | 0.28 à 0.41 | **+3 893 %** | 365 |

**Règle D21 → aucun run ne passe : R4 reste l'agent final.**

Lecture :
- **R5a** : sans short ni levier, l'ensemble reste à 84 % en cash et perd quand même 5.3 %. Le gain de R4 passait par ses 18 % en ×2 : retirer le levier retire aussi la seule exposition qui rapportait sur cette val. L'écart des Q reste du même ordre que R4, donc pas plus de conviction.
- **R5c** : avec 4.5 ans de données, la normalisation sur-apprend toujours (train +1 184 %, val −9.9 %), comme D15 sur 1 an. Les Q s'écartent davantage (≈ 0.06), mais c'est de la mémorisation du train, pas du signal.
- **R5b vs R5c** : les nouvelles features amplifient le sur-apprentissage (train +3 893 %, Q mean 5.2, écart des Q ≈ 0.35) sans gain en val. L'ensemble est pire (−12.0 % vs −9.9 %), la moyenne LOO meilleure (−5.9 % vs −10.8 %) : la différence est dans le bruit. **Aucune preuve que l'information ajoutée aide.**
- Confondant : la val est plus calme que le train (changement de distribution noté dans D21), et le z-score est ajusté sur le train. La normalisation peut donc pénaliser la val en plus du sur-apprentissage.

À dire à l'oral : donner plus de capacité à distinguer les états (normalisation, features) fait exploser l'écart des Q **sur le train**, pas la performance en val. Le facteur limitant n'est pas l'information disponible dans l'état mais le rapport signal/bruit de la cible.

## J6 · ouverture unique du test (17/08 → 17/09/2026)

Agent final = R4 (D20, confirmé par D21) : ensemble des seeds 0 à 4, `model_last`. Livrable : `eval/evaluation_results.csv` (`scripts/evaluate.py`). Comparaisons : `eval/reporting/test_reporting.csv` (`scripts/report_test.py`, reporting seulement, aucune sélection).

| Agent | Rendement (10 éps) | Excess | Trades | Max DD | Positions |
|---|---|---|---|---|---|
| **R4 (final)** | **+11.0 % ± 2.0 %** | −10.2 % | 9 | −7.0 % | 47 % cash, 53 % ×2 |
| B1, moyenne des 3 seeds | +2.0 % (+7.4 / +16.1 / −17.6) | −19.2 % | 44 | — | seeds quasi constantes (0.5, 0.5, short) |
| B1, ensemble 3 seeds | +13.7 % | −7.4 % | 52 | −5.5 % | 94 % à 0.5 |
| Buy & Hold | +21.1 % | 0 % | 0 | −7.7 % | 1 |
| Flat | 0.0 % | −21.1 % | 0 | 0 % | 0 |
| Random | +8.7 % ± 11.2 % | −12.4 % | 594 | −13.6 % | uniforme |

Incertitude de R4 sur le test : seeds isolées +2.0 / +13.9 / +7.8 / +35.4 / +10.3 % ; ensembles à 4 seeds de +0.5 % à +20.8 % (20 pts d'étendue, comme les 19 pts mesurés en val).

Lecture :
- Mois très haussier (+21 %) : **aucun agent ne bat le marché**. R4 bat Flat (la barre fixée en val), Random et la moyenne des seeds de B1, mais pas un ensemble de B1.
- La courbe (`eval/reporting/r4_test.png`) montre que R4 était **en cash pendant la hausse du 18 au 21/08**, qui fait l'essentiel du mois, puis a rattrapé en partie à ×2. Son comportement est cohérent avec la val (beaucoup de cash, levier ponctuel), qui était baissière.
- L'écart R4 vs B1 (−2.7 pts vs l'ensemble, +9 pts vs la moyenne) est **dans la fourchette d'incertitude** mesurée en val et retrouvée sur le test : non significatif.
