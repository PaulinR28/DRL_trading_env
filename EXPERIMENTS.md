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
