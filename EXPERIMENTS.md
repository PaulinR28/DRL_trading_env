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
