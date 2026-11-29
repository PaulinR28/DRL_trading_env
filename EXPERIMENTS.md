# Journal d'expériences

Règle : une variable modifiée à la fois, 3 seeds, comparaison sur la **validation** (jamais sur l'éval).

| ID | Hypothèse (symptôme observé) | Changement | Val return (mean ± std) | vs baseline | Décision |
|---|---|---|---|---|---|
| B0 | — | Baselines triviales sur val (seed 0, 10 ép.) | Random −18.2 % ± 8.6 % · B&H −4.27 % · Flat −0.01 % | — | Barre à battre : Flat ≈ 0 % |
| B1 | — | Baseline DRL | | | |

## Décisions
- **2026-11-29 · Choix 1** : baseline DRL avec les `POSITIONS` du notebook `[-1, 0, 0.5, 1, 2]` ; restreindre les positions = expérience J5 à justifier par la val.

## Notes méthodologiques
- **Exposition au test (2026-11-29)** : le rendement BTC de la période d'éval a été affiché une fois par `inspect_data.py` (corrigé, désormais masqué). Aucun modèle n'a été entraîné/sélectionné dessus ; toutes les décisions doivent être justifiées par train/val uniquement.
- Train = marché fortement baissier (−44 %), val ≈ plat (−4.3 %) → risque de politique biaisée short (non-stationnarité).
- `feature_open` ≈ 1/(1+`feature_close`) (corr −1.00) : feature redondante.
- Random : turnover 1 652× → ≈ 16.5 % de frais sur la val, les frais dominent.
