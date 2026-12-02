"""How predictable is the next-hour return from the 5 notebook features? Train/val only, never the eval window.

Hourly moves are large, so the question is not drift vs volatility but whether the state tells the
direction of the next move. A linear model is fitted on train and tested on val (out-of-sample).
Usage: uv run python scripts/predictability.py
"""
import numpy as np

from rl_trading.data import load_splits

FEE = 0.01 / 100


def next_return(df, feats):
    """Features at t and the log return from t to t+1 (the move the agent's position is exposed to)."""
    d = df.assign(r=np.log(df["close"]).diff().shift(-1)).dropna()
    return d[feats].to_numpy(), d["r"].to_numpy()


for label, start in [("train 1 year (notebook)", None), ("train 2022 -> 2026-06 (R3c/R4)", "2022-01-01")]:
    sp = load_splits(verbose=False, train_start=start)
    feats = [c for c in sp["train"].columns if c.startswith("feature_")]
    Xtr, ytr = next_return(sp["train"], feats)
    Xva, yva = next_return(sp["val"], feats)

    print(f"== {label}")
    for name, r in [("train", ytr), ("val", yva)]:
        print(f"  {name:5s}: drift {r.mean() * 100:+.4f}%/h | sigma {r.std() * 100:.3f}% | median |r| {np.median(abs(r)) * 100:.3f}% "
              f"| share |r| > fee {np.mean(abs(r) > FEE):.0%} | lag-1 autocorr {np.corrcoef(r[:-1], r[1:])[0, 1]:+.3f}")

    # Linear forecast of the next return, standardised with train statistics only
    mu, sd = Xtr.mean(0), Xtr.std(0)
    design = lambda X: np.c_[np.ones(len(X)), (X - mu) / sd]
    w, *_ = np.linalg.lstsq(design(Xtr), ytr, rcond=None)
    r2 = lambda X, y: 1 - ((y - design(X) @ w) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    pred = design(Xva) @ w
    print(f"  linear R2: train (in-sample) {r2(Xtr, ytr):.2%} | val (out-of-sample) {r2(Xva, yva):.2%} "
          f"| val sign hit-rate {np.mean(np.sign(pred) == np.sign(yva)):.1%}")
