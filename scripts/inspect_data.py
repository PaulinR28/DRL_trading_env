"""Inspect splits, feature scales and one environment step.

Usage: uv run python scripts/inspect_data.py
"""

import numpy as np
import pandas as pd

from rl_trading.data import load_splits
from rl_trading.env import make_env

pd.set_option("display.width", 160)
pd.set_option("display.float_format", lambda x: f"{x:.6f}")


def main():
    splits = load_splits()
    train = splits["train"]

    print("\n=== Split sizes (rows = hourly candles) ===")
    for name, part in splits.items():
        # Market stats of the eval window are hidden on purpose (no human peeking at the test set)
        r = "hidden" if name == "eval" else f"{part['close'].iloc[-1] / part['close'].iloc[0] - 1:+.2%}"
        print(f"{name:>10}: {len(part):>5} rows | {part.index.min():%Y-%m-%d %H:%M} -> "
              f"{part.index.max():%Y-%m-%d %H:%M} | BTC return {r}")

    features = [c for c in train.columns if "feature" in c]
    print("\n=== Feature stats on TRAIN ===")
    print(train[features].describe().T[["mean", "std", "min", "50%", "max"]])

    print("\n=== One env step (train) ===")
    np.random.seed(0)
    env = make_env(train)
    obs, info = env.reset()
    print(f"observation_space: {env.observation_space.shape} | action_space: {env.action_space}")
    print(f"obs at reset: {np.round(obs, 5)}  (last 2 = last position, real position)")
    obs, reward, done, truncated, info = env.step(3)  # index 3 -> position 1
    print(f"after step(3): obs={np.round(obs, 5)} reward={reward:.6f} done={done} truncated={truncated}")
    print(f"info keys: {sorted(info.keys())}")


if __name__ == "__main__":
    main()
