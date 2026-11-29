"""Evaluate the untrained baselines (Random / Buy&Hold / Flat) on train or val.

The eval split is deliberately not available here: it is only opened by
scripts/evaluate.py for the final submission.

Usage: uv run python scripts/run_baselines.py [--split val] [--episodes 10] [--seed 0]
"""

import argparse
import json
import random

import numpy as np

from rl_trading.baselines import BuyAndHoldAgent, FlatAgent, RandomAgent
from rl_trading.config import RUNS_DIR
from rl_trading.data import load_splits
from rl_trading.evaluate import evaluate_agent, rollout, summarize_results, summarize_rollout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "val"], default="val")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)  # also drives TradingEnv's random initial position

    from rl_trading.env import make_env
    df = load_splits(verbose=False)[args.split]
    env = make_env(df)
    env.action_space.seed(args.seed)

    out_dir = RUNS_DIR / "baselines" / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    agents = {
        "random": RandomAgent(env.action_space),
        "buy_and_hold": BuyAndHoldAgent(),
        "flat": FlatAgent(),
    }

    summary = {}
    for name, agent in agents.items():
        results = evaluate_agent(agent, env, num_episodes=args.episodes,
                                 csv_path=out_dir / f"{name}.csv")
        diag = summarize_rollout(rollout(agent, env))  # one extra episode for diagnostics
        summary[name] = {**summarize_results(results), "diagnostics_1_episode": diag}

    print(f"\n=== Baselines on {args.split.upper()} ({args.episodes} episodes, seed {args.seed}) ===")
    print(f"{'agent':>13} | {'portfolio_return':>18} | {'excess_return':>18} | trades | max DD")
    for name, s in summary.items():
        (pm, ps), (em, es) = s["portfolio_return"], s["excess_return"]
        d = s["diagnostics_1_episode"]
        print(f"{name:>13} | {pm:+.2%} ± {ps:.2%} | {em:+.2%} ± {es:.2%} | "
              f"{d['n_trades']:>6} | {d['max_drawdown']:.2%}")
    print(f"market_return: {summary['flat']['market_return'][0]:+.2%}")

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()
