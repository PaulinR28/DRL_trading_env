"""Analyse one experiment (all seeds) on the VALIDATION split.

Produces in runs/<name>/analysis/: learning_curves.png, position_usage.png, equity_val.png,
summary.json (val metrics of model_best / model_last per seed, with 10-episode evaluate_agent).

Usage: uv run python scripts/analyze_run.py runs/baseline_dqn
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rl_trading.agents.dqn import DoubleDQNAgent, DQNAgent
from rl_trading.agents.ppo import PPOAgent
from rl_trading.baselines import BuyAndHoldAgent, FlatAgent
from rl_trading.config import RUNS_DIR
from rl_trading.data import prepare_splits
from rl_trading.env import make_env
from rl_trading.evaluate import evaluate_agent, rollout, summarize_results, summarize_rollout
from rl_trading.plotting import plot_equity_curves, plot_learning_curves, plot_position_usage
from rl_trading.train import set_seed

AGENTS = {"DQNAgent": DQNAgent, "DoubleDQNAgent": DoubleDQNAgent, "PPOAgent": PPOAgent}


def load_agent(config, env, model_path):
    agent = AGENTS[config["agent"]](state_size=env.observation_space.shape[0],
                                    n_actions=env.action_space.n, **config["agent_kwargs"])
    agent.load_model(model_path)
    return agent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()

    seed_dirs = sorted(args.run_dir.glob("seed_*"))
    configs = [json.loads((d / "config.json").read_text()) for d in seed_dirs]
    logs = [pd.read_csv(d / "train_log.csv") for d in seed_dirs]
    out = args.run_dir / "analysis"
    out.mkdir(exist_ok=True)

    env_kwargs = configs[0].get("env", {})
    positions = env_kwargs.get("positions")
    val = prepare_splits(configs[0].get("features"), train_start=configs[0].get("data", {}).get("train_start"))["val"]
    env_val = make_env(val, **env_kwargs)

    baseline_summary = json.loads((RUNS_DIR / "baselines" / "val" / "summary.json").read_text())
    bars = {"Flat": baseline_summary["flat"]["portfolio_return"][0],
            "Buy&Hold": baseline_summary["buy_and_hold"]["portfolio_return"][0]}
    name = args.run_dir.name
    plot_learning_curves(logs, f"{name} — learning curves ({len(logs)} seeds)", out / "learning_curves.png", bars)
    plot_position_usage(logs, positions, f"{name} — position usage", out / "position_usage.png")

    summary, histories = {}, {}
    for d, cfg in zip(seed_dirs, configs):
        for which in ["best", "last"]:
            set_seed(1000 + cfg["seed"])  # fixed initial positions for the 10 val episodes
            agent = load_agent(cfg, env_val, d / f"model_{which}.pth")
            res = evaluate_agent(agent, env_val, num_episodes=10, csv_path=out / f"{d.name}_{which}.csv")
            h = rollout(agent, env_val)
            summary[f"{d.name}/{which}"] = {"eval10": summarize_results(res), "rollout": summarize_rollout(h)}
            if which == "last":
                histories[f"{cfg['agent']} agent {d.name} (last)"] = h
    set_seed(0)
    histories["Buy&Hold"] = rollout(BuyAndHoldAgent(positions), env_val)
    histories["Flat"] = rollout(FlatAgent(positions), env_val)
    plot_equity_curves(histories, f"{name} — validation equity curves", out / "equity_val.png")

    print(f"\n=== {name} on VAL (10 episodes each) ===")
    print(f"{'model':>14} | {'portfolio_return':>17} | trades | turnover | max DD | position share")
    for k, s in summary.items():
        (m, sd), r = s["eval10"]["portfolio_return"], s["rollout"]
        print(f"{k:>14} | {m:+.2%} ± {sd:.2%} | {r['n_trades']:>6} | {r['turnover']:>8.1f} | "
              f"{r['max_drawdown']:.1%} | {r['position_share']}")
    for which in ["best", "last"]:
        vals = [s["eval10"]["portfolio_return"][0] for k, s in summary.items() if k.endswith(which)]
        print(f"model_{which}: mean over seeds {np.mean(vals):+.2%} ± {np.std(vals):.2%}")
    print(f"refs: Flat {bars['Flat']:+.2%} | Buy&Hold {bars['Buy&Hold']:+.2%}")

    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"Saved figures and summary to {out}")


if __name__ == "__main__":
    main()
