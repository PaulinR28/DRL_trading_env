"""Robustness checks WITHOUT touching the eval window.

1. Ensemble of the 3 seeds (model_last) on the validation split.
2. Out-of-sample PAST windows (2022-2024) for runs trained on the default 1-year range only:
   those windows were never seen in training, and they cover other market regimes.

Usage: uv run python scripts/robustness.py runs/p0_ppo runs/r2b_ddqn_turnover ...
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from rl_trading.agents.dqn import DoubleDQNAgent, DQNAgent
from rl_trading.agents.ppo import PPOAgent
from rl_trading.baselines import BuyAndHoldAgent, FlatAgent
from rl_trading.config import TRAIN_START
from rl_trading.data import prepare_splits
from rl_trading.ensemble import EnsembleAgent
from rl_trading.env import make_env
from rl_trading.evaluate import rollout, summarize_rollout
from rl_trading.train import set_seed

AGENTS = {"DQNAgent": DQNAgent, "DoubleDQNAgent": DoubleDQNAgent, "PPOAgent": PPOAgent}
PAST_WINDOWS = {  # 2-month windows, before every default training range
    "2022-05/06 crash": ("2022-05-01", "2022-07-01"),
    "2022-11/12 bottom": ("2022-11-01", "2023-01-01"),
    "2023-06/07 range": ("2023-06-01", "2023-08-01"),
    "2024-02/03 bull": ("2024-02-01", "2024-04-01"),
    "2024-10/11 bull": ("2024-10-01", "2024-12-01"),
}


def load_agents(run_dir):
    agents, cfg = [], None
    for d in sorted(run_dir.glob("seed_*")):
        cfg = json.loads((d / "config.json").read_text())
        a = AGENTS[cfg["agent"]](state_size=7 - len(cfg.get("features", {}).get("drop", [])),
                                 n_actions=len(cfg["env"]["positions"]), **cfg["agent_kwargs"])
        a.load_model(d / "model_last.pth")
        agents.append(a)
    return agents, cfg


def ret(agent, df, positions):
    set_seed(0)
    return summarize_rollout(rollout(agent, make_env(df, positions=positions)))["portfolio_return"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()

    rows = []
    for run in args.runs:
        agents, cfg = load_agents(run)
        positions = cfg["env"]["positions"]
        train_start = cfg.get("data", {}).get("train_start")
        splits = prepare_splits(cfg.get("features"), train_start="2022-01-01")
        history = splits["train"]
        val = prepare_splits(cfg.get("features"), train_start=train_start)["val"]

        members = {f"seed_{i}": a for i, a in enumerate(agents)}
        members["ensemble"] = EnsembleAgent(agents)
        for name, agent in members.items():
            row = {"run": run.name, "model": name, "val": ret(agent, val, positions)}
            for w, (s, e) in PAST_WINDOWS.items():
                # Past windows are out-of-sample only for runs trained on the default range
                if train_start is None and pd.Timestamp(e, tz="UTC") <= TRAIN_START:
                    part = history.loc[(history.index >= pd.Timestamp(s, tz="UTC")) & (history.index < pd.Timestamp(e, tz="UTC"))]
                    row[w] = ret(agent, part, positions)
            rows.append(row)

    ref_splits = prepare_splits(None, train_start="2022-01-01")
    for name, agent in {"Buy&Hold": BuyAndHoldAgent(), "Flat": FlatAgent()}.items():
        row = {"run": "reference", "model": name, "val": ret(agent, ref_splits["val"], [-1, 0, 0.5, 1, 2])}
        for w, (s, e) in PAST_WINDOWS.items():
            h = ref_splits["train"]
            part = h.loc[(h.index >= pd.Timestamp(s, tz="UTC")) & (h.index < pd.Timestamp(e, tz="UTC"))]
            row[w] = ret(agent, part, [-1, 0, 0.5, 1, 2])
        rows.append(row)

    table = pd.DataFrame(rows).set_index(["run", "model"])
    pd.set_option("display.width", 200)
    print((table * 100).round(1).to_string(na_rep="—"))


if __name__ == "__main__":
    main()
