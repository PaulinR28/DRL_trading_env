"""FINAL SUBMISSION: evaluate the final agent on the fixed eval window (opens the test set).

Builds the eval env with the notebook parameters, loads the seed ensemble and calls the
notebook's evaluate_agent (unchanged, 10 episodes) -> eval/evaluation_results.csv + render logs.

Usage: uv run python scripts/evaluate.py --run runs/r3c_ddqn_turnover_ext --seeds 0 1 2 3 4 --confirm
"""

import argparse
import json
from pathlib import Path

from rl_trading.agents.dqn import DoubleDQNAgent, DQNAgent
from rl_trading.agents.ppo import PPOAgent
from rl_trading.config import EVAL_DIR
from rl_trading.data import prepare_splits
from rl_trading.ensemble import EnsembleAgent
from rl_trading.env import make_env
from rl_trading.evaluate import evaluate_agent
from rl_trading.train import set_seed

AGENTS = {"DQNAgent": DQNAgent, "DoubleDQNAgent": DoubleDQNAgent, "PPOAgent": PPOAgent}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--model", default="model_last.pth")
    parser.add_argument("--confirm", action="store_true", help="required: this opens the test set")
    args = parser.parse_args()
    if not args.confirm:
        raise SystemExit("Refusing to open the eval window without --confirm.")

    configs = [json.loads((args.run / f"seed_{s}" / "config.json").read_text()) for s in args.seeds]
    cfg = configs[0]
    df_eval = prepare_splits(cfg.get("features"), train_start=cfg.get("data", {}).get("train_start"))["eval"]
    env_eval = make_env(df_eval, positions=cfg["env"]["positions"], verbose=1)

    agents = []
    for s, c in zip(args.seeds, configs):
        a = AGENTS[c["agent"]](state_size=env_eval.observation_space.shape[0],
                               n_actions=env_eval.action_space.n, **c["agent_kwargs"])
        a.load_model(args.run / f"seed_{s}" / args.model)
        agents.append(a)
    agent = EnsembleAgent(agents) if len(agents) > 1 else agents[0]

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(0)  # reproducible random initial positions
    df_results = evaluate_agent(agent, env_eval, num_episodes=10, render=True,
                                csv_path=EVAL_DIR / "evaluation_results.csv",
                                renderer_logs_dir=EVAL_DIR / "render_logs")
    print(df_results.describe().loc[["mean", "std"]].T)


if __name__ == "__main__":
    main()
