"""Train an agent from a JSON config, one process per seed.

Usage: uv run python scripts/train.py --config configs/baseline_dqn.json --seeds 0 1 2
Outputs: runs/<config name>/seed_<s>/{config.json, train_log.csv, model_best.pth, model_last.pth}
"""

import argparse
import json
from multiprocessing import Pool

from rl_trading.config import RUNS_DIR


def run_one(config, seed):
    import torch

    from rl_trading.agents.dqn import DoubleDQNAgent, DQNAgent
    from rl_trading.agents.ppo import PPOAgent
    from rl_trading.data import prepare_splits
    from rl_trading.env import make_env, make_reward_function
    from rl_trading.train import set_seed, train_agent, train_ppo

    torch.set_num_threads(1)  # seeds run in parallel processes
    agents = {"DQNAgent": DQNAgent, "DoubleDQNAgent": DoubleDQNAgent, "PPOAgent": PPOAgent}

    run_dir = RUNS_DIR / config["name"] / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({**config, "seed": seed}, indent=2))

    set_seed(seed)
    splits = prepare_splits(config.get("features"), train_start=config.get("data", {}).get("train_start"))
    env_kwargs = config.get("env", {})
    # Training-only env options: random sub-episodes (max_episode_duration) and reward shaping.
    # The validation env always keeps full episodes and the default log-return reward.
    train_env_kwargs = dict(config.get("train_env", {}))
    if "reward" in config:
        train_env_kwargs["reward_function"] = make_reward_function(**config["reward"])
    env_train = make_env(splits["train"], **env_kwargs, **train_env_kwargs)
    env_val = make_env(splits["val"], **env_kwargs)
    env_train.action_space.seed(seed)

    train_fn = train_ppo if config["agent"] == "PPOAgent" else train_agent
    _, log = train_fn(agents[config["agent"]], env_train, env_val, episodes=config["episodes"],
                      run_dir=run_dir, **config.get("train_kwargs", {}), **config["agent_kwargs"])
    return seed, log["val_portfolio_return"].max(), log["val_portfolio_return"].iloc[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=None, help="override config (quick tests)")
    args = parser.parse_args()

    config = json.loads(open(args.config).read())
    if args.episodes is not None:
        config["episodes"] = args.episodes

    with Pool(len(args.seeds)) as pool:
        results = pool.starmap(run_one, [(config, s) for s in args.seeds])
    for seed, best, last in results:
        print(f"seed {seed}: best val {best:+.2%} | last val {last:+.2%}")


if __name__ == "__main__":
    main()
