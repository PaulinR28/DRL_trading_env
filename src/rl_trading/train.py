"""Training loop for the DQN family (TD3 structure) with per-episode validation."""

import random
import time

import numpy as np
import pandas as pd
import torch

from rl_trading.evaluate import rollout, summarize_rollout


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)  # also drives TradingEnv's random initial position
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate(agent, env_val):
    """Greedy episode on the validation env -> diagnostics dict."""
    return summarize_rollout(rollout(agent, env_val))


def train_agent(AgentClass, env_train, env_val, episodes=30, run_dir=None, *args, **kwargs):
    """Train a DQN-family agent; validate greedily after every episode.

    Saves model_last.pth and model_best.pth (best validation portfolio return) in run_dir.
    Returns (agent, log DataFrame).
    """
    state_size = env_train.observation_space.shape[0]
    n_actions = env_train.action_space.n
    agent = AgentClass(*args, state_size=state_size, n_actions=n_actions, **kwargs)

    log, best_val = [], -np.inf
    for episode in range(episodes):
        t0 = time.time()
        state, _ = env_train.reset()
        terminated = truncated = False
        total_reward, losses, q_means = 0.0, [], []
        actions = np.zeros(n_actions, dtype=int)

        while not (terminated or truncated):
            action = agent.choose_action(state)
            next_state, reward, terminated, truncated, _ = env_train.step(action)

            # Only bankruptcy is a true terminal; end-of-data truncation must still bootstrap
            agent.store_experience(state, action, reward, next_state, done=terminated)

            loss = agent.train_step()
            if loss is not None:
                losses.append(loss)
                q_means.append(agent.last_q_mean)

            state = next_state
            total_reward += reward
            actions[action] += 1

        agent.decay_epsilon()

        val = validate(agent, env_val)
        row = {
            "episode": episode + 1,
            "train_total_reward": total_reward,
            "train_portfolio_return": float(np.exp(total_reward) - 1),
            "loss": float(np.mean(losses)) if losses else np.nan,
            "q_mean": float(np.mean(q_means)) if q_means else np.nan,
            "epsilon": agent.epsilon,
            "val_portfolio_return": val["portfolio_return"],
            "val_n_trades": val["n_trades"],
            "val_max_drawdown": val["max_drawdown"],
            "val_position_share": val["position_share"],
            "train_action_share": np.round(actions / actions.sum(), 3).tolist(),
            "seconds": time.time() - t0,
        }
        log.append(row)

        if run_dir is not None:
            agent.save_model(run_dir / "model_last.pth")
            if val["portfolio_return"] > best_val:
                best_val = val["portfolio_return"]
                agent.save_model(run_dir / "model_best.pth")
            pd.DataFrame(log).to_csv(run_dir / "train_log.csv", index=False)

        print(f"[ep {episode + 1:>3}/{episodes}] train {row['train_portfolio_return']:+.2%} | "
              f"val {val['portfolio_return']:+.2%} ({val['n_trades']} trades) | "
              f"loss {row['loss']:.2e} | Q {row['q_mean']:+.4f} | eps {agent.epsilon:.3f} | "
              f"{row['seconds']:.1f}s", flush=True)

    return agent, pd.DataFrame(log)
