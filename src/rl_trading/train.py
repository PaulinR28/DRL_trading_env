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

        best_val = _end_of_episode(agent, env_val, log, run_dir, best_val, episode, episodes, t0,
                                   total_reward, _episode_return(env_train), actions, {
                                       "loss": float(np.mean(losses)) if losses else np.nan,
                                       "q_mean": float(np.mean(q_means)) if q_means else np.nan,
                                       "epsilon": agent.epsilon,
                                   })

    return agent, pd.DataFrame(log)


def train_ppo(AgentClass, env_train, env_val, episodes=30, update_freq=2048, run_dir=None, **kwargs):
    """Train a PPO agent (TD6 structure): update every `update_freq` transitions,
    bootstrap time-limit truncations, validate greedily after every episode."""
    state_size = env_train.observation_space.shape[0]
    n_actions = env_train.action_space.n
    agent = AgentClass(state_size=state_size, n_actions=n_actions, **kwargs)

    log, best_val = [], -np.inf
    steps_since_update = 0
    for episode in range(episodes):
        t0 = time.time()
        state, _ = env_train.reset()
        done = False
        total_reward = 0.0
        actions = np.zeros(n_actions, dtype=int)
        update_stats = []

        while not done:
            action, value, log_prob = agent.choose_action(state)
            next_state, reward, terminated, truncated, _ = env_train.step(action)
            done = terminated or truncated

            # Time-limit truncation: bootstrap from the final observation, then cut GAE there
            stored_reward = reward
            if truncated and not terminated:
                stored_reward += agent.gamma * agent.value(next_state)
            agent.store(state, action, stored_reward, value, done, log_prob)

            state = next_state
            total_reward += reward
            actions[action] += 1
            steps_since_update += 1

            if steps_since_update >= update_freq or (done and episode + 1 == episodes):
                next_value = 0.0 if done else agent.value(next_state)
                update_stats.append(agent.update(next_value))
                steps_since_update = 0

        mean_stat = lambda k: float(np.mean([u[k] for u in update_stats])) if update_stats else np.nan
        best_val = _end_of_episode(agent, env_val, log, run_dir, best_val, episode, episodes, t0,
                                   total_reward, _episode_return(env_train), actions, {
                                       "actor_loss": mean_stat("actor_loss"),
                                       "critic_loss": mean_stat("critic_loss"),
                                       "entropy": mean_stat("entropy"),
                                   })

    return agent, pd.DataFrame(log)


def _episode_return(env):
    """Real portfolio return of the episode just played (independent of reward shaping)."""
    hist = env.unwrapped.historical_info
    return float(hist["portfolio_valuation", -1] / hist["portfolio_valuation", 0] - 1)


def _end_of_episode(agent, env_val, log, run_dir, best_val, episode, episodes, t0,
                    total_reward, train_return, actions, algo_stats):
    """Validate, log one row, save last/best checkpoints, print progress. Returns best_val."""
    val = validate(agent, env_val)
    row = {
        "episode": episode + 1,
        "train_total_reward": total_reward,
        "train_portfolio_return": train_return,
        **algo_stats,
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

    stats = " | ".join(f"{k} {v:.3g}" for k, v in algo_stats.items())
    print(f"[ep {episode + 1:>3}/{episodes}] train {row['train_portfolio_return']:+.2%} | "
          f"val {val['portfolio_return']:+.2%} ({val['n_trades']} trades) | {stats} | "
          f"{row['seconds']:.1f}s", flush=True)
    return best_val
