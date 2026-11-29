"""Evaluation helpers.

`evaluate_agent` is copied verbatim from the instruction notebook: the submission CSV
must come from this exact function. `rollout` is an extra diagnostic tool (equity curve,
positions, trades) that does not touch the submission.
"""

import time

import numpy as np
import pandas as pd


def evaluate_agent(agent, env, num_episodes=10, max_steps=None, render=False, csv_path="evaluation_results.csv", renderer_logs_dir="render_logs"):
    """
    Evaluate the agent on the environment for a number of episodes.
    """

    results = []
    for ep in range(num_episodes):
        obs, info = env.reset()
        done = False
        truncated = False
        step = 0
        reward_total = 0.0
        while not done and not truncated:
            action = agent.choose_action_eval(obs)
            obs, reward, done, truncated, info = env.step(action)
            reward_total += reward
            step += 1
            if (max_steps is not None) and (step >= max_steps):
                break

        # Get metrics from the environment
        metrics = env.get_metrics()
        # Transform metrics
        # Assume metrics contain keys "Portfolio Return" and "Market Return" as strings like "45.24%"
        port_ret = float(metrics["Portfolio Return"].strip('%')) / 100.0
        market_ret = float(metrics["Market Return"].strip('%')) / 100.0

        results.append({
            "episode": ep+1,
            "portfolio_return": port_ret,
            "market_return": market_ret,
            "excess_return": port_ret - market_ret,
            "steps": step,
            "total_reward": reward_total,
        })
        if render:
            print(f"Eval Episode {ep+1}: Total Reward: {reward_total:.2f}, Portfolio Return: {port_ret:.2%}, Market Return: {market_ret:.2%}, Excess Return: {(port_ret - market_ret):.2%}, Steps: {step}")
            time.sleep(1)  # Pause between episodes in case the execution is too fast and files are not saved properly
            env.save_for_render(dir = renderer_logs_dir)

    df_results = pd.DataFrame(results)

    df_results.to_csv(csv_path, index=False)
    print(f"Saved submission to {csv_path}")

    return df_results


def rollout(agent, env):
    """Play one episode and return the step-by-step history as a DataFrame
    (date, close, position, real_position, portfolio_valuation, reward)."""
    obs, _ = env.reset()
    done = truncated = False
    while not (done or truncated):
        obs, _, done, truncated, _ = env.step(agent.choose_action_eval(obs))
    hist = env.unwrapped.historical_info
    cols = ["date", "data_close", "position", "real_position", "portfolio_valuation", "reward"]
    return pd.DataFrame({c: hist[c] for c in cols}).rename(columns={"data_close": "close"})


def summarize_rollout(history):
    """Diagnostics beyond the CSV: trades, turnover, max drawdown, position usage."""
    value = history["portfolio_valuation"].astype(float)
    positions = history["position"].astype(float)
    changes = positions.diff().fillna(0).abs()
    drawdown = value / value.cummax() - 1
    return {
        "portfolio_return": value.iloc[-1] / value.iloc[0] - 1,
        "n_trades": int((changes > 0).sum()),
        "turnover": float(changes.sum()),  # sum of |position change|, x portfolio value traded
        "max_drawdown": float(drawdown.min()),
        "position_share": positions.value_counts(normalize=True).sort_index().round(3).to_dict(),
    }


def summarize_results(df_results):
    """Mean ± std of the evaluate_agent CSV columns over episodes."""
    cols = ["portfolio_return", "market_return", "excess_return"]
    return {c: (float(np.mean(df_results[c])), float(np.std(df_results[c]))) for c in cols}
