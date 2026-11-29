"""Figures for run analysis (saved as PNG, reused in the slides)."""

import ast

import matplotlib

matplotlib.use("Agg")  # headless: scripts only save files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _mean_std(logs, col):
    m = np.vstack([log[col].to_numpy(dtype=float) for log in logs])
    return m.mean(axis=0), m.std(axis=0)


def plot_learning_curves(logs, title, path, val_bars=None):
    """logs: list of per-seed train_log DataFrames. val_bars: {"Flat": 0.0, ...} horizontal refs."""
    ep = logs[0]["episode"].to_numpy()
    if "actor_loss" in logs[0].columns:  # PPO
        panels = [
            ("train_portfolio_return", "Train return (stochastic policy)"),
            ("val_portfolio_return", "Val return (greedy)"),
            ("actor_loss", "Actor loss (clipped surrogate)"),
            ("critic_loss", "Critic loss (MSE)"),
            ("val_n_trades", "Val number of trades"),
            ("entropy", "Policy entropy"),
        ]
    else:  # DQN family
        panels = [
            ("train_portfolio_return", "Train return (ε-greedy)"),
            ("val_portfolio_return", "Val return (greedy)"),
            ("loss", "TD loss (MSE)"),
            ("q_mean", "Mean Q(s,a) on batches"),
            ("val_n_trades", "Val number of trades"),
            ("epsilon", "Epsilon"),
        ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    for ax, (col, label) in zip(axes.flat, panels):
        for log in logs:
            ax.plot(ep, log[col], alpha=0.25, lw=0.8)
        mean, std = _mean_std(logs, col)
        ax.plot(ep, mean, color="black", lw=1.6, label="mean over seeds")
        ax.fill_between(ep, mean - std, mean + std, color="gray", alpha=0.2)
        if col == "val_portfolio_return" and val_bars:
            for name, v in val_bars.items():
                ax.axhline(v, ls="--", lw=1, label=name)
            ax.legend(fontsize=8)
        if col in ("loss", "critic_loss"):
            ax.set_yscale("log")
        ax.set_title(label)
        ax.set_xlabel("episode")
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_position_usage(logs, positions, title, path):
    """Share of each position over episodes: training actions (ε-greedy) and greedy val policy."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    ep = logs[0]["episode"].to_numpy()

    train = np.mean([np.vstack(log["train_action_share"].map(_parse).to_list()) for log in logs], axis=0)
    axes[0].stackplot(ep, train.T, labels=[str(p) for p in positions], alpha=0.85)
    axes[0].set_title("Train actions (ε-greedy), mean over seeds")

    keys = [float(p) for p in positions]
    val = np.mean([np.vstack(log["val_position_share"].map(
        lambda d: [_parse(d).get(k, 0.0) for k in keys]).to_list()) for log in logs], axis=0)
    axes[1].stackplot(ep, val.T, labels=[str(p) for p in positions], alpha=0.85)
    axes[1].set_title("Val positions held (greedy), mean over seeds")
    for ax in axes:
        ax.set_xlabel("episode")
        ax.set_ylim(0, 1)
        ax.legend(title="position", fontsize=8, loc="upper left")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_equity_curves(histories, title, path):
    """histories: {label: rollout DataFrame}. Portfolio value normalised to 1, plus position held."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for label, h in histories.items():
        dates = pd.to_datetime(h["date"])
        v = h["portfolio_valuation"].astype(float)
        ax1.plot(dates, v / v.iloc[0], label=f"{label} ({v.iloc[-1] / v.iloc[0] - 1:+.1%})", lw=1)
        if "agent" in label.lower() or "dqn" in label.lower() or "ppo" in label.lower():
            ax2.step(dates, h["position"].astype(float), where="post", lw=0.6, label=label)
    ax1.set_ylabel("portfolio value (x initial)")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)
    ax2.set_ylabel("position")
    ax2.legend(fontsize=7)
    ax2.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _parse(x):
    return ast.literal_eval(x) if isinstance(x, str) else x
