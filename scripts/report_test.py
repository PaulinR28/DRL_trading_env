"""Post-J6 REPORTING on the eval window, run AFTER scripts/evaluate.py (no selection is made from it).

B1, Random / Buy&Hold / Flat, R4 per-seed and leave-one-out diagnostics + figure -> eval/reporting/.
Usage: uv run python scripts/report_test.py
"""
import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rl_trading.agents.dqn import DoubleDQNAgent, DQNAgent
from rl_trading.baselines import BuyAndHoldAgent, FlatAgent, RandomAgent
from rl_trading.data import prepare_splits
from rl_trading.ensemble import EnsembleAgent
from rl_trading.env import make_env
from rl_trading.evaluate import evaluate_agent, rollout, summarize_results, summarize_rollout
from rl_trading.train import set_seed

OUT = Path("eval/reporting"); OUT.mkdir(parents=True, exist_ok=True)
rows = []

def load(run, seeds, cls):
    cfg = json.loads((Path(run) / "seed_0/config.json").read_text())
    ev = prepare_splits(cfg.get("features"), train_start=cfg.get("data", {}).get("train_start"))["eval"]
    pos = cfg["env"]["positions"]
    n = make_env(ev, positions=pos).observation_space.shape[0]
    ags = []
    for s in seeds:
        a = cls(state_size=n, n_actions=len(pos), **cfg["agent_kwargs"]); a.load_model(Path(run) / f"seed_{s}/model_last.pth"); ags.append(a)
    return ev, pos, ags

def score(name, agent, ev, pos):
    set_seed(0)
    df = evaluate_agent(agent, make_env(ev, positions=pos), num_episodes=10, csv_path=OUT / "tmp.csv")
    res = summarize_results(df)
    set_seed(0)
    h = rollout(agent, make_env(ev, positions=pos)); r = summarize_rollout(h)
    rows.append({"agent": name, "portfolio_return": res["portfolio_return"][0], "portfolio_std": res["portfolio_return"][1],
                 "excess_return": res["excess_return"][0], "market_return": res["market_return"][0],
                 "n_trades": r["n_trades"], "max_drawdown": r["max_drawdown"], "position_share": r["position_share"]})
    print(rows[-1], flush=True)
    return h

ev, pos, r4 = load("runs/r4_ddqn_scale100", range(5), DoubleDQNAgent)
h_r4 = score("R4 ensemble (final)", EnsembleAgent(r4), ev, pos)
for s, a in enumerate(r4):
    score(f"R4 seed {s}", a, ev, pos)
for combo in combinations(range(5), 4):
    score(f"R4 LOO without {set(range(5)) - set(combo)}", EnsembleAgent([r4[i] for i in combo]), ev, pos)

evb, posb, b1 = load("runs/baseline_dqn", range(3), DQNAgent)
for s, a in enumerate(b1):
    score(f"B1 seed {s}", a, evb, posb)
score("B1 ensemble 3", EnsembleAgent(b1), evb, posb)

env = make_env(evb, positions=posb); env.action_space.seed(0)
h_bh = score("Buy&Hold", BuyAndHoldAgent(), evb, posb)
score("Flat", FlatAgent(), evb, posb)
score("Random", RandomAgent(env.action_space), evb, posb)

df = pd.DataFrame(rows); df.to_csv(OUT / "test_reporting.csv", index=False); (OUT / "tmp.csv").unlink()

# Figure: price + R4 position, equity R4 vs B&H
# Sized for the deck (7x4 in, large fonts): shown ~770 px wide on the slide
import matplotlib.dates as mdates
plt.rcParams.update({"font.size": 14, "font.family": "sans-serif"})
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 4), sharex=True, gridspec_kw={"height_ratios": [2, 1]}, facecolor="#F7F6F1")
d = pd.to_datetime(h_r4["date"])
ax1.plot(d, h_r4["portfolio_valuation"] / h_r4["portfolio_valuation"].iloc[0], color="#426559", lw=2, label="R4 (final agent)")
ax1.plot(d, h_r4["close"] / h_r4["close"].iloc[0], color="#989FA6", lw=1.5, label="BTC (Buy & Hold)")
ax1.set_ylabel("Value (base 1)"); ax1.legend(frameon=False, loc="lower right", fontsize=13); ax1.grid(alpha=.25)
ax2.step(d, h_r4["position"].astype(float), where="post", color="#95B559", lw=2)
ax2.set_yticks([0, 1, 2]); ax2.set_ylabel("Position"); ax2.grid(alpha=.25)
ax2.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
for ax in (ax1, ax2):
    ax.spines[["top", "right"]].set_visible(False); ax.set_facecolor("#F7F6F1")
fig.tight_layout(); fig.savefig(OUT / "r4_test.png", dpi=220)
print("saved")
