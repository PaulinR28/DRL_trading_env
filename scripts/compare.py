"""Compare experiments on the validation split (primary metric = mean val return of the
last 10 training episodes, averaged over seeds).

Usage: uv run python scripts/compare.py runs/baseline_dqn runs/e1_ddqn ...
Prints a markdown table (ready to paste in EXPERIMENTS.md).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

LAST_N = 10


def run_stats(run_dir):
    logs = [pd.read_csv(d / "train_log.csv") for d in sorted(run_dir.glob("seed_*"))]
    last_n = [log["val_portfolio_return"].iloc[-LAST_N:].mean() for log in logs]
    trades = [log["val_n_trades"].iloc[-LAST_N:].mean() for log in logs]
    stats = {
        "seeds": len(logs),
        "episodes": len(logs[0]),
        "val_last10": (np.mean(last_n), np.std(last_n)),
        "trades_last10": np.mean(trades),
    }
    summary_path = run_dir / "analysis" / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        last = [v["eval10"]["portfolio_return"][0] for k, v in summary.items() if k.endswith("/last")]
        best = [v["eval10"]["portfolio_return"][0] for k, v in summary.items() if k.endswith("/best")]
        stats["model_last"] = (np.mean(last), np.std(last))
        stats["model_best"] = (np.mean(best), np.std(best))
    return stats


def fmt(ms):
    return f"{ms[0]:+.2%} ± {ms[1]:.2%}" if isinstance(ms, tuple) else "—"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()

    print(f"| run | seeds × ep. | **val last-{LAST_N} (primary)** | model_last (10 ép.) | "
          f"model_best (biased) | trades/ép. (last {LAST_N}) |")
    print("|---|---|---|---|---|---|")
    for run in args.runs:
        s = run_stats(run)
        print(f"| {run.name} | {s['seeds']} × {s['episodes']} | **{fmt(s['val_last10'])}** | "
              f"{fmt(s.get('model_last'))} | {fmt(s.get('model_best'))} | {s['trades_last10']:.0f} |")


if __name__ == "__main__":
    main()
