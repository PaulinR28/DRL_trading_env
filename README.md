# Deep RL for BTC/USDT trading

A Double DQN agent trading BTC/USDT hourly candles (Binance) on [`gym-trading-env`](https://github.com/ClementPerroud/Gym-Trading-Env).
Discrete action space: positions `[-1, 0, 0.5, 1, 2]` (short, cash, half, long, 2× leverage), 0.01 % fees per trade.

- **Training**: 2022-01-01 → 2026-06-17 (random sub-episodes of 7 296 steps)
- **Validation** (model selection only): 2026-06-17 → 2026-08-17
- **Evaluation window** (opened once, at the very end): 2026-08-17 → 2026-09-17

## Final result

Final agent = **R4**: Double DQN, reward ×100 with a turnover penalty, ensemble of 5 seeds (mean of Q-values).

| Agent (eval window, 10 episodes) | Portfolio return | Excess vs market | Trades | Max drawdown |
|---|---|---|---|---|
| **R4 (final)** | **+11.0 % ± 2.0 %** | −10.2 % | 9 | −7.0 % |
| B1, DQN baseline (mean of 3 seeds) | +2.0 % | −19.2 % | 44 | — |
| Buy & Hold | +21.1 % | 0 % | 0 | −7.7 % |
| Flat (cash) | 0.0 % | −21.1 % | 0 | 0 % |
| Random | +8.7 % ± 11.2 % | −12.4 % | 594 | −13.6 % |

The eval month was strongly bullish (+21 %) and no agent beats the market. R4 beats Flat, Random and the B1 seed average.
The gap with B1 is within the seed uncertainty measured on validation, so it is not significant.
The ± std only reflects the random initial position of `evaluate_agent`. Leave-one-out ensembles of 4 seeds range from +0.5 % to +20.8 %.

Deliverable: [`eval/evaluation_results.csv`](eval/evaluation_results.csv). Comparisons: [`eval/reporting/`](eval/reporting/).

## Method

Every change was tested one variable at a time, on 3 seeds (5 for the final candidates), and compared **on validation only**.
Selection rules were written down before each round.

- [`EXPERIMENTS.md`](EXPERIMENTS.md): every run (baseline, rounds 1 to 5, robustness checks, final evaluation), including the failed ones.
- [`DECISIONS.md`](DECISIONS.md): every decision with its alternatives and evidence.

Both journals are written in French.

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 and the pinned dependencies are installed from `uv.lock`:

```bash
uv sync
```

Market data is downloaded from the public Binance API on first use and cached in `data/`.

## Reproduce

```bash
# Trivial baselines (Random / Buy & Hold / Flat) on validation
uv run python scripts/run_baselines.py --split val

# Train the final configuration (one process per seed)
uv run python scripts/train.py --config configs/r4_ddqn_scale100.json --seeds 0 1 2 3 4

# Analyse and compare runs on validation
uv run python scripts/analyze_run.py runs/r4_ddqn_scale100
uv run python scripts/compare.py runs/baseline_dqn runs/r4_ddqn_scale100

# Final evaluation on the eval window (writes eval/evaluation_results.csv)
uv run python scripts/evaluate.py --run runs/r4_ddqn_scale100 --seeds 0 1 2 3 4 --confirm

# Reporting only (B1, baselines, per-seed and leave-one-out results, figure)
uv run python scripts/report_test.py
```

`evaluate.py` requires `--confirm` because it opens the evaluation window.

## Layout

```
src/rl_trading/
  config.py      dates, splits, positions, fees
  data.py        download, validation, features, train/val/eval splits
  env.py         environment factory and reward shaping (scale, turnover penalty)
  agents/        DQN, Double DQN, PPO
  ensemble.py    seed ensemble (mean of Q-values)
  train.py       training loop
  evaluate.py    evaluate_agent from the course notebook (unchanged), rollout metrics
  baselines.py   Random, Buy & Hold, Flat
  plotting.py    learning curves, positions, equity curves
scripts/         command-line entry points (see above)
configs/         one JSON per experiment
eval/            final results and reporting
```
