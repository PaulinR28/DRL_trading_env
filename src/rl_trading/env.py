"""TradingEnv factory with the notebook parameters.

Facts checked in gym_trading_env 0.3.5 source (environments.py):
- initial_position='random' by default, drawn with the *global* np.random (not env.reset(seed)).
- max_episode_duration='max' by default: one episode = the whole DataFrame, start at row 0.
  With an int, each reset starts at a random row and truncates after that many steps.
- Trades execute at the current candle's close, then the env moves to the next candle.
- terminated (done) = portfolio value <= 0 ; truncated = end of data (or max duration).
- Importing gym_trading_env sets warnings.filterwarnings("error"): any warning raises.
"""

import gymnasium as gym
import numpy as np
import gym_trading_env  # noqa: F401  (registers "TradingEnv")
import pandas as pd

from rl_trading.config import BORROW_INTEREST_RATE, POSITIONS, TRADING_FEES


def prepare_env_data(frame):
    # TradingEnv stores history dates without timezone information.
    # Keep UTC clock times while matching that format for save_for_render().
    frame = frame.copy()
    frame.index = pd.to_datetime(frame.index, utc=True).tz_localize(None)
    if "date_close" in frame.columns:
        frame["date_close"] = pd.to_datetime(frame["date_close"], utc=True).dt.tz_localize(None)
    return frame


def make_env(df, positions=POSITIONS, verbose=0, **kwargs):
    """Build a TradingEnv on `df`; extra kwargs (windows, max_episode_duration, reward_function...)
    are forwarded to TradingEnv."""
    return gym.make(
        "TradingEnv",
        name="BTCUSD",
        df=prepare_env_data(df),
        positions=positions,
        trading_fees=TRADING_FEES,
        borrow_interest_rate=BORROW_INTEREST_RATE,
        verbose=verbose,
        **kwargs,
    )


def make_reward_function(turnover_penalty=0.0, scale=1.0):
    """Training reward = scale * (log portfolio return - turnover_penalty * |position change|).

    Only used for the TRAINING env: validation/evaluation keep the default reward, and the
    submission metrics (portfolio/market return) never depend on the reward function.
    """
    def reward_function(history):
        r = np.log(history["portfolio_valuation", -1] / history["portfolio_valuation", -2])
        r -= turnover_penalty * abs(history["position", -1] - history["position", -2])
        return scale * r
    return reward_function
