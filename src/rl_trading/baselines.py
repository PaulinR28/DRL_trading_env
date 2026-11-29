"""Untrained reference agents: the bar any DRL agent must clear."""

from rl_trading.config import POSITIONS


class RandomAgent:
    """Same as the instruction notebook: uniform random position index."""

    def __init__(self, action_space):
        self.action_space = action_space

    def act(self, observation):
        return self.action_space.sample()

    def choose_action_eval(self, state):
        return self.act(state)


class ConstantPositionAgent:
    """Always targets the same position (returns its index in `positions`)."""

    def __init__(self, position, positions=POSITIONS):
        self.action = positions.index(position)

    def choose_action_eval(self, state):
        return self.action


def BuyAndHoldAgent(positions=POSITIONS):
    return ConstantPositionAgent(1, positions)


def FlatAgent(positions=POSITIONS):
    return ConstantPositionAgent(0, positions)
