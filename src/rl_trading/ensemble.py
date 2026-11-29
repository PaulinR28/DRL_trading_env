"""Seed ensemble: aggregate the greedy decision of several trained agents.

DQN family: average Q-values over members, then argmax.
PPO: average action probabilities over members, then argmax.
Motivation: single checkpoints are unstable (tiny Q gaps, policy flips between episodes);
averaging independent seeds reduces that variance without retraining.
"""

import numpy as np
import torch


class EnsembleAgent:
    def __init__(self, agents):
        self.agents = agents

    def _scores(self, agent, state):
        state_tensor = torch.tensor(state, dtype=torch.float32, device=agent.device).unsqueeze(0)
        with torch.no_grad():
            if hasattr(agent, "q_network"):
                return agent.q_network(state_tensor).squeeze(0).cpu().numpy()
            probs, _ = agent.network(state_tensor)
            return probs.squeeze(0).cpu().numpy()

    def choose_action_eval(self, state):
        return int(np.argmax(np.mean([self._scores(a, state) for a in self.agents], axis=0)))
