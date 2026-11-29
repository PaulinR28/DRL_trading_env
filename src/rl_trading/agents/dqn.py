"""DQN and Double DQN agents, following the TD3 (Session 2) conventions.

Additions vs TD3 (needed for the project, logic unchanged):
- choose_action_eval: greedy action, required by evaluate_agent.
- last_q_mean: mean Q(s, a) of the last batch, logged to diagnose Q-value overestimation.
"""

import random
from collections import deque
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class DQNetwork(nn.Module):
    def __init__(self, state_size, n_actions, hidden_size=64):
        super(DQNetwork, self).__init__()

        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, n_actions)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class DQNAgent:
    def __init__(self, lr=0.0001, gamma=0.99, epsilon=1.0, epsilon_decay=0.99, epsilon_min=0.01,
                 state_size=7, n_actions=5, batch_size=64, target_update_freq=250,
                 replay_buffer_size=50000, hidden_size=64):
        """DQN agent for TradingEnv (state = features + dynamic position features)."""

        # DQN hyperparameters
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq

        # Environment parameters
        self.state_size = state_size
        self.n_actions = n_actions

        # Device: tiny MLP + batch 64 -> CPU is faster than MPS/GPU transfer overhead
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Online and target Q-networks
        self.q_network = DQNetwork(state_size, n_actions, hidden_size=hidden_size).to(self.device)
        self.target_q_network = deepcopy(self.q_network).to(self.device).eval()

        # Step counter for target network updates
        self.step_count = 0

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.lr)
        self.criterion = nn.MSELoss()
        self.replay_buffer = deque(maxlen=replay_buffer_size)

        # Diagnostics
        self.last_q_mean = None

    def _greedy_action(self, state):
        state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.q_network(state_tensor)
        return torch.argmax(q_values).item()

    def choose_action(self, state):
        """Epsilon-greedy action selection (training)."""
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        return self._greedy_action(state)

    def choose_action_eval(self, state):
        """Greedy action selection (evaluation): pure exploitation, no exploration."""
        return self._greedy_action(state)

    def store_experience(self, state, action, reward, next_state, done):
        """Store experience in the replay buffer."""
        self.replay_buffer.append((state, action, reward, next_state, done))

    def sample_experiences(self):
        """Sample a mini-batch of experiences from the replay buffer."""
        batch = random.sample(list(self.replay_buffer), self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return np.array(states), np.array(actions), np.array(rewards), np.array(next_states), np.array(dones)

    def _to_tensors(self):
        states, actions, rewards, next_states, dones = self.sample_experiences()
        return (
            torch.tensor(states, dtype=torch.float32, device=self.device),       # (B, state_size)
            torch.tensor(actions, dtype=torch.long, device=self.device),         # (B,)
            torch.tensor(rewards, dtype=torch.float32, device=self.device),      # (B,)
            torch.tensor(next_states, dtype=torch.float32, device=self.device),  # (B, state_size)
            torch.tensor(dones, dtype=torch.float32, device=self.device),        # (B,)
        )

    def compute_target(self, reward_tensor, next_state_tensor, done_tensor):
        """DQN target: r + gamma * (1 - done) * max_a' Q_target(s', a')."""
        with torch.no_grad():
            next_q = self.target_q_network(next_state_tensor).max(dim=1)[0]  # (B,)
            return reward_tensor + (1.0 - done_tensor) * self.gamma * next_q

    def train_step(self):
        """One update from the replay buffer using the target network."""
        if len(self.replay_buffer) < self.batch_size:
            return None

        state_tensor, action_tensor, reward_tensor, next_state_tensor, done_tensor = self._to_tensors()

        # Q(s, a) for the actions actually taken
        current_q = self.q_network(state_tensor).gather(1, action_tensor.unsqueeze(1)).squeeze(-1)  # (B,)
        target_q = self.compute_target(reward_tensor, next_state_tensor, done_tensor)

        loss = self.criterion(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Hard update of the target network every target_update_freq gradient steps
        self.step_count += 1
        if self.step_count % self.target_update_freq == 0:
            self.target_q_network.load_state_dict(self.q_network.state_dict())

        self.last_q_mean = current_q.mean().item()
        return loss.item()

    def decay_epsilon(self):
        """Multiplicative decay, called once per episode (TD3 convention)."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save_model(self, path):
        torch.save(self.q_network.state_dict(), path)

    def load_model(self, path):
        self.q_network.load_state_dict(torch.load(path, map_location=self.device))
        self.target_q_network.load_state_dict(self.q_network.state_dict())


class DoubleDQNAgent(DQNAgent):
    """DDQN: the ONLINE network selects a', the TARGET network evaluates it."""

    def compute_target(self, reward_tensor, next_state_tensor, done_tensor):
        with torch.no_grad():
            next_actions = torch.argmax(self.q_network(next_state_tensor), dim=1, keepdim=True)    # (B, 1)
            next_q = self.target_q_network(next_state_tensor).gather(1, next_actions).squeeze(-1)  # (B,)
            return reward_tensor + (1.0 - done_tensor) * self.gamma * next_q
