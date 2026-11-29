"""PPO agent, following the TD6 (Session 5) conventions.

Additions vs TD6 (logic unchanged): hidden_size parameter, choose_action_eval (argmax of the
policy), entropy returned by update() for diagnostics, save_model/load_model.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class ActorCriticNetwork(nn.Module):
    def __init__(self, state_size, n_actions, hidden_size=128):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_size, n_actions)
        self.critic = nn.Linear(hidden_size, 1)

    def forward(self, x):
        features = self.shared(x)
        action_probs = torch.softmax(self.actor(features), dim=-1)
        state_value = self.critic(features)
        return action_probs, state_value


class PPOAgent:
    def __init__(self, lr=3e-4, gamma=0.99, state_size=7, n_actions=5, gae_lambda=0.95,
                 entropy_beta=0.01, clip_epsilon=0.2, ppo_epochs=10, batch_size=64, hidden_size=128):

        # Hyperparameters
        self.lr = lr
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.entropy_beta = entropy_beta
        self.clip_epsilon = clip_epsilon
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size

        # Environment parameters
        self.state_size = state_size
        self.n_actions = n_actions

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.network = ActorCriticNetwork(state_size, n_actions, hidden_size).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
        self.reset_memory()

    def reset_memory(self):
        """Clear rollout buffers."""
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.dones = []
        self.log_probs = []

    def choose_action(self, state):
        """Sample an action from the current (stochastic) policy -> (action, value, log_prob)."""
        state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            probs, value = self.network(state_tensor)
        dist = torch.distributions.Categorical(probs=probs)
        action = dist.sample()
        return action.item(), value.item(), dist.log_prob(action).item()

    def choose_action_eval(self, state):
        """Deterministic evaluation: most probable action."""
        state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            probs, _ = self.network(state_tensor)
        return torch.argmax(probs).item()

    def value(self, state):
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            return self.network(state_tensor)[1].item()

    def store(self, state, action, reward, value, done, log_prob):
        """Store a transition; done marks termination OR time-limit truncation.

        The training loop adds the bootstrap value to time-limit rewards.
        """
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)
        self.log_probs.append(log_prob)

    def compute_gae(self, next_value):
        """Returns and advantages with Generalized Advantage Estimation."""
        rewards = np.array(self.rewards, dtype=np.float32)
        values = np.array(self.values + [next_value], dtype=np.float32)
        dones = np.array(self.dones, dtype=np.float32)

        T = len(rewards)
        returns = np.zeros(T, dtype=np.float32)
        advantages = np.zeros(T, dtype=np.float32)

        gae = 0.0
        for t in reversed(range(T)):
            delta = rewards[t] + self.gamma * values[t + 1] * (1.0 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1.0 - dones[t]) * gae
            advantages[t] = gae
            returns[t] = advantages[t] + values[t]

        return returns, advantages

    def update(self, next_value):
        """One PPO update (ppo_epochs passes of clipped-surrogate mini-batch updates)."""
        if len(self.states) == 0:
            return {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0}

        returns, advantages = self.compute_gae(next_value)

        states = torch.tensor(np.array(self.states), dtype=torch.float32, device=self.device)       # (N, state_size)
        actions = torch.tensor(np.array(self.actions), dtype=torch.int64, device=self.device)       # (N,)
        returns = torch.tensor(returns, dtype=torch.float32, device=self.device)                    # (N,)
        advantages = torch.tensor(advantages, dtype=torch.float32, device=self.device)              # (N,)
        old_log_probs = torch.tensor(np.array(self.log_probs), dtype=torch.float32, device=self.device)  # (N,)

        if advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        total_actor_loss = total_critic_loss = total_entropy = 0.0
        updates = 0
        for _ in range(self.ppo_epochs):
            indices = torch.randperm(len(states))
            for start in range(0, len(states), self.batch_size):
                idx = indices[start:start + self.batch_size]

                action_probs, values = self.network(states[idx])
                dist = torch.distributions.Categorical(action_probs)
                log_probs = dist.log_prob(actions[idx])
                entropy = dist.entropy().mean()

                # Clipped surrogate objective
                ratio = torch.exp(log_probs - old_log_probs[idx])
                surr1 = ratio * advantages[idx]
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages[idx]
                actor_loss = -torch.min(surr1, surr2).mean()
                critic_loss = F.mse_loss(values.squeeze(-1), returns[idx])

                loss = actor_loss + 0.5 * critic_loss - self.entropy_beta * entropy
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
                self.optimizer.step()

                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy += entropy.item()
                updates += 1

        self.reset_memory()
        return {"actor_loss": total_actor_loss / updates,
                "critic_loss": total_critic_loss / updates,
                "entropy": total_entropy / updates}

    def save_model(self, path):
        torch.save(self.network.state_dict(), path)

    def load_model(self, path):
        self.network.load_state_dict(torch.load(path, map_location=self.device))
