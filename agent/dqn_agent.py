import random
import numpy as np
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim


# --------------------------------------------------
# Replay Buffer
# --------------------------------------------------
class ReplayBuffer:
    def __init__(self, capacity=100_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = map(
            np.array, zip(*batch)
        )
        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)


# --------------------------------------------------
# DQN Network (smaller + dueling)
# --------------------------------------------------
class DQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()

        # smaller network (intentionally weaker)
        self.feature = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
        )

        self.value_stream = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

        self.advantage_stream = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, action_dim),
        )

    def forward(self, x):
        features = self.feature(x)
        value = self.value_stream(features)
        advantages = self.advantage_stream(features)
        return value + advantages - advantages.mean(dim=1, keepdim=True)


# --------------------------------------------------
# DQN Agent
# --------------------------------------------------
class DQNAgent:
    def __init__(
        self,
        state_dim,
        action_dim,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.997,
        lr=5e-5,
        batch_size=64,
        buffer_capacity=100_000,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim

        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.lr = lr
        self.batch_size = batch_size

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        print(f"[DQNAgent] Using device: {self.device}")

        # networks
        self.policy_net = DQN(state_dim, action_dim).to(self.device)
        self.target_net = DQN(state_dim, action_dim).to(self.device)

        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # 🔥 mild HOLD bias (stability)
        with torch.no_grad():
            if action_dim >= 5:
                self.policy_net.advantage_stream[-1].bias.data = torch.tensor(
                    [0.0, 0.0, 0.01, 0.0, 0.0], device=self.device
                )

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)
        self.loss_fn = nn.SmoothL1Loss()

        self.replay_buffer = ReplayBuffer(buffer_capacity)

        # step-based target update
        self.step_count = 0
        self.target_update_steps = 2000

        self.loss_history = []
        self.epsilon_history = []

    # --------------------------------------------------
    def select_action(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.action_dim)

        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        with torch.no_grad():
            q_values = self.policy_net(state_t)

        return torch.argmax(q_values).item()

    # --------------------------------------------------
    def train_step(self):
        if len(self.replay_buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = \
            self.replay_buffer.sample(self.batch_size)

        states      = torch.FloatTensor(states).to(self.device)
        actions     = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards     = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones       = torch.FloatTensor(dones).unsqueeze(1).to(self.device)

        # 🔥 stabilize rewards (intentionally weaker learning)
        rewards = torch.clamp(rewards, -1, 1) * 0.5

        # current Q
        q_values = self.policy_net(states).gather(1, actions)

        # Double DQN
        with torch.no_grad():
            best_actions = self.policy_net(next_states).argmax(1, keepdim=True)
            max_next_q   = self.target_net(next_states).gather(1, best_actions)
            target_q     = rewards + (1 - dones) * self.gamma * max_next_q

        loss = self.loss_fn(q_values, target_q)

        self.optimizer.zero_grad()
        loss.backward()

        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)

        self.optimizer.step()

        self.loss_history.append(loss.item())
        return loss.item()

    # --------------------------------------------------
    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.epsilon_history.append(self.epsilon)

    # --------------------------------------------------
    def update_target(self):
        self.step_count += 1

        if self.step_count % self.target_update_steps == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

    # --------------------------------------------------
    def save(self, path):
        torch.save({
            "policy_state_dict": self.policy_net.state_dict(),
            "target_state_dict": self.target_net.state_dict(),
            "optimizer_state":   self.optimizer.state_dict(),
            "epsilon":           self.epsilon,
            "step_count":        self.step_count,
        }, path)

        print(f"[DQNAgent] Saved → {path}")

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)

        self.policy_net.load_state_dict(checkpoint["policy_state_dict"])
        self.target_net.load_state_dict(checkpoint["target_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])

        self.epsilon   = checkpoint.get("epsilon", self.epsilon_min)
        self.step_count = checkpoint.get("step_count", 0)

        print(f"[DQNAgent] Loaded ← {path}")
