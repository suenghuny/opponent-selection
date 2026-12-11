"""Clipped PPO over complete, role-balanced learner decision trajectories."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from games.spiel import Decision


@dataclass(frozen=True)
class PPOConfig:
    widths: tuple[int, int]
    learning_rate: float
    gamma: float
    gae_lambda: float
    clip_ratio: float
    entropy_coef: float
    value_coef: float
    max_grad_norm: float
    optimizer_epochs: int
    minibatch_size: int


class ActorCritic(nn.Module):
    def __init__(self, features: int, actions: int, widths: tuple[int, int]):
        super().__init__()
        first, second = widths
        self.body = nn.Sequential(nn.Linear(features, first), nn.Tanh(),
                                  nn.Linear(first, second), nn.Tanh())
        self.actor = nn.Linear(second, actions)
        self.critic = nn.Linear(second, 1)

    def forward(self, features, legal_mask):
        hidden = self.body(features)
        logits = self.actor(hidden).masked_fill(~legal_mask, -torch.inf)
        return torch.distributions.Categorical(logits=logits), self.critic(hidden).squeeze(-1)

    @torch.no_grad()
    def sample(self, decision: Decision, rng: np.random.Generator):
        distribution, value = self(torch.from_numpy(decision.features),
                                   torch.from_numpy(decision.legal_mask))
        probabilities = distribution.probs.numpy().astype(np.float64)
        action = int(rng.choice(len(probabilities), p=probabilities / probabilities.sum()))
        return action, float(distribution.log_prob(torch.tensor(action))), float(value)

    def act(self, decision: Decision, rng: np.random.Generator) -> int:
        return self.sample(decision, rng)[0]


@dataclass(frozen=True)
class Step:
    decision: Decision
    action: int
    log_prob: float
    value: float


def terminal_gae(values, terminal_reward: float, gamma: float, gae_lambda: float):
    """Apply one discount per learner decision, bootstrapping terminal states at zero."""
    advantages = np.empty(len(values), dtype=np.float32)
    next_value = 0.0
    advantage = 0.0
    reward = terminal_reward
    for index in range(len(values) - 1, -1, -1):
        value = values[index]
        delta = reward + gamma * next_value - value
        advantage = delta + gamma * gae_lambda * advantage
        advantages[index] = advantage
        next_value, reward = value, 0.0
    return advantages


def update(model, optimizer, trajectories, config: PPOConfig, rng: np.random.Generator):
    steps, advantages = [], []
    for trajectory, terminal_reward in trajectories:
        steps.extend(trajectory)
        advantages.extend(terminal_gae([step.value for step in trajectory], terminal_reward,
                                       config.gamma, config.gae_lambda))
    if not steps:
        raise RuntimeError("A PPO iteration requires learner decisions")

    features = torch.from_numpy(np.stack([step.decision.features for step in steps]))
    masks = torch.from_numpy(np.stack([step.decision.legal_mask for step in steps]))
    actions = torch.tensor([step.action for step in steps])
    old_log_probs = torch.tensor([step.log_prob for step in steps])
    advantages = torch.tensor(advantages, dtype=torch.float32)
    returns = advantages + torch.tensor([step.value for step in steps])
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

    for _ in range(config.optimizer_epochs):
        order = rng.permutation(len(steps))
        for start in range(0, len(steps), config.minibatch_size):
            indices = order[start:start + config.minibatch_size]
            distribution, values = model(features[indices], masks[indices])
            ratio = (distribution.log_prob(actions[indices]) - old_log_probs[indices]).exp()
            clipped = ratio.clamp(1 - config.clip_ratio, 1 + config.clip_ratio)
            policy_loss = -torch.minimum(ratio * advantages[indices],
                                         clipped * advantages[indices]).mean()
            value_loss = (values - returns[indices]).square().mean()
            loss = (policy_loss + config.value_coef * value_loss
                    - config.entropy_coef * distribution.entropy().mean())
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite PPO loss")
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
