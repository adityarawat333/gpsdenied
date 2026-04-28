import numpy as np
import torch
import time
from typing import Dict, List, Optional, Tuple

# Research-grade upgraded utils.py
# Updated for:
# - new env.py (depth + state dict observations)
# - new model.py (separate encoders)
# - new train.py (stable PPO)
# - GAE
# - PPO minibatches
# - safer logging
# - cleaner visualization support


# ==================================================
# ROLLOUT BUFFER
# ==================================================

class RolloutBuffer:
    """
    Research-grade PPO rollout buffer.

    Stores:
    - depth observations
    - state observations
    - actions
    - log probabilities
    - rewards
    - dones
    - values
    - advantages
    - returns
    """

    def __init__(
        self,
        n_steps: int,
        n_envs: int,
        depth_shape,
        state_dim: int,
        action_dim: int,
        device: torch.device,
        gamma: float = 0.99,
        lam: float = 0.95,
    ):
        self.n_steps = n_steps
        self.n_envs = n_envs
        self.device = device
        self.gamma = gamma
        self.lam = lam

        self.depths = torch.zeros(
            (n_steps, n_envs, *depth_shape),
            dtype=torch.float32,
            device=device,
        )

        self.states = torch.zeros(
            (n_steps, n_envs, state_dim),
            dtype=torch.float32,
            device=device,
        )

        self.actions = torch.zeros(
            (n_steps, n_envs, action_dim),
            dtype=torch.float32,
            device=device,
        )

        self.log_probs = torch.zeros(
            (n_steps, n_envs),
            dtype=torch.float32,
            device=device,
        )

        self.rewards = torch.zeros(
            (n_steps, n_envs),
            dtype=torch.float32,
            device=device,
        )

        self.dones = torch.zeros(
            (n_steps, n_envs),
            dtype=torch.float32,
            device=device,
        )

        self.values = torch.zeros(
            (n_steps, n_envs),
            dtype=torch.float32,
            device=device,
        )

        self.advantages = torch.zeros(
            (n_steps, n_envs),
            dtype=torch.float32,
            device=device,
        )

        self.returns = torch.zeros(
            (n_steps, n_envs),
            dtype=torch.float32,
            device=device,
        )

        self.ptr = 0

    def reset(self):
        self.ptr = 0

    def add(
        self,
        depth: torch.Tensor,
        state: torch.Tensor,
        action: torch.Tensor,
        log_prob: torch.Tensor,
        reward: torch.Tensor,
        done: torch.Tensor,
        value: torch.Tensor,
    ):
        idx = self.ptr

        self.depths[idx] = depth
        self.states[idx] = state
        self.actions[idx] = action
        self.log_probs[idx] = log_prob
        self.rewards[idx] = reward
        self.dones[idx] = done
        self.values[idx] = value

        self.ptr += 1

    def compute_returns_and_advantages(
        self,
        last_value: torch.Tensor,
        last_done: torch.Tensor,
    ):
        """
        Generalized Advantage Estimation (GAE)
        Critical for stable PPO.
        """

        gae = torch.zeros_like(last_value)

        for t in reversed(range(self.n_steps)):
            if t == self.n_steps - 1:
                next_non_terminal = 1.0 - last_done
                next_value = last_value
            else:
                next_non_terminal = 1.0 - self.dones[t + 1]
                next_value = self.values[t + 1]

            delta = (
                self.rewards[t]
                + self.gamma * next_value * next_non_terminal
                - self.values[t]
            )

            gae = (
                delta
                + self.gamma
                * self.lam
                * next_non_terminal
                * gae
            )

            self.advantages[t] = gae

        self.returns = self.advantages + self.values

    def get_minibatches(self, batch_size: int):
        """
        PPO shuffled minibatches.
        Very important for stable training.
        """

        total = self.n_steps * self.n_envs

        def flatten(x):
            return x.reshape(total, *x.shape[2:])

        depths = flatten(self.depths)
        states = flatten(self.states)
        actions = flatten(self.actions)
        log_probs = self.log_probs.reshape(total)
        advantages = self.advantages.reshape(total)
        returns = self.returns.reshape(total)

        indices = torch.randperm(total, device=self.device)

        for start in range(0, total, batch_size):
            end = start + batch_size
            mb_idx = indices[start:end]

            yield (
                depths[mb_idx],
                states[mb_idx],
                actions[mb_idx],
                log_probs[mb_idx],
                advantages[mb_idx],
                returns[mb_idx],
            )


# ==================================================
# LOGGER
# ==================================================

class Logger:
    """
    Clean PPO logger.
    Tracks:
    - reward
    - success rate
    - losses
    - entropy
    """

    def __init__(self):
        self.episode_rewards: List[float] = []
        self.success_rate_history: List[float] = []
        self.update_history: List[Dict] = []

        self._episode_buffer: List[float] = []
        self._success_buffer: List[bool] = []
        self.start_time = time.time()

    def log_step(
        self,
        reward: float,
        done: bool,
        info: Optional[dict] = None,
    ):
        self._episode_buffer.append(reward)

        if done:
            total_reward = sum(self._episode_buffer)
            self.episode_rewards.append(total_reward)

            success = False
            if info is not None:
                success = info.get("success", False)

            self._success_buffer.append(success)
            self._episode_buffer = []

    def log_update(self, update: int, stats: Dict):
        mean_reward = (
            np.mean(self.episode_rewards[-100:])
            if self.episode_rewards else 0.0
        )

        success_rate = (
            np.mean(self._success_buffer[-100:])
            if self._success_buffer else 0.0
        )

        self.success_rate_history.append(success_rate)
        self.update_history.append(stats)

        elapsed = time.time() - self.start_time

        print(
            f"Update {update:04d} | "
            f"Reward: {mean_reward:.2f} | "
            f"Success: {success_rate:.2%} | "
            f"Policy Loss: {stats.get('policy_loss', 0):.4f} | "
            f"Value Loss: {stats.get('value_loss', 0):.4f} | "
            f"Entropy: {stats.get('entropy', 0):.4f} | "
            f"Time: {elapsed:.0f}s"
        )


# ==================================================
# OBSERVATION HELPER
# ==================================================

def obs_to_tensors(
    obs: Dict,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Converts gym observation dict → tensors.
    Used in evaluation + ROS2 inference.
    """

    depth = torch.tensor(
        obs["depth"],
        dtype=torch.float32,
        device=device,
    )

    state = torch.tensor(
        obs["state"],
        dtype=torch.float32,
        device=device,
    )

    if depth.ndim == 1:
        depth = depth.unsqueeze(0)
        state = state.unsqueeze(0)

    return depth, state


# ==================================================
# OPTIONAL PLOTTING
# ==================================================

def moving_average(values, window=50):
    if len(values) < window:
        return values

    return np.convolve(
        values,
        np.ones(window) / window,
        mode="valid",
    )
