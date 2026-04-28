import torch
import torch.nn as nn
from torch.distributions import Normal
from typing import Optional, Tuple

# Research-grade upgraded model.py
# Matched to upgraded env.py
# Observation:
#   depth -> (16 rays)
#   state -> (12 dim)
# Action:
#   [ax, ay, az_cmd, yaw_rate]
# PPO-ready Actor-Critic architecture


# --------------------------------------------------
# Orthogonal initialization (important for PPO)
# --------------------------------------------------

def init_layer(layer, std=1.0, bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


# --------------------------------------------------
# Depth Encoder (for ray-based depth sensing)
# --------------------------------------------------

class RayEncoder(nn.Module):
    def __init__(self, num_rays=16, out_dim=128):
        super().__init__()

        self.net = nn.Sequential(
            init_layer(nn.Linear(num_rays, 128)),
            nn.ReLU(),
            init_layer(nn.Linear(128, 128)),
            nn.ReLU(),
            init_layer(nn.Linear(128, out_dim)),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


# --------------------------------------------------
# State Encoder
# state = [pos(3), vel(3), yaw_vec(3), goal_dir(3)]
# total = 12 dims
# --------------------------------------------------

class StateEncoder(nn.Module):
    def __init__(self, state_dim=12, out_dim=128):
        super().__init__()

        self.net = nn.Sequential(
            init_layer(nn.Linear(state_dim, 128)),
            nn.ReLU(),
            init_layer(nn.Linear(128, 128)),
            nn.ReLU(),
            init_layer(nn.Linear(128, out_dim)),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


# --------------------------------------------------
# Main Actor-Critic Network
# --------------------------------------------------

class DroneActorCritic(nn.Module):
    def __init__(
        self,
        num_rays=16,
        state_dim=12,
        action_dim=4,
        hidden_dim=256,
    ):
        super().__init__()

        # Separate encoders
        self.depth_encoder = RayEncoder(
            num_rays=num_rays,
            out_dim=128,
        )

        self.state_encoder = StateEncoder(
            state_dim=state_dim,
            out_dim=128,
        )

        # Fusion trunk
        self.trunk = nn.Sequential(
            init_layer(nn.Linear(256, hidden_dim)),
            nn.Tanh(),
            init_layer(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
        )

        # Actor head (mean)
        self.actor_mean = nn.Sequential(
            init_layer(nn.Linear(hidden_dim, 128)),
            nn.Tanh(),
            init_layer(nn.Linear(128, action_dim), std=0.01),
        )

        # Learnable log std
        self.actor_log_std = nn.Parameter(
            torch.ones(1, action_dim) * -0.5
        )

        # Critic head
        self.critic = nn.Sequential(
            init_layer(nn.Linear(hidden_dim, 128)),
            nn.Tanh(),
            init_layer(nn.Linear(128, 1), std=1.0),
        )

    # ----------------------------------------------
    # Shared feature extractor
    # ----------------------------------------------

    def encode(self, depth, state):
        depth_feat = self.depth_encoder(depth)
        state_feat = self.state_encoder(state)

        fused = torch.cat([depth_feat, state_feat], dim=-1)
        features = self.trunk(fused)
        return features

    # ----------------------------------------------
    # Critic only
    # ----------------------------------------------

    def get_value(self, depth, state):
        features = self.encode(depth, state)
        value = self.critic(features)
        return value.squeeze(-1)

    # ----------------------------------------------
    # PPO action + value
    # ----------------------------------------------

    def get_action_and_value(
        self,
        depth,
        state,
        action: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:

        features = self.encode(depth, state)

        # bounded action mean
        mean = torch.tanh(self.actor_mean(features))

        log_std = self.actor_log_std.expand_as(mean)
        std = torch.exp(log_std)

        dist = Normal(mean, std)

        if action is None:
            action = dist.sample()
            action = torch.clamp(action, -1.0, 1.0)

        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(features).squeeze(-1)

        return action, log_prob, entropy, value

    # ----------------------------------------------
    # Inference helper for ROS2 deployment
    # ----------------------------------------------

    def act(self, depth, state):
        with torch.no_grad():
            action, _, _, _ = self.get_action_and_value(
                depth,
                state,
            )
        return action

    # ----------------------------------------------
    # Forward shortcut
    # ----------------------------------------------

    def forward(self, depth, state):
        return self.get_action_and_value(depth, state)


# --------------------------------------------------
# Quick test
# --------------------------------------------------

if __name__ == "__main__":
    model = DroneActorCritic()

    batch_size = 4

    fake_depth = torch.randn(batch_size, 16)
    fake_state = torch.randn(batch_size, 12)

    action, log_prob, entropy, value = model(
        fake_depth,
        fake_state,
    )

    print("Action shape:", action.shape)
    print("Log prob shape:", log_prob.shape)
    print("Entropy shape:", entropy.shape)
    print("Value shape:", value.shape)
