import os
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam

from env import DroneNavEnv
from model import DroneActorCritic
from utils import RolloutBuffer


CONFIG = {
    "total_steps": 500_000,
    "num_envs": 4,
    "n_steps": 512,
    "batch_size": 128,
    "ppo_epochs": 4,

    "gamma": 0.99,
    "gae_lambda": 0.95,

    "clip_coef": 0.2,
    "vf_coef": 0.5,

    # LOWER entropy now → more exploitation
    "ent_coef": 0.0001,

    "max_grad_norm": 0.5,
    "learning_rate": 3e-4,

    "save_interval": 25,

    "checkpoint_path": "policy.pth",
    "best_checkpoint_path": "best_policy.pth",

    "device": "cpu",

    # early stopping
    "target_success_rate": 0.70,
}


def stack_obs(obs_list, device):
    depth = torch.tensor(
        np.stack([o["depth"] for o in obs_list]),
        dtype=torch.float32,
        device=device,
    )

    state = torch.tensor(
        np.stack([o["state"] for o in obs_list]),
        dtype=torch.float32,
        device=device,
    )

    return depth, state


def make_envs(num_envs):
    return [DroneNavEnv() for _ in range(num_envs)]


def evaluate(model, device, episodes=10):
    model.eval()

    env = DroneNavEnv()
    success = 0
    rewards_all = []

    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        total_reward = 0

        while not done:
            depth = torch.tensor(
                obs["depth"],
                dtype=torch.float32,
                device=device
            ).unsqueeze(0)

            state = torch.tensor(
                obs["state"],
                dtype=torch.float32,
                device=device
            ).unsqueeze(0)

            with torch.no_grad():
                action = model.act(depth, state)

            obs, reward, terminated, truncated, _ = env.step(
                action.squeeze(0).cpu().numpy()
            )

            total_reward += reward
            done = terminated or truncated

            if terminated and reward > 0:
                success += 1

        rewards_all.append(total_reward)

    success_rate = success / episodes
    avg_reward = np.mean(rewards_all)

    print("\nEvaluation Results")
    print(f"Success Rate: {success_rate:.2f}")
    print(f"Average Reward: {avg_reward:.2f}")

    model.train()

    return success_rate, avg_reward


def ppo_update(model, optimizer, buffer, cfg):
    pg_losses = []
    vf_losses = []
    entropies = []

    adv = buffer.advantages.reshape(-1)
    adv_mean = adv.mean()
    adv_std = adv.std() + 1e-8

    for _ in range(cfg["ppo_epochs"]):
        for (
            depths,
            states,
            actions,
            old_log_probs,
            advantages,
            returns,
        ) in buffer.get_minibatches(cfg["batch_size"]):

            advantages = (advantages - adv_mean) / adv_std

            _, new_log_probs, entropy, values = model.get_action_and_value(
                depths,
                states,
                actions,
            )

            ratio = (new_log_probs - old_log_probs).exp()

            pg_loss_1 = -advantages * ratio
            pg_loss_2 = -advantages * torch.clamp(
                ratio,
                1.0 - cfg["clip_coef"],
                1.0 + cfg["clip_coef"],
            )

            pg_loss = torch.max(pg_loss_1, pg_loss_2).mean()

            value_loss = F.mse_loss(values, returns)
            entropy_loss = entropy.mean()

            loss = (
                pg_loss
                + cfg["vf_coef"] * value_loss
                - cfg["ent_coef"] * entropy_loss
            )

            optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                cfg["max_grad_norm"]
            )

            optimizer.step()

            pg_losses.append(pg_loss.item())
            vf_losses.append(value_loss.item())
            entropies.append(entropy_loss.item())

    return {
        "policy_loss": np.mean(pg_losses),
        "value_loss": np.mean(vf_losses),
        "entropy": np.mean(entropies),
    }


def train():
    cfg = CONFIG
    device = torch.device(cfg["device"])

    print("\nStarting Research-Grade PPO Training")
    print("Device:", device)

    envs = make_envs(cfg["num_envs"])

    sample_obs, _ = envs[0].reset()

    num_rays = sample_obs["depth"].shape[0]
    state_dim = sample_obs["state"].shape[0]

    model = DroneActorCritic(
        num_rays=num_rays,
        state_dim=state_dim,
        action_dim=4,
    ).to(device)

    optimizer = Adam(
        model.parameters(),
        lr=cfg["learning_rate"],
        eps=1e-5,
    )

    buffer = RolloutBuffer(
        n_steps=cfg["n_steps"],
        n_envs=cfg["num_envs"],
        depth_shape=(num_rays,),
        state_dim=state_dim,
        action_dim=4,
        device=device,
        gamma=cfg["gamma"],
        lam=cfg["gae_lambda"],
    )

    obs_list = [env.reset()[0] for env in envs]
    current_depth, current_state = stack_obs(obs_list, device)

    updates = cfg["total_steps"] // (
        cfg["n_steps"] * cfg["num_envs"]
    )

    best_success_rate = -1.0

    for update in range(1, updates + 1):
        buffer.reset()

        for _ in range(cfg["n_steps"]):
            with torch.no_grad():
                actions, log_probs, _, values = model.get_action_and_value(
                    current_depth,
                    current_state,
                )

            next_obs_list = []
            rewards = []
            dones = []

            for i, env in enumerate(envs):
                obs, reward, terminated, truncated, _ = env.step(
                    actions[i].cpu().numpy()
                )

                done = terminated or truncated

                rewards.append(reward)
                dones.append(float(done))

                if done:
                    obs, _ = env.reset()

                next_obs_list.append(obs)

            rewards_t = torch.tensor(
                rewards,
                dtype=torch.float32,
                device=device,
            )

            dones_t = torch.tensor(
                dones,
                dtype=torch.float32,
                device=device,
            )

            buffer.add(
                current_depth,
                current_state,
                actions,
                log_probs,
                rewards_t,
                dones_t,
                values,
            )

            current_depth, current_state = stack_obs(
                next_obs_list,
                device,
            )

        with torch.no_grad():
            last_value = model.get_value(
                current_depth,
                current_state,
            )

        buffer.compute_returns_and_advantages(
            last_value,
            dones_t,
        )

        stats = ppo_update(
            model,
            optimizer,
            buffer,
            cfg,
        )

        print(
            f"Update {update} | "
            f"Policy Loss: {stats['policy_loss']:.4f} | "
            f"Value Loss: {stats['value_loss']:.4f} | "
            f"Entropy: {stats['entropy']:.4f}"
        )

        if update % cfg["save_interval"] == 0:
            torch.save(
                model.state_dict(),
                cfg["checkpoint_path"],
            )

            print("\nCheckpoint saved")

            success_rate, avg_reward = evaluate(
                model,
                device,
            )

            # BEST MODEL SAVING
            if success_rate > best_success_rate:
                best_success_rate = success_rate

                torch.save(
                    model.state_dict(),
                    cfg["best_checkpoint_path"],
                )

                print(
                    f"NEW BEST MODEL SAVED "
                    f"(Success Rate: {success_rate:.2f})"
                )

            # EARLY STOPPING
            if success_rate >= cfg["target_success_rate"]:
                print(
                    "\nEarly stopping triggered "
                    f"(Success Rate reached {success_rate:.2f})"
                )
                break

    torch.save(
        model.state_dict(),
        cfg["checkpoint_path"],
    )

    print("\nFinal model saved")

    print(
        f"\nBest Success Rate Achieved: "
        f"{best_success_rate:.2f}"
    )


if __name__ == "__main__":
    train()