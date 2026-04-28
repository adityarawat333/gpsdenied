import numpy as np
import gymnasium as gym
from gymnasium import spaces

# =====================================================
# Research-grade GNSS-denied drone RL environment
# Phase 2 upgraded version
# =====================================================

DT = 0.05
MAX_STEPS = 300
WORLD_SIZE = 20.0

GOAL_RADIUS = 1.0
COLLISION_RADIUS = 0.45

NUM_RAYS = 16
RAY_MAX_DIST = 8.0

G = 9.81
MAX_ACC = 3.0
MAX_VEL = 4.0
DRAG = 0.985


class DroneNavEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self):
        super().__init__()

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(4,),  # ax, ay, az_cmd, yaw_rate
            dtype=np.float32,
        )

        self.observation_space = spaces.Dict(
            {
                "depth": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(NUM_RAYS,),
                    dtype=np.float32,
                ),
                "state": spaces.Box(
                    low=-1.0,
                    high=1.0,
                    shape=(12,),
                    dtype=np.float32,
                ),
            }
        )

        self.curriculum_stage = 1
        self.reset()

    # =====================================================
    # Curriculum progression
    # =====================================================

    def set_curriculum_stage(self, stage):
        """
        Stage 1 → easy
        Stage 2 → medium
        Stage 3 → hard
        """
        self.curriculum_stage = stage

    # =====================================================
    # Reset
    # =====================================================

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.pos = np.random.uniform(1.0, 2.0, size=3)
        self.vel = np.zeros(3, dtype=np.float32)
        self.acc = np.zeros(3, dtype=np.float32)

        self.yaw = np.random.uniform(-np.pi, np.pi)
        self.steps = 0

        # ---------------------------------
        # Curriculum-based difficulty
        # ---------------------------------

        if self.curriculum_stage == 1:
            goal_range = (3.0, 5.0)
            num_obstacles = 1
            goal_radius = 1.2

        elif self.curriculum_stage == 2:
            goal_range = (5.0, 8.0)
            num_obstacles = 2
            goal_radius = 1.0

        else:
            goal_range = (7.0, 12.0)
            num_obstacles = 3
            goal_radius = 0.8

        self.goal_radius = goal_radius

        self.goal = np.random.uniform(
            goal_range[0],
            goal_range[1],
            size=3,
        )
        self.goal[2] = max(self.goal[2], 2.0)

        self.prev_dist = np.linalg.norm(
            self.goal - self.pos
        )

        # safer obstacle spawning
        self.obstacles = []

        for _ in range(num_obstacles):
            while True:
                obs = np.random.uniform(
                    3.0,
                    12.0,
                    size=3,
                )

                dist_to_start = np.linalg.norm(
                    obs - self.pos
                )

                dist_to_goal = np.linalg.norm(
                    obs - self.goal
                )

                # avoid impossible spawn
                if (
                    dist_to_start > 2.0
                    and dist_to_goal > 2.0
                ):
                    self.obstacles.append(obs)
                    break

        return self._get_obs(), {}

    # =====================================================
    # Depth simulation
    # =====================================================

    def _cast_rays(self):
        rays = np.ones(NUM_RAYS, dtype=np.float32)

        for i, obs in enumerate(self.obstacles):
            d = np.linalg.norm(obs - self.pos)

            if d < RAY_MAX_DIST:
                idx = i % NUM_RAYS
                rays[idx] = min(
                    rays[idx],
                    d / RAY_MAX_DIST,
                )

        noise = np.random.normal(
            0,
            0.01,
            size=NUM_RAYS,
        )

        rays = np.clip(
            rays + noise,
            0.0,
            1.0,
        )

        return rays.astype(np.float32)

    # =====================================================
    # Observation
    # =====================================================

    def _get_obs(self):
        depth = self._cast_rays()

        norm_pos = np.clip(
            self.pos / WORLD_SIZE,
            -1,
            1,
        )

        norm_vel = np.clip(
            self.vel / MAX_VEL,
            -1,
            1,
        )

        yaw_vec = np.array([
            np.cos(self.yaw),
            np.sin(self.yaw),
            0.0,
        ])

        goal_dir = self.goal - self.pos
        goal_dir = goal_dir / (
            np.linalg.norm(goal_dir) + 1e-6
        )

        state = np.concatenate([
            norm_pos,
            norm_vel,
            yaw_vec,
            goal_dir,
        ]).astype(np.float32)

        return {
            "depth": depth,
            "state": state,
        }

    # =====================================================
    # Safety checks
    # =====================================================

    def _collision(self):
        for obs in self.obstacles:
            if np.linalg.norm(
                self.pos - obs
            ) < COLLISION_RADIUS:
                return True
        return False

    def _out_of_bounds(self):
        return (
            np.any(self.pos < 0.0)
            or np.any(self.pos > WORLD_SIZE)
        )

    # =====================================================
    # Reward function
    # =====================================================

    def _reward(self):
        dist = np.linalg.norm(
            self.goal - self.pos
        )

        reward = 0.0

        # ---------------------------------
        # Strong progress reward
        # ---------------------------------

        progress = self.prev_dist - dist
        reward += progress * 35.0

        # ---------------------------------
        # Heading alignment reward
        # ---------------------------------

        direction = self.goal - self.pos

        desired_yaw = np.arctan2(
            direction[1],
            direction[0],
        )

        yaw_error = np.abs(
            desired_yaw - self.yaw
        )

        yaw_error = min(
            yaw_error,
            2 * np.pi - yaw_error,
        )

        reward -= yaw_error * 0.025

        # ---------------------------------
        # Smooth motion penalty
        # ---------------------------------

        reward -= np.linalg.norm(
            self.acc
        ) * 0.03

        # ---------------------------------
        # Velocity penalty
        # ---------------------------------

        reward -= np.linalg.norm(
            self.vel
        ) * 0.015

        # ---------------------------------
        # Hover stagnation penalty
        # ---------------------------------

        if progress < 0.01:
            reward -= 0.6

        # ---------------------------------
        # Near obstacle penalty
        # ---------------------------------

        nearest_obs = min([
            np.linalg.norm(
                self.pos - obs
            )
            for obs in self.obstacles
        ])

        if nearest_obs < 1.0:
            reward -= 1.0

        # ---------------------------------
        # SUCCESS
        # ---------------------------------

        if dist < self.goal_radius:
            return 500.0, True

        # ---------------------------------
        # COLLISION
        # ---------------------------------

        if self._collision():
            return -250.0, True

        # ---------------------------------
        # OUT OF BOUNDS
        # ---------------------------------

        if self._out_of_bounds():
            return -150.0, True

        self.prev_dist = dist

        return reward, False

    # =====================================================
    # Physics step
    # =====================================================

    def step(self, action):
        action = np.clip(
            action,
            -1.0,
            1.0,
        )

        desired_acc = np.array([
            action[0],
            action[1],
            action[2],
        ]) * MAX_ACC

        wind = np.random.normal(
            0,
            0.05,
            size=3,
        )

        self.acc = desired_acc + wind

        self.vel += self.acc * DT

        # gravity
        self.vel[2] -= G * DT * 0.08

        # drag
        self.vel *= DRAG

        # saturation
        self.vel = np.clip(
            self.vel,
            -MAX_VEL,
            MAX_VEL,
        )

        self.pos += self.vel * DT

        # yaw update
        self.yaw += action[3] * DT

        self.steps += 1

        reward, terminated = self._reward()

        truncated = (
            self.steps >= MAX_STEPS
        )

        return (
            self._get_obs(),
            float(reward),
            terminated,
            truncated,
            {},
        )


if __name__ == "__main__":
    env = DroneNavEnv()

    obs, _ = env.reset()

    for _ in range(20):
        action = env.action_space.sample()

        obs, reward, done, trunc, _ = env.step(
            action
        )

        print("reward:", reward)

        if done or trunc:
            break