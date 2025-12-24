import numpy as np
import gymnasium as gym
from gymnasium import spaces
from src.cluster_stats import get_cluster_stats


class HospitalClusterEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, max_beds=100, seed=42):
        super().__init__()

        self.rng = np.random.default_rng(seed)
        self.max_beds = max_beds
        self.base_max_beds = max_beds
        self.day = 0

        stats, df = get_cluster_stats()
        self.cluster_mean_los = stats["mean"]
        self.cluster_dist = df["cluster"].value_counts(normalize=True).to_dict()

        # Actions:
        # 0 = normal
        # 1 = expedite discharge
        # 2 = add beds
        self.action_space = spaces.Discrete(3)

        # Observations: occupancy %, backlog %
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(2,), dtype=np.float32
        )

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.day = 0
        self.max_beds = self.base_max_beds
        self.patients = []
        self.backlog = 0

        # start at ~50% occupancy
        for _ in range(self.max_beds // 2):
            self.patients.append(self._sample_los())

        return self._get_obs(), {}

    def _sample_los(self):
        cluster = self.rng.choice(
            list(self.cluster_dist.keys()),
            p=list(self.cluster_dist.values())
        )
        return max(1, int(self.cluster_mean_los[cluster]))

    def step(self, action):
        reward = 0

        # ---- arrivals ----
        arrivals = self.rng.poisson(4 + self.backlog * 0.05)
        for _ in range(arrivals):
            if len(self.patients) < self.max_beds:
                self.patients.append(self._sample_los())
            else:
                self.backlog += 1

        # ---- actions ----
        if action == 1:  # expedite discharge
            reward -= 1
            for _ in range(3):
                if self.patients:
                    self.patients.pop()

        elif action == 2:  # add beds
            reward -= 2
            self.max_beds += 5

        # ---- natural discharge ----
        self.patients = [p - 1 for p in self.patients if p - 1 > 0]

        # ---- admit backlog ----
        while self.backlog > 0 and len(self.patients) < self.max_beds:
            self.patients.append(self._sample_los())
            self.backlog -= 1

        occupancy = len(self.patients)
        occ_ratio = occupancy / self.max_beds

        # ---- reward shaping ----
        reward += (1 - occ_ratio) * 20          # free beds good
        reward -= self.backlog * 0.5            # backlog bad

        self.day += 1
        terminated = self.day >= 60
        truncated = False

        return self._get_obs(), reward, terminated, truncated, {}

    def _get_obs(self):
        return np.array(
            [
                len(self.patients) / self.max_beds,
                self.backlog / 100.0
            ],
            dtype=np.float32
        )
