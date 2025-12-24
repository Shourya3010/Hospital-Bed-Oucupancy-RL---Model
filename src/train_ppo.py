from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from src.hospital_env import HospitalClusterEnv

def train_ppo():
    env = make_vec_env(lambda: HospitalClusterEnv(), n_envs=8)

    model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=512,
    gamma=0.98,
    gae_lambda=0.92,
    clip_range=0.15,
    ent_coef=0.01,
)


    print("\n=== Training PPO Agent ===")
    model.learn(total_timesteps=1_000_000)

    model.save("models/hospital_ppo.zip")
    print("\n=== PPO Model Saved ===")


if __name__ == "__main__":
    train_ppo()
