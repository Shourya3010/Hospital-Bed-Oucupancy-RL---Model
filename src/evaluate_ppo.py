from stable_baselines3 import PPO
from src.hospital_env import HospitalClusterEnv


def evaluate_ppo(episodes=5):
    env = HospitalClusterEnv()

    model = PPO.load("models/hospital_ppo.zip")

    for ep in range(episodes):
        obs, info = env.reset()
        done = False
        truncated = False
        total_reward = 0

        while not (done or truncated):
            action, _ = model.predict(obs)
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward

        print(f"Episode {ep+1}: total_reward = {total_reward:.2f}")


if __name__ == "__main__":
    evaluate_ppo()
