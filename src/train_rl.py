import random
from src.hospital_env import HospitalClusterEnv

def run_random_policy(episodes=5):
    env = HospitalClusterEnv()

    for ep in range(episodes):
        obs, _ = env.reset()
        total = 0

        done = False
        truncated = False

        while not done and not truncated:
            action = random.choice([0, 1, 2])
            obs, reward, done, truncated, info = env.step(action)
            total += reward

        print(f"Episode {ep+1}: total_reward={total:.2f}")

if __name__ == "__main__":
    run_random_policy()
