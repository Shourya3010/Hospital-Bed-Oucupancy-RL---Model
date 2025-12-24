import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from src.hospital_env import HospitalClusterEnv


def simulate():
    env = HospitalClusterEnv()
    model = PPO.load("models/hospital_ppo.zip")

    obs, _ = env.reset()

    occ_list = []
    backlog_list = []

    for day in range(100):
        action, _ = model.predict(obs)
        obs, reward, terminated, truncated, info = env.step(action)

        # FIXED: occupancy = number of active patients
        occ_list.append(len(env.patients))
        backlog_list.append(env.backlog)

        if terminated or truncated:
            break

    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(occ_list, label="Occupancy (Patients in Beds)")
    plt.plot(backlog_list, label="Backlog (Waiting Patients)")
    plt.xlabel("Days")
    plt.ylabel("Count")
    plt.title("Hospital Simulation using PPO Policy")
    plt.legend()
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    simulate()
