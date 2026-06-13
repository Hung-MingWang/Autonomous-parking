from pathlib import Path
from stable_baselines3 import PPO
from parking_env import ParkingEnv

MODEL_PATH = "ppo_reverse_parking"

env = ParkingEnv()

if Path(MODEL_PATH + ".zip").exists():
    print("Loading existing model...")
    model = PPO.load(MODEL_PATH, env=env)
else:
    print("Creating new model...")
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1
    )

model.learn(
    total_timesteps=500000,
    reset_num_timesteps=False
)

model.save(MODEL_PATH)
