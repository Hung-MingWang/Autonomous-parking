from stable_baselines3 import PPO
from stable_baselines3 import TD3
from parking_env import ParkingEnv
from torch import nn

env = ParkingEnv()



model = TD3(
    "MlpPolicy",
    env,
    policy_kwargs=dict(
        net_arch=[128,128]
    )
)

print(model.policy.actor)
