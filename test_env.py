import gymnasium as gym
from gymnasium import spaces
import numpy as np
from parking_env import ParkingEnv

env = ParkingEnv()
obs, _ = env.reset()
done = False
while not done:
    action = env.action_space.sample()

    obs, reward, terminated, truncated, _ = env.step(action)

    env.render()

    done = terminated or truncated
