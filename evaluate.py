from stable_baselines3 import PPO
from stable_baselines3 import TD3
from parking_env import ParkingEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
import pygame

env = ParkingEnv()
model = PPO.load("ppo_reverse_parking")
obs, info = env.reset()
pygame.init()
num_simulate=0
num_success=0
num_low_success=0

while num_simulate < 100:

    action, _ = model.predict(obs, deterministic=True) 

    obs, reward, terminated, truncated, info = env.step(action)

    env.render()

    if terminated or truncated:
        num_simulate+=1
        if info["is_success"]:
            num_success+=1
        elif reward > 250:
            num_low_success+=1
        obs, _ = env.reset()

print("success rate = "+str((float)(num_success/num_simulate)) )
print("low success rate = "+str((float)((num_success+num_low_success)/num_simulate)) )
env.close()
pygame.quit()
