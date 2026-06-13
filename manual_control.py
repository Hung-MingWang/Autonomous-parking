import gymnasium as gym
from gymnasium import spaces
import numpy as np
from parking_env import ParkingEnv
import parking_env
import pygame

env = ParkingEnv()
obs, _ = env.reset()
pygame.init()
count=0
reward_total=0
running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
    keys = pygame.key.get_pressed()
    action = np.array([0.0, 0.0], dtype=np.float32)
    if keys[pygame.K_w]:
        action[1] = 1.0
    if keys[pygame.K_s]:
        action[1] = -1.0
    if keys[pygame.K_a]:
        action[0] = 1.0
    if keys[pygame.K_d]:
        action[0] = -1.0
    if keys[pygame.K_x]:
        action[0] *= 0.5
    if keys[pygame.K_SPACE]:
        if env.v==0:
            action[1]=0
        else:
            action[1] = max(-env.v, -1) if env.v >= 0 else min(-env.v, 1)

    obs, reward, terminated, truncated, info = env.step(action)
    distance , heading, v = (info["distance"], obs[2], info["v"])
    front_d , left_d, right_d, back_d = obs[7], obs[10], obs[11], obs[12]
    reward_total+=reward
    if count%25==0:
        print(f"{round(distance,2)}, {round(heading,2)}, {round(v,2)} ")
        print(f"front_d={round(front_d,2)}, left_d={round(left_d,2)}, right_d={round(right_d,2)}, back_d={round(back_d,2)}")
        #print(f"reward={round(reward,3)}")
    count=(count+1)%25
    if abs(reward) > 10:
        print(f"reward={reward}, reward_total={reward_total}")
        reward_total=0
    env.render()

    if terminated or truncated:
        obs, _ = env.reset()
