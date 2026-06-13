import gymnasium as gym
from gymnasium import spaces
import numpy as np
from parking_env import ParkingEnv
import parking_env
import pygame


def get_keyboard_action():
    keys = pygame.key.get_pressed()
    action = np.array([0.0, 0.0], dtype=np.float32)
    if keys[pygame.K_w]:
        action[1] = 1.0 /2
    if keys[pygame.K_s]:
        action[1] = -1.0 /2
    if keys[pygame.K_a]:
        action[0] = 1.0
    if keys[pygame.K_d]:
        action[0] = -1.0
    if keys[pygame.K_x]:
        action[0] *= 0.5
    if keys[pygame.K_SPACE]:
        action[1]=0
    return action

env = ParkingEnv()
pygame.init()

FILE_NAME="demo_data_reverse_park.npz"
exist=True
if exist==True:
    data=np.load(FILE_NAME)
    all_obs = data["observations"]
    all_actions = data["actions"]
else:
    all_obs = np.array([], dtype=np.float32)
    all_actions = np.array([], dtype=np.float32)
success_count=0

while success_count<1:

    episode_obs = []
    episode_actions = []

    obs, _ = env.reset()
    prev_v=None

    done = False

    while not done:
        action = get_keyboard_action()
        obs_copy=obs.copy()
        if prev_v==None:
            prev_v=obs_copy[4]
        
        

        obs, reward, terminated, truncated, info = env.step(action)

        if action[1] != 0 or terminated or (prev_v!=0 and action[1]==0):
            episode_obs.append(obs_copy.copy())
            episode_actions.append(action.copy())
            if terminated or (prev_v!=0 and action[1]==0):
                for t in range(9):
                    episode_obs.append(obs_copy.copy())
                    episode_actions.append(action.copy())     
                
        prev_v=obs[4]
        env.render()

        done = terminated or truncated

    if info["is_success"]:
        response=input("save the episode?(Y/N)")
        if (response =="Y" or response=="y"):
            if len(all_obs)==0:
                all_obs=episode_obs.copy()
                all_actions=episode_actions.copy()
            else:
                all_obs=np.concatenate((all_obs, episode_obs), axis=0)
                all_actions=np.concatenate((all_actions, episode_actions), axis=0)

            print("Episode Saved")
            success_count+=1
        else:
            print("Episode Discarded")
    else:
        print("Episode Discarded")

np.savez(
    FILE_NAME,
    observations=np.array(all_obs),
    actions=np.array(all_actions)
)

print("save demo_data")

