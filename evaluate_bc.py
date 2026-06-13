import torch
from torch.utils.data import Dataset
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from parking_env import ParkingEnv
from bc_model import BCPolicy
import pygame


APPEND_NAME="_reverse_park"

data = np.load("demo_data"+APPEND_NAME+".npz")
obs = data["observations"]
actions = data["actions"]
obs_dim = obs.shape[1]
action_dim = actions.shape[1]
model = BCPolicy(obs_dim, action_dim)
model.load_state_dict(torch.load("bc_policy"+APPEND_NAME+".pth"))
model.eval()

env = ParkingEnv()
obs, _ = env.reset()
pygame.init()
num_simulate=0
num_success=0
num_low_success=0

while num_simulate < 100:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
    obs_tensor = torch.tensor(obs,dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        action = model(obs_tensor)

    action = action.squeeze(0).numpy()
    print(action)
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
