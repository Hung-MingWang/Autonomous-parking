import torch
from torch.utils.data import Dataset
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from bc_model import BCPolicy

class ParkingDataset(Dataset):

    def __init__(self, obs, actions):

        self.obs = torch.tensor(
            obs,
            dtype=torch.float32
        )

        self.actions = torch.tensor(
            actions,
            dtype=torch.float32
        )

    def __len__(self):
        return len(self.obs)

    def __getitem__(self, idx):
        return self.obs[idx], self.actions[idx]


APPEND_NAME="_reverse_park"

data = np.load("demo_data"+APPEND_NAME+".npz")

obs = data["observations"]
actions = data["actions"]
dataset = ParkingDataset(obs, actions)
loader = DataLoader(dataset,batch_size=256,shuffle=True)

obs_dim = obs.shape[1]
action_dim = actions.shape[1]

model = BCPolicy(obs_dim, action_dim)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

EPOCHS = 1000

for epoch in range(EPOCHS):
    epoch_loss = 0
    for batch_obs, batch_actions in loader:
        pred_actions = model(batch_obs)
        loss = criterion(pred_actions, batch_actions)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    print(epoch, epoch_loss / len(loader))

torch.save(model.state_dict(), "bc_policy"+APPEND_NAME+".pth")
