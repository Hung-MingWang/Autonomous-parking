import numpy as np

FILE_NAME="demo_data_reverse_park.npz"
data=np.load(FILE_NAME)
all_obs = data["observations"]
all_actions = data["actions"]
prev_v=0
for i in range(len(all_actions)):
    if i ==0:
        prev_v=all_obs[i][4]
        continue
    if prev_v

np.savez(
    FILE_NAME,
    observations=np.array(all_obs),
    actions=np.array(all_actions)
)

print("save demo_data")
