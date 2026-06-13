import torch
from torch import nn

from stable_baselines3 import PPO
from stable_baselines3 import TD3
from stable_baselines3.common.monitor import Monitor

from parking_env import ParkingEnv
from bc_model import BCPolicy


def transfer_bc_to_td3(bc_model, td3_model):
    td3_actor = td3_model.policy.actor.mu

    td3_actor[0].weight.data.copy_(bc_model.net[0].weight.data)
    td3_actor[0].bias.data.copy_(bc_model.net[0].bias.data)
    td3_actor[2].weight.data.copy_(bc_model.net[2].weight.data)
    td3_actor[2].bias.data.copy_(bc_model.net[2].bias.data)
    td3_actor[4].weight.data.copy_(bc_model.net[4].weight.data)
    td3_actor[4].bias.data.copy_(bc_model.net[4].bias.data)

    print("BC weights transferred successfully.")


def main():

    env = Monitor(ParkingEnv())

    # --------------------------------------------------
    # 載入 BC 模型
    # --------------------------------------------------

    bc_model = BCPolicy(
        obs_dim=15,
        action_dim=2
    )

    bc_model.load_state_dict(
        torch.load(
            "bc_policy_reverse_park_tanh.pth",
            map_location="cpu"
        )
    )

    bc_model.eval()

    # --------------------------------------------------
    # 建立 PPO
    # --------------------------------------------------

    model = TD3( "MlpPolicy", env,
        learning_rate=1e-5,
        buffer_size=100000,
        batch_size=256,
        learning_starts=0,
        policy_kwargs=dict(
            net_arch=[128,128]
        ),
        verbose=1,
        action_noise=None
    )
    transfer_bc_to_td3(bc_model, model)

    # --------------------------------------------------
    # 先存一份初始化後的 PPO
    # --------------------------------------------------

    model.save(
        "td3_initialized_from_bc"
    )

    print("Initial TD3 saved.")
    model.learn(total_timesteps=50000)
    model.save("td3_parking_from_bc")
    print("Training completed.")


if __name__ == "__main__":
    main()
