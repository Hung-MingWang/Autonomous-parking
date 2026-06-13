import torch
from torch import nn

from stable_baselines3 import PPO
from stable_baselines3 import TD3
from stable_baselines3.common.monitor import Monitor

from parking_env import ParkingEnv
from bc_model import BCPolicy


def transfer_bc_to_ppo(bc_model, ppo_model):
    """
    將 BC actor 權重複製到 PPO actor
    """

    policy_net = ppo_model.policy.mlp_extractor.policy_net

    # BC hidden layer 1
    policy_net[0].weight.data.copy_(
        bc_model.net[0].weight.data
    )
    policy_net[0].bias.data.copy_(
        bc_model.net[0].bias.data
    )

    # BC hidden layer 2
    policy_net[2].weight.data.copy_(
        bc_model.net[2].weight.data
    )
    policy_net[2].bias.data.copy_(
        bc_model.net[2].bias.data
    )

    # BC output layer -> PPO action_net
    ppo_model.policy.action_net.weight.data.copy_(
        bc_model.net[4].weight.data
    )
    ppo_model.policy.action_net.bias.data.copy_(
        bc_model.net[4].bias.data
    )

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
            "bc_policy_reverse_park.pth",
            map_location="cpu"
        )
    )

    bc_model.eval()

    # --------------------------------------------------
    # 建立 PPO
    # --------------------------------------------------

    ppo_model = PPO( "MlpPolicy", env,

        learning_rate=2e-5,
        n_steps=2048,
        batch_size=64,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.0,

        verbose=1,

        policy_kwargs=dict(
            activation_fn=nn.ReLU,
            net_arch=dict(pi=[128, 128], vf=[128, 128]),
            log_std_init=-3.0,
        ),

        tensorboard_log="./logs/"
    )

    # 權重轉移
    transfer_bc_to_ppo(bc_model,ppo_model)

    # --------------------------------------------------
    # 先存一份初始化後的 PPO
    # --------------------------------------------------

    ppo_model.save(
        "ppo_initialized_from_bc"
    )

    print("Initial PPO saved.")

    # --------------------------------------------------
    # PPO 微調
    # --------------------------------------------------

    ppo_model.learn(
        total_timesteps=300000,
        tb_log_name="ppo_from_bc",
        reset_num_timesteps=False
    )

    # --------------------------------------------------
    # 儲存結果
    # --------------------------------------------------

    ppo_model.save(
        "ppo_parking_from_bc"
    )

    print("Training completed.")


if __name__ == "__main__":
    main()
