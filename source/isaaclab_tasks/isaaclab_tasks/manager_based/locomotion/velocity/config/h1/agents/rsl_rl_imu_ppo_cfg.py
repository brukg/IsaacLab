# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class H1RoughIMUPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 12  # Reduced for higher reactivity (was 24)
    max_iterations = 3000
    save_interval = 50
    experiment_name = "h1_rough_imu"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=True,  # Enabled for stable IMU processing
        critic_obs_normalization=True,  # Enabled for stable value estimation
        actor_hidden_dims=[256, 256, 128],  # Reduced first layer for faster inference
        critic_hidden_dims=[256, 256, 128],  # Reduced first layer for faster inference
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.02,  # Increased for better exploration of recovery behaviors (was 0.01)
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=2.0e-3,  # Increased for faster adaptation (was 1.0e-3)
        schedule="adaptive",
        gamma=0.97,  # Reduced for shorter-term focus on stability (was 0.99)
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class H1FlatIMUPPORunnerCfg(H1RoughIMUPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.max_iterations = 3000
        self.experiment_name = "h1_flat_imu"
        self.policy.actor_hidden_dims = [128, 128, 128]
        self.policy.critic_hidden_dims = [128, 128, 128]
