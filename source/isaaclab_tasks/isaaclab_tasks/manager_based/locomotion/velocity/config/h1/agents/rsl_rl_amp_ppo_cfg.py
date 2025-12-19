# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL PPO configuration for H1 AMP mimic task.

This configuration matches the network architecture and hyperparameters used in
loco-mujoco AMP training to ensure compatibility with exported checkpoints.
"""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class H1AMPMimicPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO runner configuration for H1 AMP mimic task.

    This configuration is designed to match loco-mujoco's network architecture
    and training hyperparameters for loading pre-trained checkpoints.

    Key differences from standard H1 config:
    - Network architecture: [512, 256] instead of [512, 256, 128]
    - Activation: tanh instead of elu
    - Lower init_noise_std: 0.2 instead of 1.0
    - Lower learning rate: 6e-5 instead of 1e-3
    - Observation normalization enabled (required for checkpoint compatibility)
    """

    num_steps_per_env = 24
    max_iterations = 10000
    save_interval = 100
    experiment_name = "h1_amp_mimic"

    # Policy network configuration
    # CRITICAL: Must match loco-mujoco architecture
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.2,  # Match loco-mujoco
        actor_obs_normalization=True,  # Required for checkpoint loading
        critic_obs_normalization=True,  # Required for checkpoint loading
        actor_hidden_dims=[512, 256],  # Match loco-mujoco (NOT [512, 256, 128])
        critic_hidden_dims=[512, 256],  # Match loco-mujoco (NOT [512, 256, 128])
        activation="tanh",  # Match loco-mujoco (NOT elu)
    )

    # PPO algorithm configuration
    # Match loco-mujoco hyperparameters
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=0.5,
        use_clipped_value_loss=True,
        clip_param=0.1,  # Match loco-mujoco
        entropy_coef=0.0,  # Match loco-mujoco
        num_learning_epochs=4,  # Match loco-mujoco
        num_mini_batches=32,  # Match loco-mujoco
        learning_rate=6e-5,  # Match loco-mujoco (much lower than standard)
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=0.75,  # Match loco-mujoco
    )
