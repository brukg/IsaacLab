# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for RSL-RL Depth CNN + RNN for H1 navigation - DEPTH CAMERA ONLY."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlActorCriticDepthCNNRecurrentCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class H1NavigationDepthCNNRNNRunnerCfg(RslRlOnPolicyRunnerCfg):
    """Runner configuration for H1 navigation with DEPTH CAMERA + RNN."""

    num_steps_per_env = 24
    max_iterations = 2000
    save_interval = 50
    experiment_name = "h1_navigation_depth_rnn"

    # Observation groups: actor uses proprio+depth, critic uses proprio+depth
    obs_groups = {
        "policy": ["proprio", "depth"],
        "critic": ["proprio", "depth"],
    }

    policy = RslRlActorCriticDepthCNNRecurrentCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        # CNN configs use defaults from __post_init__ (16, 32 channels with 5x3 kernels)
        # This matches the non-RNN depth CNN configuration
        # RNN configuration
        rnn_type="lstm",
        rnn_hidden_dim=256,
        rnn_num_layers=1,
    )

    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
