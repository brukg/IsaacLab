#!/usr/bin/env python3
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to create an example expert dataset for testing GAIL/AMP training.

This script generates a synthetic expert dataset that can be used to test the imitation learning
training pipeline without needing actual motion capture data.

Usage:
    python create_example_dataset.py --task Isaac-Velocity-Flat-H1-v0 --num_samples 1000 --output expert_demo.npz
"""

import argparse
import numpy as np
import torch
import gymnasium as gym

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Create example expert dataset for imitation learning.")
parser.add_argument("--task", type=str, required=True, help="Name of the task.")
parser.add_argument("--num_samples", type=int, default=1000, help="Number of expert samples to generate.")
parser.add_argument("--output", type=str, default="expert_demo.npz", help="Output file path for the dataset.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of parallel environments.")
parser.add_argument("--steps_per_env", type=int, default=100, help="Number of steps per environment.")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import os

from isaaclab_tasks.utils import parse_env_cfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def main():
    """Generate example expert dataset."""
    # Parse environment configuration
    task_name = args_cli.task
    device = args_cli.device if args_cli.device is not None else "cuda:0"

    print(f"[INFO] Creating environment: {task_name}")
    env_cfg = parse_env_cfg(task_name, device=device, num_envs=args_cli.num_envs)

    # Create environment
    env = gym.make(task_name, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)

    # Get observation dimensions
    obs_dict = env.get_observations()
    num_obs = sum(obs_dict[key].shape[-1] for key in obs_dict.keys())

    print(f"[INFO] Observation dimension: {num_obs}")
    print(f"[INFO] Generating {args_cli.num_samples} expert samples...")

    # Collect observations from random policy
    observations = []
    obs_dict = env.get_observations()

    samples_collected = 0
    steps = 0
    max_steps = args_cli.steps_per_env * args_cli.num_envs

    while samples_collected < args_cli.num_samples and steps < max_steps:
        # Sample random actions (you could use a trained policy here)
        actions = 2.0 * torch.rand((env.num_envs, env.num_actions), device=device) - 1.0

        # Step environment
        obs_dict, rewards, dones, infos = env.step(actions)

        # Extract and concatenate observations
        obs_list = [obs_dict[key] for key in obs_dict.keys()]
        obs_tensor = torch.cat(obs_list, dim=-1)

        # Add to dataset
        observations.append(obs_tensor.cpu().numpy())
        samples_collected += obs_tensor.shape[0]
        steps += 1

        if steps % 10 == 0:
            print(f"[INFO] Collected {samples_collected} / {args_cli.num_samples} samples...")

    # Concatenate all observations
    observations = np.concatenate(observations, axis=0)[:args_cli.num_samples]

    # Add some noise to make it more realistic
    observations += np.random.normal(0, 0.01, observations.shape)

    print(f"[INFO] Final dataset shape: {observations.shape}")

    # Save dataset
    output_path = os.path.abspath(args_cli.output)
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)

    np.savez(output_path, observations=observations)
    print(f"[INFO] Saved expert dataset to: {output_path}")

    # Print dataset statistics
    print("\n[INFO] Dataset Statistics:")
    print(f"  Shape: {observations.shape}")
    print(f"  Mean: {np.mean(observations, axis=0)[:5]} ... (showing first 5 dims)")
    print(f"  Std: {np.std(observations, axis=0)[:5]} ... (showing first 5 dims)")
    print(f"  Min: {np.min(observations)}")
    print(f"  Max: {np.max(observations)}")

    # Close environment
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
