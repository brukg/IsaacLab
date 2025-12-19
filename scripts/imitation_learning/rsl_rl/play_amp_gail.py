#!/usr/bin/env python3
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a trained AMP/GAIL policy.

This script loads a trained policy from the imitation learning training and
visualizes the learned behavior in Isaac Lab.

Example usage:
    # Play trained AMP model
    python scripts/imitation_learning/rsl_rl/play_amp_gail.py \
        --task Isaac-Velocity-Flat-H1-v0 \
        --checkpoint logs/imitation_learning/AMP/Isaac-Velocity-Flat-H1-v0/.../model_1000.pt \
        --num_envs 16

    # Record video
    python scripts/imitation_learning/rsl_rl/play_amp_gail.py \
        --task Isaac-Velocity-Flat-H1-v0 \
        --checkpoint logs/.../model_1000.pt \
        --video \
        --video_length 500
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Play a trained AMP/GAIL policy.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during playback.")
parser.add_argument("--video_length", type=int, default=500, help="Length of the recorded video (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, required=True, help="Name of the task.")
parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained model checkpoint (.pt file).")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--real_time", action="store_true", default=False, help="Run in real-time, if possible.")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import os
import time
import torch

from rsl_rl.modules import ActorCritic

from isaaclab.utils.dict import print_dict

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg


def main():
    """Play with trained AMP/GAIL policy."""
    # Set device
    device = args_cli.device if args_cli.device is not None else "cuda:0"

    # Parse task configuration
    task_name = args_cli.task
    num_envs = args_cli.num_envs if args_cli.num_envs is not None else 16
    seed = args_cli.seed if args_cli.seed is not None else 42

    # Load environment configuration
    print(f"[INFO] Loading environment configuration for: {task_name}")
    env_cfg = parse_env_cfg(task_name, device=device, num_envs=num_envs)
    env_cfg.seed = seed

    # Create environment
    print(f"[INFO] Creating environment: {task_name}")
    env = gym.make(task_name, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # Wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(os.path.dirname(args_cli.checkpoint), "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording video during playback.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env)

    # Get observation and action dimensions
    obs_dict = env.get_observations()
    obs_groups = {"policy": list(obs_dict.keys()), "critic": list(obs_dict.keys())}
    num_obs = sum(obs_dict[key].shape[-1] for key in obs_dict.keys())
    num_actions = env.num_actions

    print(f"[INFO] Observation space: {num_obs}")
    print(f"[INFO] Action space: {num_actions}")

    # Create policy network
    print(f"[INFO] Creating actor-critic with obs_dim={num_obs}, action_dim={num_actions}")
    policy = ActorCritic(
        obs=obs_dict,
        obs_groups=obs_groups,
        num_actions=num_actions,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[512, 256],
        critic_hidden_dims=[512, 256],
        activation="tanh",
        init_noise_std=0.2,
    ).to(device)

    # Load checkpoint
    print(f"[INFO] Loading checkpoint from: {args_cli.checkpoint}")
    checkpoint = torch.load(args_cli.checkpoint, map_location=device, weights_only=False)

    # Load policy state dict
    policy.load_state_dict(checkpoint["policy_state_dict"])
    policy.eval()
    print(f"[INFO] Loaded model from iteration {checkpoint.get('iteration', 'unknown')}")

    # Get inference function
    policy_fn = policy.act_inference

    # Get simulation timestep
    dt = env_cfg.sim.dt * env_cfg.decimation

    print("[INFO] Starting playback...")
    print("[INFO] Press Ctrl+C to stop.")

    # Reset environment
    obs_dict = env.get_observations()
    timestep = 0

    # Simulate environment
    try:
        while simulation_app.is_running():
            start_time = time.time()

            # Run in inference mode
            with torch.inference_mode():
                # Get actions from policy
                actions = policy_fn(obs_dict)

                # Step environment
                obs_dict, rewards, dones, infos = env.step(actions)

                # Reset recurrent states for terminated episodes (if using recurrent policy)
                if hasattr(policy, "reset"):
                    policy.reset(dones)

            # Video recording
            if args_cli.video:
                timestep += 1
                # Exit after recording one video
                if timestep == args_cli.video_length:
                    print(f"[INFO] Recorded {timestep} steps. Exiting.")
                    break

            # Real-time delay
            if args_cli.real_time:
                elapsed = time.time() - start_time
                sleep_time = dt - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\n[INFO] Playback interrupted by user.")

    print("[INFO] Playback completed!")

    # Close environment
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
