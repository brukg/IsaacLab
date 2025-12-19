#!/usr/bin/env python3
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to analyze and match observation spaces between expert dataset and Isaac Lab environment.

This script helps identify observation dimension mismatches and provides options to:
1. Analyze the discrepancy
2. Create a mapping/padding to match dimensions
3. Generate a compatible expert dataset

Usage:
    # Analyze the mismatch
    python match_observations.py --task Isaac-Velocity-Flat-H1-v0 --expert_dataset expert.npz --analyze

    # Create a matched dataset (with padding/truncation)
    python match_observations.py --task Isaac-Velocity-Flat-H1-v0 --expert_dataset expert.npz --output matched_expert.npz --mode pad
"""

import argparse
import numpy as np
import torch
import sys

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Match expert dataset observations to Isaac Lab environment.")
parser.add_argument("--task", type=str, required=True, help="Isaac Lab task name")
parser.add_argument("--expert_dataset", type=str, required=True, help="Path to expert dataset")
parser.add_argument("--output", type=str, default=None, help="Output path for matched dataset")
parser.add_argument("--analyze", action="store_true", help="Only analyze the mismatch, don't create output")
parser.add_argument(
    "--mode",
    type=str,
    default="pad",
    choices=["pad", "truncate", "zero_pad"],
    help="How to handle dimension mismatch: 'pad' (repeat last values), 'truncate' (cut extra), 'zero_pad' (pad with zeros)",
)
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments for analysis")

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
import isaaclab_tasks  # noqa: F401


def load_expert_dataset(path):
    """Load expert dataset and return observations."""
    print(f"[INFO] Loading expert dataset from: {path}")
    try:
        data = np.load(path, allow_pickle=False)
    except:
        data = np.load(path, allow_pickle=True)

    if "observations" not in data:
        print(f"[ERROR] Dataset does not contain 'observations' key!")
        print(f"Available keys: {list(data.keys())}")
        sys.exit(1)

    obs = data["observations"]
    print(f"[INFO] Expert observations shape: {obs.shape}")
    print(f"[INFO] Expert observations dtype: {obs.dtype}")
    return obs


def analyze_environment(task_name, num_envs=1):
    """Analyze Isaac Lab environment observation space."""
    print(f"\n[INFO] Analyzing Isaac Lab environment: {task_name}")

    # Create environment
    device = args_cli.device if args_cli.device is not None else "cuda:0"
    env_cfg = parse_env_cfg(task_name, device=device, num_envs=num_envs)
    env = gym.make(task_name, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)

    # Get observations
    obs_dict = env.get_observations()

    print(f"\n[INFO] Isaac Lab observation groups:")
    total_obs_dim = 0
    for key, value in obs_dict.items():
        dim = value.shape[-1]
        total_obs_dim += dim
        print(f"  - {key}: {dim} dimensions")

    print(f"\n[INFO] Total Isaac Lab observation dimension: {total_obs_dim}")

    # Close environment
    env.close()

    return total_obs_dim, obs_dict


def create_mapping(expert_obs, target_dim, mode="pad"):
    """Create a mapping from expert observations to target dimensions.

    Args:
        expert_obs: Expert observations [N, expert_dim]
        target_dim: Target observation dimension
        mode: How to handle mismatch ('pad', 'truncate', 'zero_pad')

    Returns:
        Matched observations [N, target_dim]
    """
    expert_dim = expert_obs.shape[-1]

    print(f"\n[INFO] Creating mapping:")
    print(f"  Expert dimension: {expert_dim}")
    print(f"  Target dimension: {target_dim}")
    print(f"  Mode: {mode}")

    if expert_dim == target_dim:
        print("[INFO] Dimensions already match! No transformation needed.")
        return expert_obs

    if expert_dim < target_dim:
        # Need to expand dimensions
        missing_dims = target_dim - expert_dim
        print(f"[INFO] Expert has {missing_dims} fewer dimensions than target")

        if mode == "pad":
            # Repeat the last column to fill missing dimensions
            last_col = expert_obs[:, -1:]
            padding = np.tile(last_col, (1, missing_dims))
            matched_obs = np.concatenate([expert_obs, padding], axis=-1)
            print(f"[INFO] Padded by repeating last value")

        elif mode == "zero_pad":
            # Pad with zeros
            padding = np.zeros((expert_obs.shape[0], missing_dims), dtype=expert_obs.dtype)
            matched_obs = np.concatenate([expert_obs, padding], axis=-1)
            print(f"[INFO] Padded with zeros")

        else:
            print(f"[ERROR] Cannot use mode '{mode}' when expert has fewer dimensions!")
            sys.exit(1)

    else:
        # Need to reduce dimensions
        extra_dims = expert_dim - target_dim
        print(f"[INFO] Expert has {extra_dims} extra dimensions")

        if mode == "truncate":
            # Keep only the first target_dim dimensions
            matched_obs = expert_obs[:, :target_dim]
            print(f"[INFO] Truncated to first {target_dim} dimensions")

        else:
            print(f"[ERROR] Cannot use mode '{mode}' when expert has more dimensions!")
            print(f"[HINT] Use --mode truncate")
            sys.exit(1)

    # Verify
    assert matched_obs.shape[-1] == target_dim, f"Failed to match dimensions!"
    print(f"[SUCCESS] Created matched observations with shape: {matched_obs.shape}")

    return matched_obs


def main():
    """Main function."""
    # Load expert dataset
    expert_obs = load_expert_dataset(args_cli.expert_dataset)
    expert_dim = expert_obs.shape[-1]

    # Analyze environment
    target_dim, obs_dict = analyze_environment(args_cli.task, args_cli.num_envs)

    # Show comparison
    print("\n" + "=" * 60)
    print("OBSERVATION DIMENSION COMPARISON")
    print("=" * 60)
    print(f"Expert dataset:     {expert_dim} dimensions")
    print(f"Isaac Lab env:      {target_dim} dimensions")
    print(f"Difference:         {abs(expert_dim - target_dim)} dimensions")

    if expert_dim == target_dim:
        print("\n✓ Dimensions match! No conversion needed.")
        sys.exit(0)
    elif expert_dim < target_dim:
        print(f"\n⚠ Expert dataset is MISSING {target_dim - expert_dim} dimensions")
        print(f"   Recommended mode: --mode pad or --mode zero_pad")
    else:
        print(f"\n⚠ Expert dataset has {expert_dim - target_dim} EXTRA dimensions")
        print(f"   Recommended mode: --mode truncate")

    # If analyze only, stop here
    if args_cli.analyze:
        print("\n[INFO] Analysis complete. Use --output to create a matched dataset.")
        return

    # Create matched dataset
    if args_cli.output is None:
        print("\n[ERROR] Please specify --output to create matched dataset")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("CREATING MATCHED DATASET")
    print("=" * 60)

    matched_obs = create_mapping(expert_obs, target_dim, mode=args_cli.mode)

    # Save matched dataset
    print(f"\n[INFO] Saving matched dataset to: {args_cli.output}")
    np.savez(args_cli.output, observations=matched_obs)

    # Verify the saved file
    print("[INFO] Verifying saved dataset...")
    verify_data = np.load(args_cli.output)
    print(f"[SUCCESS] Verified! Shape: {verify_data['observations'].shape}")

    print("\n" + "=" * 60)
    print("IMPORTANT NOTES")
    print("=" * 60)
    print("⚠ The matched dataset is an approximation!")
    print("")
    if expert_dim < target_dim:
        print("Missing dimensions were filled using the selected padding mode.")
        print("This may not accurately represent the true expert behavior.")
        print("")
        print("Recommended: Create a proper expert dataset using Isaac Lab:")
        print(f"  python create_example_dataset.py --task {args_cli.task} --num_samples 2000")
    else:
        print("Extra dimensions were removed.")
        print("Some information from the expert dataset was discarded.")

    print("\nYou can now train with:")
    print(f"  python train_amp_gail.py --task {args_cli.task} --expert_dataset {args_cli.output} ...")


if __name__ == "__main__":
    try:
        main()
    finally:
        # close sim app
        simulation_app.close()
