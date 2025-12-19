#!/usr/bin/env python3
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to convert loco-mujoco datasets to Isaac Lab compatible format.

This script converts loco-mujoco NPZ datasets (which may use pickle) to a format
compatible with Isaac Lab by re-saving without pickle.

Usage:
    python convert_loco_mujoco_dataset.py --input expert_traj.npz --output expert_traj_converted.npz
"""

import argparse
import sys
import warnings

# Suppress numpy deprecation warnings during conversion
warnings.filterwarnings("ignore", category=DeprecationWarning)

def main():
    parser = argparse.ArgumentParser(description="Convert loco-mujoco dataset to Isaac Lab format.")
    parser.add_argument("--input", type=str, required=True, help="Input NPZ file from loco-mujoco")
    parser.add_argument("--output", type=str, required=True, help="Output NPZ file for Isaac Lab")
    parser.add_argument("--show_keys", action="store_true", help="Show available keys in the dataset")
    args = parser.parse_args()

    # Import numpy after argparse to avoid issues
    import numpy as np

    print(f"[INFO] Loading dataset from: {args.input}")

    # Try different loading methods
    data_dict = {}
    try:
        # First try: load with pickle (most compatible with old files)
        print("[INFO] Attempting to load with pickle=True...")
        with np.load(args.input, allow_pickle=True, encoding='latin1') as data:
            print(f"[INFO] Found {len(data.files)} keys in dataset: {list(data.files)}")

            if args.show_keys:
                print("\n[INFO] Dataset contents:")
                for key in data.files:
                    value = data[key]
                    if isinstance(value, np.ndarray):
                        print(f"  {key}: shape={value.shape}, dtype={value.dtype}")
                    else:
                        print(f"  {key}: type={type(value)}")
                sys.exit(0)

            # Extract and convert data
            for key in data.files:
                value = data[key]
                if isinstance(value, np.ndarray):
                    data_dict[key] = value
                elif isinstance(value, (list, tuple)):
                    data_dict[key] = np.array(value)
                else:
                    # Try to convert to numpy array
                    try:
                        data_dict[key] = np.array(value)
                    except:
                        print(f"[WARNING] Skipping key '{key}' - cannot convert to numpy array")

    except Exception as e:
        print(f"[ERROR] Failed to load dataset: {e}")
        print("\n[INFO] This dataset may be incompatible. Try these alternatives:")
        print("  1. Re-generate the dataset with loco-mujoco")
        print("  2. Use the --show_keys flag to inspect the dataset")
        print("  3. Create a new dataset using create_example_dataset.py")
        sys.exit(1)

    if not data_dict:
        print("[ERROR] No data extracted from the input file!")
        sys.exit(1)

    # Validate observations
    if "observations" not in data_dict:
        print("[WARNING] Dataset does not contain 'observations' key!")
        print(f"Available keys: {list(data_dict.keys())}")

        # Try to find observation-like data
        obs_candidates = [k for k in data_dict.keys() if 'obs' in k.lower() or 'state' in k.lower()]
        if obs_candidates:
            print(f"[INFO] Found potential observation keys: {obs_candidates}")
            print("[INFO] Using first candidate as 'observations'")
            data_dict["observations"] = data_dict[obs_candidates[0]]
        else:
            print("[ERROR] Cannot find observation data in the dataset!")
            sys.exit(1)

    observations = data_dict["observations"]
    print(f"\n[INFO] Observations shape: {observations.shape}")
    print(f"[INFO] Observations dtype: {observations.dtype}")
    print(f"[INFO] Observations range: [{np.min(observations):.4f}, {np.max(observations):.4f}]")

    # Ensure observations are float32 for compatibility
    if observations.dtype != np.float32:
        print(f"[INFO] Converting observations from {observations.dtype} to float32")
        observations = observations.astype(np.float32)
        data_dict["observations"] = observations

    # Remove any non-array data that might cause issues
    cleaned_data = {}
    for key, value in data_dict.items():
        if isinstance(value, np.ndarray):
            cleaned_data[key] = value
        else:
            print(f"[WARNING] Skipping non-array key: {key}")

    # Save in Isaac Lab compatible format (no pickle)
    print(f"\n[INFO] Saving converted dataset to: {args.output}")
    np.savez(args.output, **cleaned_data)

    # Verify the converted file
    print("[INFO] Verifying converted file...")
    try:
        verify_data = np.load(args.output, allow_pickle=False)
        print(f"[SUCCESS] Converted dataset is valid!")
        print(f"[INFO] Keys in converted file: {list(verify_data.files)}")
        print(f"[INFO] Observations shape: {verify_data['observations'].shape}")
    except Exception as e:
        print(f"[ERROR] Verification failed: {e}")
        sys.exit(1)

    print("\n[SUCCESS] Conversion completed successfully!")
    print(f"\nYou can now use the dataset with:")
    print(f"  python train_amp_gail.py --expert_dataset {args.output} ...")


if __name__ == "__main__":
    main()
