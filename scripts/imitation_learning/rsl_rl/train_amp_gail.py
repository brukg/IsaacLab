# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train imitation learning agents (GAIL/AMP) with RSL-RL.

This script trains agents using Generative Adversarial Imitation Learning (GAIL) or
Adversarial Motion Priors (AMP) with expert demonstration datasets.

Example usage:
    # Train AMP on H1 robot with default dataset
    python scripts/imitation_learning/rsl_rl/train_amp_gail.py --task Isaac-Velocity-Flat-H1-v0 --expert_dataset /path/to/expert_data.npz

    # Train GAIL with custom configuration
    python scripts/imitation_learning/rsl_rl/train_amp_gail.py --task Isaac-Velocity-Flat-H1-v0 --algorithm gail --expert_dataset /path/to/expert_data.npz

    # Resume training from latest checkpoint
    python scripts/imitation_learning/rsl_rl/train_amp_gail.py --task Isaac-Velocity-Flat-H1-v0 --expert_dataset /path/to/expert_data.npz --resume

    # Resume from specific run
    python scripts/imitation_learning/rsl_rl/train_amp_gail.py --task Isaac-Velocity-Flat-H1-v0 --expert_dataset /path/to/expert_data.npz --resume --load_run 2024-01-15_10-30-00

    # Resume from specific checkpoint
    python scripts/imitation_learning/rsl_rl/train_amp_gail.py --task Isaac-Velocity-Flat-H1-v0 --expert_dataset /path/to/expert_data.npz --resume --checkpoint model_500.pt
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an imitation learning agent (GAIL/AMP) with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, required=True, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument(
    "--algorithm", type=str, default="amp", choices=["amp", "gail"], help="Imitation learning algorithm to use."
)
parser.add_argument(
    "--expert_dataset", type=str, required=True, help="Path to expert demonstration dataset (.npz or .hdf5)."
)
parser.add_argument(
    "--disc_learning_rate", type=float, default=5e-5, help="Learning rate for discriminator (default: 5e-5 from loco-mujoco)."
)
parser.add_argument(
    "--disc_num_epochs", type=int, default=None, help="Number of discriminator training epochs per update (default: 10 for GAIL, 50 for AMP)."
)
parser.add_argument(
    "--disc_minibatch_size", type=int, default=2048, help="Mini-batch size for discriminator training (default: 2048 from loco-mujoco)."
)
parser.add_argument(
    "--proportion_env_reward", type=float, default=0.0, help="Proportion of environment reward (0.0-1.0, 0.0 means only discriminator rewards)."
)
parser.add_argument(
    "--disc_ent_coef", type=float, default=0.0, help="Bernoulli entropy coefficient for discriminator regularization (default: 0.0)."
)
parser.add_argument(
    "--disc_weight_decay", type=float, default=None, help="Weight decay for discriminator optimizer (default: 0.0 for GAIL, 0.0001 for AMP)."
)
# resume arguments (following Isaac Lab standard)
parser.add_argument("--resume", action="store_true", default=False, help="Whether to resume from a checkpoint.")
parser.add_argument("--load_run", type=str, default=None, help="Name of the run folder to resume from.")
parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint file to resume from.")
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
import logging
import os
import time
import torch
from datetime import datetime

from rsl_rl.algorithms import AMP, GAIL
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.modules import ActorCritic, Discriminator
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils.logger import Logger

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml
from isaaclab.utils import TrajectoryDataset

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg, get_checkpoint_path

# import logger
logger = logging.getLogger(__name__)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def main():
    """Train with GAIL/AMP agent."""
    # Set device
    device = args_cli.device if args_cli.device is not None else "cuda:0"

    # Parse task configuration
    task_name = args_cli.task
    num_envs = args_cli.num_envs if args_cli.num_envs is not None else 4096
    seed = args_cli.seed if args_cli.seed is not None else 42

    # Load environment configuration
    print(f"[INFO] Loading environment configuration for: {task_name}")
    env_cfg = parse_env_cfg(task_name, device=device, num_envs=num_envs)
    env_cfg.seed = seed

    # Create environment
    print(f"[INFO] Creating environment: {task_name}")
    env = gym.make(task_name, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # Load expert dataset
    print(f"[INFO] Loading expert dataset from: {args_cli.expert_dataset}")
    expert_dataset_loader = TrajectoryDataset(
        dataset_path=args_cli.expert_dataset,
        device=device,
        normalize=False,  # We'll use the discriminator's normalization
    )
    expert_dataset = expert_dataset_loader.get_dataset_dict()
    print(f"[INFO] Loaded {len(expert_dataset_loader)} expert samples")

    # Setup logging directory
    algorithm_name = args_cli.algorithm.upper()
    log_root_path = os.path.join("logs", "imitation_learning", algorithm_name, task_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")

    # Get resume path before creating new log_dir (following Isaac Lab standard)
    resume_path = None
    if args_cli.resume:
        resume_path = get_checkpoint_path(
            log_root_path,
            run_dir=args_cli.load_run if args_cli.load_run else ".*",
            checkpoint=args_cli.checkpoint if args_cli.checkpoint else "model_.*.pt"
        )
        print(f"[INFO] Resuming from checkpoint: {resume_path}")

    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = os.path.join(log_root_path, log_dir)
    os.makedirs(log_dir, exist_ok=True)

    # Create runner config for logger
    runner_cfg = {
        "algorithm": {
            "class_name": algorithm_name,
            "rnd_cfg": None,  # No RND for imitation learning
        },
        "num_steps_per_env": 24,
        "max_iterations": args_cli.max_iterations if args_cli.max_iterations is not None else 10000,
        "save_interval": 100,
        "experiment_name": f"{algorithm_name}_{task_name}",
        "run_name": "",
        "logger": "tensorboard",
    }

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env)

    # Get observation and action dimensions
    obs_dict = env.get_observations()

    # Determine observation groups (policy and critic use same obs for now)
    obs_groups = {"policy": list(obs_dict.keys()), "critic": list(obs_dict.keys())}

    # Calculate total observation dimensions
    num_obs = sum(obs_dict[key].shape[-1] for key in obs_dict.keys())
    num_actions = env.num_actions

    print(f"[INFO] Observation space: {num_obs}")
    print(f"[INFO] Action space: {num_actions}")

    # Create policy (actor-critic) network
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

    # Create discriminator network
    print(f"[INFO] Creating discriminator with obs_dim={num_obs}")
    discriminator = Discriminator(
        num_obs=num_obs,
        obs_normalization=True,
        hidden_dims=[512, 256],
        activation="tanh",
        output_activation=None,  # Linear output
    ).to(device)

    # Create rollout storage
    num_steps_per_env = 24
    storage = RolloutStorage(
        training_type="rl",
        num_envs=env.num_envs,
        num_transitions_per_env=num_steps_per_env,
        obs=obs_dict,
        actions_shape=(num_actions,),
        device=device,
    )

    # Create logger
    print(f"[INFO] Creating logger...")
    train_logger = Logger(
        log_dir=log_dir,
        cfg=runner_cfg,
        env_cfg=env_cfg,
        num_envs=env.num_envs,
        is_distributed=False,
        gpu_world_size=1,
        gpu_global_rank=0,
        device=device,
    )

    # Create algorithm (AMP or GAIL)
    algorithm_class = AMP if args_cli.algorithm == "amp" else GAIL
    print(f"[INFO] Using {algorithm_name} algorithm")

    # Set algorithm-specific defaults (matching loco-mujoco)
    if args_cli.disc_num_epochs is None:
        disc_num_epochs = 50 if args_cli.algorithm == "amp" else 10
        print(f"[INFO] Using algorithm-specific default: disc_num_epochs={disc_num_epochs}")
    else:
        disc_num_epochs = args_cli.disc_num_epochs

    if args_cli.disc_weight_decay is None:
        disc_weight_decay = 0.0001 if args_cli.algorithm == "amp" else 0.0
        print(f"[INFO] Using algorithm-specific default: disc_weight_decay={disc_weight_decay}")
    else:
        disc_weight_decay = args_cli.disc_weight_decay

    algorithm = algorithm_class(
        policy=policy,
        discriminator=discriminator,
        storage=storage,
        expert_dataset=expert_dataset,
        # PPO parameters
        num_learning_epochs=4,
        num_mini_batches=32,
        clip_param=0.1,
        gamma=0.99,
        lam=0.95,
        value_loss_coef=0.5,
        entropy_coef=0.0,
        learning_rate=6e-5,
        max_grad_norm=0.75,
        use_clipped_value_loss=True,
        schedule="adaptive",
        desired_kl=0.01,
        device=device,
        # Discriminator parameters
        disc_learning_rate=args_cli.disc_learning_rate,
        disc_num_epochs=disc_num_epochs,
        disc_minibatch_size=args_cli.disc_minibatch_size,
        proportion_env_reward=args_cli.proportion_env_reward,
        disc_ent_coef=args_cli.disc_ent_coef,
        disc_weight_decay=disc_weight_decay,
    )

    # Load checkpoint if resuming (following Isaac Lab standard)
    start_iteration = 0
    if args_cli.resume:
        print(f"[INFO] Loading checkpoint from: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)

        # Load policy and discriminator weights
        algorithm.policy.load_state_dict(checkpoint["policy_state_dict"])
        algorithm.discriminator.load_state_dict(checkpoint["discriminator_state_dict"])

        # Load optimizer states
        algorithm.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        algorithm.disc_optimizer.load_state_dict(checkpoint["disc_optimizer_state_dict"])

        # Resume from saved iteration
        start_iteration = checkpoint["iteration"] + 1
        print(f"[INFO] Resuming training from iteration {start_iteration}")
    else:
        print("[INFO] Starting training from scratch...")

    # Training loop
    max_iterations = runner_cfg["max_iterations"]
    obs_dict = env.get_observations()

    for iteration in range(start_iteration, max_iterations):
        start_time = time.time()

        # Rollout phase
        with torch.inference_mode():
            for step in range(num_steps_per_env):
                # Get actions from policy
                actions = algorithm.act(obs_dict)

                # Step environment
                obs_dict, rewards, dones, infos = env.step(actions)

                # Process environment step (this adds to storage automatically)
                algorithm.process_env_step(obs_dict, rewards, dones, extras={})

                # Log environment step
                train_logger.process_env_step(rewards, dones, infos, intrinsic_rewards=None)

        collect_time = time.time() - start_time
        start_time = time.time()

        # Compute returns and advantages
        algorithm.compute_returns(obs_dict)

        # Update policy and discriminator
        loss_dict = algorithm.update()

        learn_time = time.time() - start_time

        # Log training metrics
        train_logger.log(
            it=iteration,
            start_it=start_iteration,
            total_it=max_iterations,
            collect_time=collect_time,
            learn_time=learn_time,
            loss_dict=loss_dict,
            learning_rate=algorithm.learning_rate,
            action_std=algorithm.policy.action_std,
            rnd_weight=None,
        )

        # Save checkpoint
        if iteration % runner_cfg["save_interval"] == 0:
            checkpoint_path = os.path.join(log_dir, f"model_{iteration}.pt")
            torch.save(
                {
                    "policy_state_dict": algorithm.policy.state_dict(),
                    "discriminator_state_dict": algorithm.discriminator.state_dict(),
                    "optimizer_state_dict": algorithm.optimizer.state_dict(),
                    "disc_optimizer_state_dict": algorithm.disc_optimizer.state_dict(),
                    "iteration": iteration,
                },
                checkpoint_path,
            )
            print(f"[INFO] Saved checkpoint: {checkpoint_path}")

    # Save final model
    final_checkpoint_path = os.path.join(log_dir, f"model_{max_iterations-1}.pt")
    torch.save(
        {
            "policy_state_dict": algorithm.policy.state_dict(),
            "discriminator_state_dict": algorithm.discriminator.state_dict(),
            "optimizer_state_dict": algorithm.optimizer.state_dict(),
            "disc_optimizer_state_dict": algorithm.disc_optimizer.state_dict(),
            "iteration": max_iterations - 1,
        },
        final_checkpoint_path,
    )
    print(f"[INFO] Training completed! Final model saved to: {final_checkpoint_path}")

    # Close environment
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
