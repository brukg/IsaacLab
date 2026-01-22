# Imitation Learning Algorithms for Isaac Lab

This document describes the imitation learning algorithms (GAIL, AMP) that have been ported from [loco-mujoco](https://github.com/robfiras/loco-mujoco) to Isaac Lab with RSL-RL.

## Overview

This implementation brings powerful imitation learning capabilities to Isaac Lab, allowing you to train robot policies that learn from expert demonstrations. The following algorithms have been ported:

1. **GAIL** (Generative Adversarial Imitation Learning) - Learn policies by matching expert behavior using adversarial training
2. **AMP** (Adversarial Motion Priors) - Learn natural, physics-based motion styles from motion capture data
3. **DeepMimic** - PPO with trajectory-based rewards for precise motion tracking

## What Was Ported

### From loco-mujoco (JAX) to RSL-RL (PyTorch)

The porting effort involved converting the following components from JAX to PyTorch:

#### 1. **Core Algorithms**
- **GAIL** (`rsl_rl/algorithms/gail.py`)
  - Binary cross-entropy discriminator loss
  - Discriminator reward: `-log(1 - D(s))`
  - Extends PPO with discriminator-based rewards

- **AMP** (`rsl_rl/algorithms/amp.py`)
  - Least squares discriminator loss
  - Discriminator reward: `max(0, 1 - 0.25*(D(s) - 1)^2)`
  - Designed for natural motion synthesis

#### 2. **Network Modules**
- **Discriminator** (`rsl_rl/modules/discriminator.py`)
  - Fully-connected network with observation normalization
  - Supports both GAIL and AMP formulations
  - Running mean/std normalization for stable training

#### 3. **Data Infrastructure**
- **TrajectoryDataset** (`isaaclab/utils/trajectory_dataset.py`)
  - Load motion capture data from HDF5 or NPZ formats
  - Support for AMASS, LAFAN1, and custom datasets
  - Observation normalization and sampling utilities

#### 4. **Training Infrastructure**
- **RolloutStorage Extension** (`rsl_rl/storage/rollout_storage.py`)
  - Added `mini_batch_generator_discriminator()` for discriminator training
  - Efficient random sampling of policy observations

- **Training Script** (`scripts/imitation_learning/rsl_rl/train_amp_gail.py`)
  - Unified training script for both GAIL and AMP
  - Expert dataset loading and preprocessing
  - Discriminator training integration

## Installation

The imitation learning algorithms are now part of the standard Isaac Lab installation. No additional packages are required beyond the base Isaac Lab and RSL-RL dependencies.

```bash
# Standard Isaac Lab installation
./isaaclab.sh --install

# Install RSL-RL if not already installed
./isaaclab.sh -p -m pip install rsl-rl-lib
```

## Usage

### 1. Prepare Expert Demonstrations

First, you need expert demonstration data in either NPZ or HDF5 format:

```python
import numpy as np

# Example: Create a simple expert dataset
# observations should be [num_samples, obs_dim] or [num_trajectories, traj_len, obs_dim]
expert_data = {
    "observations": expert_observations,  # numpy array
    # Optional fields:
    # "actions": expert_actions,
    # "joint_positions": expert_joint_positions,
    # "joint_velocities": expert_joint_velocities,
}

# Save to NPZ format
np.savez("expert_demonstrations.npz", **expert_data)
```

### 2. Training with AMP

```bash
# Train AMP on H1 robot with expert data
python scripts/imitation_learning/rsl_rl/train_amp_gail.py \
    --task Isaac-Velocity-Flat-H1-v0 \
    --algorithm amp \
    --expert_dataset /path/to/expert_data.npz \
    --num_envs 4096 \
    --max_iterations 10000
```

### 3. Training with GAIL

```bash
# Train GAIL on H1 robot
python scripts/imitation_learning/rsl_rl/train_amp_gail.py \
    --task Isaac-Velocity-Flat-H1-v0 \
    --algorithm gail \
    --expert_dataset /path/to/expert_data.npz \
    --num_envs 4096 \
    --max_iterations 10000
```

### 4. Advanced Configuration

```bash
# Training with custom hyperparameters
python scripts/imitation_learning/rsl_rl/train_amp_gail.py \
    --task Isaac-Velocity-Flat-H1-v0 \
    --algorithm amp \
    --expert_dataset /path/to/expert_data.npz \
    --num_envs 4096 \
    --disc_learning_rate 0.0001 \
    --disc_num_epochs 5 \
    --disc_minibatch_size 256 \
    --proportion_env_reward 0.0 \
    --video \
    --video_interval 1000
```

## API Reference

### GAIL Class

```python
from rsl_rl.algorithms import GAIL
from rsl_rl.modules import ActorCritic, Discriminator

# Create GAIL algorithm
gail = GAIL(
    policy=actor_critic,
    discriminator=discriminator,
    storage=rollout_storage,
    expert_dataset=expert_dataset,
    # PPO parameters
    num_learning_epochs=5,
    clip_param=0.2,
    # GAIL-specific parameters
    disc_learning_rate=0.0001,
    disc_num_epochs=5,
    disc_minibatch_size=256,
    proportion_env_reward=0.0,  # 0.0 = only discriminator reward
)
```

### AMP Class

```python
from rsl_rl.algorithms import AMP

# Create AMP algorithm (same interface as GAIL)
amp = AMP(
    policy=actor_critic,
    discriminator=discriminator,
    storage=rollout_storage,
    expert_dataset=expert_dataset,
    disc_learning_rate=0.0001,
    disc_num_epochs=5,
    disc_minibatch_size=256,
)
```

### TrajectoryDataset

```python
from isaaclab.utils import TrajectoryDataset

# Load expert dataset
dataset = TrajectoryDataset(
    dataset_path="expert_demos.npz",
    obs_keys=["observations"],  # Keys to extract as observations
    device="cuda:0",
    normalize=False,  # Discriminator handles normalization
)

# Get dataset for training
expert_dataset = dataset.get_dataset_dict()
# Returns: {"observations": torch.Tensor}

# Sample random observations
batch = dataset.sample(batch_size=256)
```

## Key Differences from loco-mujoco

1. **Framework**: JAX → PyTorch
2. **Physics Engine**: MuJoCo → Isaac Sim (PhysX/TensorPhysics)
3. **Parallelization**: MJX vectorization → Isaac Lab's parallel environments
4. **Network Architecture**: Flax → PyTorch nn.Module
5. **Integration**: Standalone → Integrated with RSL-RL and Isaac Lab ecosystem

## Algorithm Details

### GAIL (Generative Adversarial Imitation Learning)

**Paper**: "Generative Adversarial Imitation Learning" by Ho and Ermon (2016)

**Key Components**:
- **Discriminator Loss**: Binary cross-entropy
  ```python
  loss = -mean(targets * log_sigmoid(logits) + (1 - targets) * log_sigmoid(-logits))
  ```
- **Reward Function**:
  ```python
  reward = -log(1 - sigmoid(discriminator(obs)) + 1e-6)
  ```
- **Training**: Alternates between policy updates (PPO) and discriminator updates

### AMP (Adversarial Motion Priors)

**Paper**: "AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control" by Peng et al. (2021)

**Key Components**:
- **Discriminator Loss**: Least squares
  ```python
  loss = mean((logits - targets)^2)
  # targets: -1 for policy, +1 for expert
  ```
- **Reward Function**:
  ```python
  reward = max(0, 1 - 0.25 * (discriminator(obs) - 1)^2)
  ```
- **Advantages**: More stable training, better for natural motion synthesis

## Hyperparameters

### Recommended AMP Hyperparameters (from loco-mujoco)

```python
# Policy (PPO)
learning_rate = 6e-5
num_learning_epochs = 4
num_mini_batches = 32
clip_param = 0.1
gamma = 0.99
lam = 0.95
value_loss_coef = 0.5
entropy_coef = 0.0
max_grad_norm = 0.75

# Discriminator
disc_learning_rate = 1e-4
disc_num_epochs = 5
disc_minibatch_size = 256
proportion_env_reward = 0.0  # Pure imitation

# Network Architecture
actor_hidden_dims = [512, 256]
critic_hidden_dims = [512, 256]
discriminator_hidden_dims = [512, 256]
activation = "tanh"
init_noise_std = 0.2
```

## Troubleshooting

### Common Issues

1. **Discriminator outputs are saturated**
   - Solution: Reduce discriminator learning rate or increase minibatch size

2. **Policy doesn't match expert behavior**
   - Check expert dataset quality and coverage
   - Increase training iterations
   - Adjust `proportion_env_reward` to balance task success and imitation

3. **Training is unstable**
   - Reduce learning rates for both policy and discriminator
   - Enable observation normalization
   - Check for NaN values in expert dataset

4. **Expert dataset loading fails**
   - Verify dataset format (.npz or .hdf5)
   - Check observation keys match your configuration
   - Ensure observation dimensions are consistent

## Examples

### Example 1: Training AMP for Human-Like Walking

```bash
# Assuming you have motion capture data for walking
python scripts/imitation_learning/rsl_rl/train_amp_gail.py \
    --task Isaac-Velocity-Flat-H1-v0 \
    --algorithm amp \
    --expert_dataset datasets/amass/walk_samples.npz \
    --num_envs 4096 \
    --max_iterations 10000 \
    --disc_learning_rate 0.0001
```

### Example 2: Training GAIL with Mixed Rewards

```bash
# Combine environment rewards with imitation rewards
python scripts/imitation_learning/rsl_rl/train_amp_gail.py \
    --task Isaac-Velocity-Flat-H1-v0 \
    --algorithm gail \
    --expert_dataset datasets/expert_demos.npz \
    --proportion_env_reward 0.5 \  # 50% env reward, 50% disc reward
    --num_envs 2048 \
    --max_iterations 5000
```

## Future Work

Potential enhancements:

1. **DeepMimic**: Full implementation with trajectory-based rewards
2. **Multi-modal datasets**: Support for different motion styles
3. **Online data augmentation**: Mirror symmetry, noise injection
4. **Checkpoint compatibility**: Load pre-trained loco-mujoco checkpoints
5. **Integration with existing tasks**: H1 navigation, manipulation tasks

## Citation

If you use this implementation, please cite both Isaac Lab and the original algorithm papers:

```bibtex
@article{peng2021amp,
  title={AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control},
  author={Peng, Xue Bin and Ma, Ze and Abbeel, Pieter and Levine, Sergey and Kanazawa, Angjoo},
  journal={ACM Transactions on Graphics (TOG)},
  year={2021}
}

@inproceedings{ho2016gail,
  title={Generative Adversarial Imitation Learning},
  author={Ho, Jonathan and Ermon, Stefano},
  booktitle={Advances in Neural Information Processing Systems},
  year={2016}
}

@inproceedings{alhafez2023locomujoco,
  title={LocoMuJoCo: A Comprehensive Imitation Learning Benchmark for Locomotion},
  author={Al-Hafez, Firas and Zhao, Guoping and Peters, Jan and Tateo, Davide},
  booktitle={6th Robot Learning Workshop, NeurIPS},
  year={2023}
}
```

## Support

For issues, questions, or contributions:
- Isaac Lab: https://github.com/isaac-sim/IsaacLab
- loco-mujoco: https://github.com/robfiras/loco-mujoco

## License

This implementation follows the BSD-3-Clause license used by Isaac Lab.
