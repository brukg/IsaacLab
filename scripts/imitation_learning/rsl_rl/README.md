# Imitation Learning with GAIL and AMP

This directory contains training scripts for imitation learning algorithms (GAIL and AMP) ported from loco-mujoco.

## Quick Start

### 1. Create Example Expert Dataset

First, generate a simple expert dataset for testing:

```bash
cd /path/to/IsaacLab

# Generate example dataset (500 samples)
python scripts/imitation_learning/rsl_rl/create_example_dataset.py \
    --task Isaac-Velocity-Flat-H1-v0 \
    --num_samples 500 \
    --output datasets/expert_demo_h1.npz
```

### 2. Train with AMP

```bash
# Train AMP on H1 robot
python scripts/imitation_learning/rsl_rl/train_amp_gail.py \
    --task Isaac-Velocity-Flat-H1-v0 \
    --algorithm amp \
    --expert_dataset datasets/expert_demo_h1.npz \
    --num_envs 2048 \
    --max_iterations 1000
```

### 3. Train with GAIL

```bash
# Train GAIL on H1 robot
python scripts/imitation_learning/rsl_rl/train_amp_gail.py \
    --task Isaac-Velocity-Flat-H1-v0 \
    --algorithm gail \
    --expert_dataset datasets/expert_demo_h1.npz \
    --num_envs 2048 \
    --max_iterations 1000
```

## Advanced Usage

### Custom Hyperparameters

```bash
# Train with custom hyperparameters
python scripts/imitation_learning/rsl_rl/train_amp_gail.py \
    --task Isaac-Velocity-Flat-H1-v0 \
    --algorithm amp \
    --expert_dataset datasets/expert_demo.npz \
    --disc_learning_rate 5e-5 \
    --disc_num_epochs 50 \
    --disc_minibatch_size 2048 \
    --proportion_env_reward 0.0 \
    --disc_weight_decay 0.0001 \
    --num_envs 4096 \
    --max_iterations 10000

# Enable discriminator entropy regularization (optional)
python scripts/imitation_learning/rsl_rl/train_amp_gail.py \
    --task Isaac-Velocity-Flat-H1-v0 \
    --algorithm gail \
    --expert_dataset datasets/expert_demo.npz \
    --disc_ent_coef 0.001 \
    --num_envs 4096
```

### Training with Video Recording

```bash
python scripts/imitation_learning/rsl_rl/train_amp_gail.py \
    --task Isaac-Velocity-Flat-H1-v0 \
    --algorithm amp \
    --expert_dataset datasets/expert_demo.npz \
    --video \
    --video_interval 1000 \
    --video_length 200
```

### Resume Training from Checkpoint

**Isaac Lab Standard Resume Pattern:**

```bash
# Resume from latest checkpoint automatically
python scripts/imitation_learning/rsl_rl/train_amp_gail.py \
    --task Isaac-Velocity-Flat-H1-v0 \
    --algorithm amp \
    --expert_dataset datasets/expert_demo.npz \
    --resume \
    --max_iterations 10000

# Resume from specific run folder
python scripts/imitation_learning/rsl_rl/train_amp_gail.py \
    --task Isaac-Velocity-Flat-H1-v0 \
    --algorithm amp \
    --expert_dataset datasets/expert_demo.npz \
    --resume \
    --load_run 2024-01-15_10-30-00 \
    --max_iterations 10000

# Resume from specific checkpoint file
python scripts/imitation_learning/rsl_rl/train_amp_gail.py \
    --task Isaac-Velocity-Flat-H1-v0 \
    --algorithm amp \
    --expert_dataset datasets/expert_demo.npz \
    --resume \
    --checkpoint model_500.pt \
    --max_iterations 10000
```

**Notes:**
- `--resume` flag enables resume mode
- Without `--load_run`, automatically finds the latest run folder
- Without `--checkpoint`, automatically finds the latest checkpoint in the run
- Training continues from iteration 501 if checkpoint was at iteration 500

### 4. Play Trained Model

Once training is complete, visualize the learned behavior:

```bash
# Play the trained policy
python scripts/imitation_learning/rsl_rl/play_amp_gail.py \
    --task Isaac-Velocity-Flat-H1-v0 \
    --checkpoint logs/imitation_learning/AMP/Isaac-Velocity-Flat-H1-v0/YYYY-MM-DD_HH-MM-SS/model_1000.pt \
    --num_envs 16

# Record video of the trained policy
python scripts/imitation_learning/rsl_rl/play_amp_gail.py \
    --task Isaac-Velocity-Flat-H1-v0 \
    --checkpoint logs/.../model_1000.pt \
    --video \
    --video_length 500

# Run in real-time
python scripts/imitation_learning/rsl_rl/play_amp_gail.py \
    --task Isaac-Velocity-Flat-H1-v0 \
    --checkpoint logs/.../model_1000.pt \
    --num_envs 1 \
    --real_time
```

**Important:** The play script only needs the trained policy weights. Expert dataset and discriminator are NOT required for inference!

## Available Arguments

### Dataset Creation (`create_example_dataset.py`)

- `--task`: Task name (required)
- `--num_samples`: Number of expert samples to generate (default: 1000)
- `--output`: Output file path (default: expert_demo.npz)
- `--num_envs`: Number of parallel environments (default: 1)
- `--steps_per_env`: Steps per environment (default: 100)

### Training (`train_amp_gail.py`)

**Required:**
- `--task`: Task name
- `--expert_dataset`: Path to expert dataset (.npz or .hdf5)

**Algorithm Selection:**
- `--algorithm`: Choose 'amp' or 'gail' (default: amp)

**Training Configuration:**
- `--num_envs`: Number of parallel environments (default: 4096)
- `--max_iterations`: Training iterations (default: 10000)
- `--seed`: Random seed

**Resume Configuration (Isaac Lab Standard):**
- `--resume`: Enable resume mode (finds latest checkpoint automatically)
- `--load_run`: Specific run folder name to resume from (optional)
- `--checkpoint`: Specific checkpoint filename to resume from (optional)

**Discriminator Hyperparameters:**
- `--disc_learning_rate`: Discriminator learning rate (default: 5e-5, from loco-mujoco)
- `--disc_num_epochs`: Discriminator epochs per update (default: 10 for GAIL, 50 for AMP)
- `--disc_minibatch_size`: Discriminator mini-batch size (default: 2048, from loco-mujoco)
- `--proportion_env_reward`: Mix of env vs disc reward, 0.0-1.0 (default: 0.0 = only discriminator rewards)
- `--disc_ent_coef`: Bernoulli entropy coefficient for discriminator regularization (default: 0.0)
- `--disc_weight_decay`: Weight decay for discriminator optimizer (default: 0.0 for GAIL, 0.0001 for AMP)

**Video Recording:**
- `--video`: Enable video recording
- `--video_interval`: Steps between videos (default: 2000)
- `--video_length`: Video length in steps (default: 200)

### Playing/Evaluation (`play_amp_gail.py`)

**Required:**
- `--task`: Task name
- `--checkpoint`: Path to trained model checkpoint (.pt file)

**Playback Configuration:**
- `--num_envs`: Number of parallel environments to visualize (default: 16)
- `--seed`: Random seed
- `--real_time`: Run simulation in real-time

**Video Recording:**
- `--video`: Enable video recording during playback
- `--video_length`: Video length in steps (default: 500)

## Output

Training outputs are saved to:
```
logs/imitation_learning/{ALGORITHM}/{TASK}/YYYY-MM-DD_HH-MM-SS/
├── model_0.pt
├── model_100.pt
├── model_200.pt
└── ...
```

Each checkpoint contains:
- `policy_state_dict`: Actor-critic policy weights
- `discriminator_state_dict`: Discriminator weights
- `optimizer_state_dict`: Policy optimizer state
- `disc_optimizer_state_dict`: Discriminator optimizer state
- `iteration`: Current iteration number

## Monitoring Training

Training metrics are logged to TensorBoard. To view them:

```bash
tensorboard --logdir logs/imitation_learning/AMP/Isaac-Velocity-Flat-H1-v0/
```

**Key Metrics to Monitor:**

**Loss Metrics:**
- `Loss/value` - Value function loss (should decrease and stabilize)
- `Loss/surrogate` - PPO policy loss (should be small)
- `Loss/entropy` - Policy entropy (measures exploration)
- `Loss/disc_loss` - Discriminator loss (should stabilize around 0.3-0.7)
- `Loss/disc_policy_output` - Probability discriminator assigns to policy observations (should approach 0.5)
- `Loss/disc_expert_output` - Probability discriminator assigns to expert observations (should stay high ~0.8-0.9)

**Training Metrics:**
- `Train/mean_reward` - Average episode reward (should increase)
- `Train/mean_episode_length` - Average episode length

**Performance Metrics:**
- `Perf/total_fps` - Simulation frames per second
- `Perf/collection_time` - Time spent collecting rollouts
- `Perf/learning_time` - Time spent updating networks

**Healthy Training Signs:**
- Discriminator loss stabilizes (not at 0 or infinity)
- Policy output gradually increases from ~0.0 toward 0.5
- Expert output stays high (~0.8-0.9)
- Episode rewards increase over time

## Supported Tasks

The training script works with any Isaac Lab task that provides observations. Tested tasks include:

- `Isaac-Velocity-Flat-H1-v0` - H1 humanoid locomotion
- `Isaac-Velocity-Rough-H1-v0` - H1 on rough terrain
- `Isaac-Velocity-Flat-Unitree-H1-v0` - Unitree H1
- `Isaac-Velocity-Flat-Anymal-C-v0` - ANYmal-C quadruped

## Understanding Environment Rewards and Observations

### Environment Rewards vs Discriminator Rewards

**IMPORTANT:** In pure imitation learning (GAIL/AMP), the discriminator provides rewards, NOT the environment.

The `--proportion_env_reward` parameter controls the reward mix:
- `0.0` (default): **Only discriminator rewards** - environment rewards are completely ignored
- `1.0`: Only environment rewards - pure RL without imitation
- `0.5`: 50/50 mix of both

**Why use existing Isaac Lab environments?**

Even though tasks like `Isaac-Velocity-Flat-H1-v0` have their own reward functions (velocity tracking, etc.), when `--proportion_env_reward=0.0`, these rewards are **multiplied by 0.0 and completely ignored**. The policy only receives discriminator rewards for imitating expert behavior.

This allows you to leverage existing Isaac Lab environments and robot configurations while still doing pure imitation learning.

### Observation Space Matching

The expert dataset observations must match (or be compatible with) the Isaac Lab environment observations:

**Loco-Mujoco datasets** typically have ~55 dimensions:
- Joint positions and velocities
- Base angular velocity
- Projected gravity
- Phase information

**Isaac Lab H1 environment** has 69 dimensions:
- Joint positions (19 dims)
- Joint velocities (19 dims)
- Base angular velocity (3 dims)
- Projected gravity (3 dims)
- Command velocities (3 dims)
- Actions history (19 dims)
- Other task-specific observations (3 dims)

**Solutions:**

1. **Use the provided conversion tools** to pad/match expert data:
   ```bash
   python scripts/imitation_learning/rsl_rl/match_observations.py \
       --expert_dataset datasets/expert_demo.npz \
       --task Isaac-Velocity-Flat-H1-v0
   ```

2. **Create a custom environment configuration** with observations matching your expert dataset

3. **Record new expert data** from Isaac Lab environments to perfectly match observation spaces

## Using Real Motion Capture Data

To use real motion capture data from loco-mujoco:

1. Download datasets from [loco-mujoco](https://github.com/robfiras/loco-mujoco)
2. Convert to Isaac Lab format:
   ```python
   import numpy as np
   from isaaclab.utils import TrajectoryDataset

   # Load loco-mujoco data
   data = np.load("loco_mujoco_dataset.npz")

   # Extract observations (adapt based on your robot)
   observations = data["observations"]

   # Save in compatible format
   np.savez("isaac_lab_expert.npz", observations=observations)
   ```
3. Train with the converted dataset

## Troubleshooting

### "ManagerBasedRLEnv.__init__() missing 1 required positional argument: 'cfg'"
- Make sure you're using the latest version of the training script that properly loads the environment configuration.

### Discriminator outputs saturate quickly
- Reduce `--disc_learning_rate` to 5e-5 or lower
- Increase `--disc_minibatch_size` to 512

### Policy doesn't learn expert behavior
- Check expert dataset quality
- Try increasing `--max_iterations`
- Adjust `--proportion_env_reward` to balance task success and imitation

### Out of memory errors
- Reduce `--num_envs`
- Reduce `--disc_minibatch_size`
- Use smaller network architectures (modify the training script)

## Implementation Details: Comparison with Loco-Mujoco

This implementation is ported from [loco-mujoco](https://github.com/robfiras/loco-mujoco), a JAX-based imitation learning library. Key components:

### What Was Ported:

✅ **GAIL Algorithm:**
- Binary cross-entropy discriminator loss
- Bernoulli entropy regularization (optional, default 0.0)
- Reward formula: `-log(1 - sigmoid(D(s)))`
- Discriminator-based reward shaping

✅ **AMP Algorithm:**
- Least squares discriminator loss
- Reward formula: `max(0, 1 - 0.25*(D(s) - 1)²)`
- Higher discriminator training frequency (50 epochs)
- Weight decay regularization (0.0001)

✅ **Discriminator Network:**
- Fully-connected MLP with observation normalization
- Running mean/std normalization (EmpiricalNormalization)
- Linear output activation (no sigmoid/tanh)

✅ **Hyperparameters:**
- Discriminator learning rate: 5e-5
- Mini-batch size: 2048
- AdamW optimizer with epsilon=1e-5
- Gradient clipping
- Algorithm-specific epochs (GAIL: 10, AMP: 50)

### Key Differences from Loco-Mujoco:

1. **Reward Computation Timing:**
   - Loco-mujoco: Computes discriminator rewards during GAE calculation
   - This implementation: Computes during environment rollout
   - Impact: Minimal - both approaches work, slight difference in update dynamics

2. **Normalization Updates:**
   - Loco-mujoco: Updates statistics inline during forward pass (JAX style)
   - This implementation: Explicit `update()` calls (PyTorch style)
   - Impact: None - functionally equivalent

3. **Framework:**
   - Loco-mujoco: JAX + Flax + Optax
   - This implementation: PyTorch + RSL_RL
   - Full conversion from JAX functional style to PyTorch object-oriented style

### Verified Correctness:

The following were verified to exactly match the reference implementation:
- ✅ GAIL discriminator loss formula (with entropy term)
- ✅ AMP discriminator loss formula (least squares)
- ✅ GAIL reward computation
- ✅ AMP reward computation
- ✅ Target values (0/1 for GAIL, -1/1 for AMP)
- ✅ Network architectures
- ✅ Optimizer configuration (AdamW, eps, weight decay)

## References

For more detailed documentation, see the main [IMITATION_LEARNING_README.md](../../../IMITATION_LEARNING_README.md) in the Isaac Lab root directory.

## Citation

```bibtex
@inproceedings{peng2021amp,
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
```
