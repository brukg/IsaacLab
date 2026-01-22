# Navigation and Locomotion Quick Start Guide

This guide covers training for both legged robot navigation (H1) and mobile robot locomotion (Carter).

---

## Mobile Robot Locomotion (Carter - Differential Drive)

### Training Carter for Velocity Tracking

#### Flat Terrain (Easier - Start Here)

Train the Carter differential drive robot for velocity-tracking locomotion on flat terrain:

```bash
.\isaaclab.bat -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Velocity-Flat-Carter-v0 \
  --num_envs 4096 \
  --headless
```

**Training time**: ~30-60 minutes (depends on GPU)

#### Rough Terrain (More Challenging)

Train on rough terrain with obstacles:

```bash
.\isaaclab.bat -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Velocity-Rough-Carter-v0 \
  --num_envs 4096 \
  --headless
```

**Training time**: ~1-2 hours (depends on GPU)

### Playing/Evaluation

To evaluate a trained Carter policy:

```bash
# Flat terrain
.\isaaclab.bat -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Velocity-Flat-Carter-Play-v0 \
  --num_envs 50 \
  --checkpoint logs/rsl_rl/carter_flat/exported/policy.pt

# Rough terrain
.\isaaclab.bat -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Velocity-Rough-Carter-Play-v0 \
  --num_envs 50 \
  --checkpoint logs/rsl_rl/carter_rough/exported/policy.pt
```

### Key Differences from Legged Robots

- **Action Space**: Velocity control for wheel joints (not position control)
- **Movement**: Forward/backward and rotation only (no lateral movement)
- **Observations**: No foot contact or air time observations
- **Terrain**: Supports both flat and rough terrain

---

## Legged Robot Navigation (H1 Humanoid)

To use the H1 navigation environments, you need a pre-trained locomotion policy first.

## Step 1: Train H1 Flat Locomotion Policy

Train the low-level walking controller:

```bash
.\isaaclab.bat -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Velocity-Flat-H1-v0 \
  --headless
```

**Training time**: ~1-2 hours (depends on GPU)

The policy will automatically export to:
```
logs/rsl_rl/h1_flat/exported/policy.pt
```

## Step 2: Train Navigation Policy

Once the flat policy is trained, you can train navigation:

### Flat Terrain (Easier - Start Here)
```bash
.\isaaclab.bat -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Navigation-Flat-H1-Depth-RNN-v0 \
  --low_level_policy logs/rsl_rl/h1_flat/exported/policy.pt \
  --headless
```

### Rough Terrain (More Challenging)
```bash
.\isaaclab.bat -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Navigation-Rough-H1-Depth-RNN-v0 \
  --low_level_policy logs/rsl_rl/h1_flat/exported/policy.pt \
  --headless
```

**Note:** The `--low_level_policy` argument specifies your trained locomotion policy. Without it, the environment looks for a pre-trained policy in Isaac Nucleus.

## Available Navigation Environments

| Environment | Terrain | Vision | RNN | Description |
|-------------|---------|--------|-----|-------------|
| Isaac-Navigation-Flat-H1-v0 | Flat | No | No | Baseline (no vision) |
| Isaac-Navigation-Flat-H1-Depth-v0 | Flat | Depth | No | Depth camera only |
| Isaac-Navigation-Flat-H1-Depth-RNN-v0 | Flat | Depth | Yes | Depth + temporal memory |
| Isaac-Navigation-Flat-H1-Scanner-v0 | Flat | Scanner | No | Height scanner only |
| Isaac-Navigation-Flat-H1-DepthScanner-v0 | Flat | Both | No | Depth + scanner |
| Isaac-Navigation-Flat-H1-DepthScanner-RNN-v0 | Flat | Both | Yes | Full perception stack |
| Isaac-Navigation-Rough-H1-Vision-RNN-v0 | Rough | Depth | Yes | Rough terrain with depth + RNN |

## Testing in Warehouse/Hospital Environments

After training a navigation policy with depth camera + RNN, you can test it in realistic Isaac Sim environments. There are two variants:

### Flat-Based (Easier - For Flat Terrain Policies)

**Warehouse:**
```bash
.\isaaclab.bat -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Navigation-Warehouse-H1-Depth-RNN-v0 \
  --num_envs 16 \
  --checkpoint logs/rsl_rl/h1_navigation_depth_rnn/exported/policy.pt \
  --low_level_policy logs/rsl_rl/h1_flat/exported/policy.pt
```

**Hospital:**
```bash
.\isaaclab.bat -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Navigation-Hospital-H1-Depth-RNN-v0 \
  --num_envs 16 \
  --checkpoint logs/rsl_rl/h1_navigation_depth_rnn/exported/policy.pt \
  --low_level_policy logs/rsl_rl/h1_flat/exported/policy.pt
```

### Rough-Based (More Challenging - For Rough Terrain Policies)

**Warehouse:**
```bash
.\isaaclab.bat -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Navigation-Warehouse-H1-Vision-RNN-v0 \
  --num_envs 16 \
  --checkpoint logs/rsl_rl/h1_navigation_vision_rnn/exported/policy.pt \
  --low_level_policy logs/rsl_rl/h1_flat/exported/policy.pt
```

**Hospital:**
```bash
.\isaaclab.bat -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Navigation-Hospital-H1-Vision-RNN-v0 \
  --num_envs 16 \
  --checkpoint logs/rsl_rl/h1_navigation_vision_rnn/exported/policy.pt \
  --low_level_policy logs/rsl_rl/h1_flat/exported/policy.pt
```

**Notes:**
- Warehouse/hospital environments use fewer parallel environments (16) due to scene complexity
- These environments are for testing only, not training
- Requires both a navigation policy (`--checkpoint`) and a low-level locomotion policy (`--low_level_policy`)
- Use flat-based variants for policies trained on flat terrain, rough-based for rough terrain policies

For more details, see `source/isaaclab_tasks/isaaclab_tasks/manager_based/navigation/config/h1/README_WAREHOUSE.md`

## Troubleshooting

### Error: "Policy file not found"

You need to train the H1 flat policy first (Step 1).

### Error: "PytorchStreamReader failed"

The policy file is corrupted. Delete it and retrain:
```bash
rm logs/rsl_rl/h1_flat/exported/policy.pt
# Then re-run Step 1
```

### Using custom policy location

If your policy is in a different location:
```bash
--low_level_policy path/to/your/policy.pt
```

## For More Details

See `VISION_LOCOMOTION_GUIDE.md` for complete documentation.
