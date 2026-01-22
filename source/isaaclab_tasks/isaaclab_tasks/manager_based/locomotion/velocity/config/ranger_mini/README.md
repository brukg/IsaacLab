# Ranger Mini Omni-Wheel Robot Locomotion

This directory contains the configuration files for training an Agilex Ranger Mini omni-wheel mobile robot for velocity-tracking locomotion tasks.

## Overview

The Ranger Mini is an omni-directional mobile robot with 4 independent wheels, each having:
- **1 steering joint**: Controls wheel orientation for omni-directional movement
- **1 drive joint**: Controls wheel rotation speed

**Total: 8 actuated joints**

This allows the robot to move in any direction (forward, backward, sideways, diagonal) and rotate in place.

## Environments

### Flat Terrain
- **Isaac-Velocity-Flat-RangerMini-v0**: Training environment with flat terrain
- **Isaac-Velocity-Flat-RangerMini-Play-v0**: Evaluation environment with randomization disabled

## Key Features

1. **Action Space**: 8 DOF control (4 steering angles + 4 wheel velocities)
2. **Observations**: Base velocities, projected gravity, joint positions/velocities, velocity commands
3. **Omni-Directional Movement**: Can track velocity commands in X, Y, and rotational directions
4. **Rewards**:
   - Track linear velocity in X and Y directions
   - Track angular velocity around Z axis
   - Penalize tipping over and excessive torques
   - Maintain upright orientation

## Training

### Flat Terrain

To train the Ranger Mini robot for velocity tracking on flat terrain:

```bash
# Training with RSL-RL PPO on flat terrain
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Velocity-Flat-RangerMini-v0 \
    --num_envs 4096 \
    --headless
```

**Training time**: ~1-2 hours (8 DOF control is more complex than 2-wheel differential drive)

## Playing/Evaluation

To evaluate a trained policy:

```bash
# Play with trained policy (flat terrain)
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
    --task Isaac-Velocity-Flat-RangerMini-Play-v0 \
    --num_envs 50 \
    --checkpoint logs/rsl_rl/ranger_mini_flat/exported/policy.pt
```

## Configuration Structure

```
ranger_mini/
├── __init__.py                  # Environment registration
├── flat_env_cfg.py             # Flat terrain configuration
├── README.md                    # This file
└── agents/
    ├── __init__.py
    └── rsl_rl_ppo_cfg.py       # PPO training configuration
```

## Joint Structure

From the URDF, the 8 joints are:

**Steering Joints (Position Control):**
- `fl_steering_wheel` (front-left)
- `fr_steering_wheel` (front-right)
- `rl_steering_wheel` (rear-left)
- `rr_steering_wheel` (rear-right)

**Drive Joints (Velocity Control):**
- `fl_wheel` (front-left)
- `fr_wheel` (front-right)
- `rl_wheel` (rear-left)
- `rr_wheel` (rear-right)

## Notes

- The Ranger Mini uses omni-wheel kinematics, which is more complex than differential drive
- The policy needs to learn coordinated control of both steering and drive joints
- Lateral movement (Y-axis) is enabled unlike differential drive robots
- The robot can perform complex maneuvers like diagonal movement and rotation while translating
- Steering joints use position control (revolute joints with limits: -2.1 to 2.1 rad)
- Drive joints use velocity control (continuous joints)

## References

- [Agilex Ranger Mini Product Page](https://www.agilex.ai/products/ranger-mini)
- [AgileX Robotics GitHub](https://github.com/agilexrobotics)
