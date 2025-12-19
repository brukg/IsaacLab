"""AMP-style observation functions for trajectory-based imitation learning.

This module provides observation functions for computing reference motion observations
from trajectory data, as well as current robot body site observations, matching the
observation space used in loco-mujoco AMP training.
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import SceneEntityCfg


def obs_current_site_positions(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Current robot body site positions relative to root.

    This computes the positions of specified body sites (pelvis, torso, head, limbs)
    relative to the robot's root position. This matches the current_site_pos observations
    in loco-mujoco.

    Args:
        env: The ManagerBasedRLEnv environment.
        asset_cfg: Configuration for the articulation asset.

    Returns:
        Tensor of shape (num_envs, 42) containing flattened relative positions for 14 sites.
    """
    asset = env.scene[asset_cfg.name]

    # Get site body IDs from trajectory manager config
    site_names = env.trajectory_manager.site_names
    site_ids = [asset.find_bodies(name)[0][0] for name in site_names]

    # Get root position (num_envs, 3)
    root_pos = asset.data.root_pos_w

    # Get site positions (num_envs, num_sites, 3)
    site_positions = asset.data.body_pos_w[:, site_ids, :]

    # Make relative to root
    relative_pos = site_positions - root_pos.unsqueeze(1)

    # Flatten to (num_envs, num_sites * 3) = (num_envs, 42)
    return relative_pos.reshape(env.num_envs, -1)


def obs_current_site_velocities(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Current robot body site linear velocities.

    This computes the linear velocities of specified body sites.

    Args:
        env: The ManagerBasedRLEnv environment.
        asset_cfg: Configuration for the articulation asset.

    Returns:
        Tensor of shape (num_envs, 42) containing flattened velocities for 14 sites.
    """
    asset = env.scene[asset_cfg.name]

    # Get site body IDs
    site_names = env.trajectory_manager.site_names
    site_ids = [asset.find_bodies(name)[0][0] for name in site_names]

    # Get site velocities (num_envs, num_sites, 3)
    site_velocities = asset.data.body_lin_vel_w[:, site_ids, :]

    # Flatten to (num_envs, num_sites * 3) = (num_envs, 42)
    return site_velocities.reshape(env.num_envs, -1)


def obs_current_site_orientations(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Current robot body site orientations as 6D rotation representation.

    This computes the orientations of specified body sites using a 6D rotation
    representation (first two columns of the rotation matrix). This is more
    continuous and easier to learn than quaternions or Euler angles.

    Args:
        env: The ManagerBasedRLEnv environment.
        asset_cfg: Configuration for the articulation asset.

    Returns:
        Tensor of shape (num_envs, 84) containing flattened 6D orientations for 14 sites.
    """
    asset = env.scene[asset_cfg.name]

    # Get site body IDs
    site_names = env.trajectory_manager.site_names
    site_ids = [asset.find_bodies(name)[0][0] for name in site_names]

    # Get site quaternions (num_envs, num_sites, 4)
    site_quats = asset.data.body_quat_w[:, site_ids, :]

    # Convert quaternions to rotation matrices (num_envs, num_sites, 3, 3)
    site_rotmats = math_utils.matrix_from_quat(site_quats)

    # Extract first 2 columns for 6D representation (num_envs, num_sites, 3, 2)
    # Flatten to (num_envs, num_sites * 6) = (num_envs, 84)
    orient_6d = site_rotmats[..., :, :2].reshape(env.num_envs, -1)

    return orient_6d


def obs_traj_joint_pos(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Reference trajectory joint positions.

    This retrieves the joint positions from the reference motion trajectory.
    The positions exclude x,y translation (as in loco-mujoco) and include:
    [z, qw, qx, qy, qz, joint1, joint2, ...] = 24 dimensions.

    Args:
        env: The ManagerBasedRLEnv environment.

    Returns:
        Tensor of shape (num_envs, 24) containing reference joint positions.
    """
    # Get reference motion for all environments
    env_ids = torch.arange(env.num_envs, device=env.device)
    ref_motion = env.trajectory_manager.get_reference_motion(env_ids)

    # Extract qpos from reference motion
    # qpos format: [x, y, z, qw, qx, qy, qz, joint1, joint2, ...]
    # We want: [z, qw, qx, qy, qz, joint1, joint2, ...] = 24 dims
    qpos = ref_motion['qpos']

    # Skip x, y (indices 0, 1), take z and quaternion (indices 2-6), then remaining joints
    qpos_filtered = torch.cat([qpos[:, 2:7], qpos[:, 7:]], dim=1)

    return qpos_filtered


def obs_traj_joint_vel(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Reference trajectory joint velocities.

    This retrieves the joint velocities from the reference motion trajectory (25 dimensions).

    Args:
        env: The ManagerBasedRLEnv environment.

    Returns:
        Tensor of shape (num_envs, 25) containing reference joint velocities.
    """
    # Get reference motion for all environments
    env_ids = torch.arange(env.num_envs, device=env.device)
    ref_motion = env.trajectory_manager.get_reference_motion(env_ids)

    return ref_motion['qvel']


def obs_traj_site_positions(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Reference trajectory site positions relative to root.

    This retrieves the body site positions from the reference motion trajectory
    and makes them relative to the root position.

    Args:
        env: The ManagerBasedRLEnv environment.

    Returns:
        Tensor of shape (num_envs, 42) containing reference site positions.
    """
    # Get reference motion for all environments
    env_ids = torch.arange(env.num_envs, device=env.device)
    ref_motion = env.trajectory_manager.get_reference_motion(env_ids)

    # Get site positions from reference motion (num_envs, num_sites, 3)
    site_xpos = ref_motion['site_xpos']

    # Get root position from reference qpos (num_envs, 3)
    root_pos = ref_motion['qpos'][:, :3]

    # Make relative to root
    relative_pos = site_xpos - root_pos.unsqueeze(1)

    # Flatten to (num_envs, num_sites * 3) = (num_envs, 42)
    return relative_pos.reshape(env.num_envs, -1)


def obs_traj_site_orientations(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Reference trajectory site orientations as 6D representation.

    This retrieves the body site orientations from the reference motion trajectory
    and converts them to a 6D rotation representation.

    Args:
        env: The ManagerBasedRLEnv environment.

    Returns:
        Tensor of shape (num_envs, 84) containing reference site orientations.
    """
    # Get reference motion for all environments
    env_ids = torch.arange(env.num_envs, device=env.device)
    ref_motion = env.trajectory_manager.get_reference_motion(env_ids)

    # site_xmat is flattened 3x3 rotation matrix (num_envs, num_sites, 9)
    site_xmat = ref_motion['site_xmat']

    # Reshape to rotation matrices (num_envs, num_sites, 3, 3)
    site_rotmat = site_xmat.reshape(env.num_envs, -1, 3, 3)

    # Extract first 2 columns for 6D representation (num_envs, num_sites, 3, 2)
    # Flatten to (num_envs, num_sites * 6) = (num_envs, 84)
    orient_6d = site_rotmat[..., :, :2].reshape(env.num_envs, -1)

    return orient_6d


def obs_traj_site_velocities(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Reference trajectory site velocities.

    This computes site velocities from the reference motion trajectory by taking
    finite differences between consecutive frames.

    Note: This is a simplified implementation that returns zeros. A complete
    implementation would store the previous frame and compute velocities as:
    vel = (current_pos - previous_pos) / dt

    Args:
        env: The ManagerBasedRLEnv environment.

    Returns:
        Tensor of shape (num_envs, 42) containing reference site velocities.
    """
    # TODO: Implement proper velocity computation from consecutive frames
    # For now, return zeros as a placeholder
    return torch.zeros(env.num_envs, 42, dtype=torch.float32, device=env.device)
