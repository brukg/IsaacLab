# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for H1 humanoid with AMP trajectory mimic observations."""

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
from isaaclab_tasks.manager_based.locomotion.trajectory_manager import TrajectoryManagerCfg

from .flat_env_cfg import H1FlatEnvCfg


@configclass
class AMPObservationsCfg:
    """AMP-style observations for policy (434 dims total)."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group matching loco-mujoco AMP training.

        Total: 434 dimensions
        - 49 dims: Base robot observations
        - 168 dims: Current robot site observations
        - 217 dims: Trajectory goal observations
        """

        # Base robot observations (49 dims)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])})  # 19 dims
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])})  # 19 dims
        root_height = ObsTerm(func=mdp.base_pos_z, params={"asset_cfg": SceneEntityCfg("robot")})  # 1 dim
        root_quat = ObsTerm(func=mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg("robot")})  # 4 dims
        root_lin_vel = ObsTerm(func=mdp.base_lin_vel, params={"asset_cfg": SceneEntityCfg("robot")})  # 3 dims
        root_ang_vel = ObsTerm(func=mdp.base_ang_vel, params={"asset_cfg": SceneEntityCfg("robot")})  # 3 dims

        # Current robot site observations (168 dims)
        current_site_pos = ObsTerm(func=mdp.obs_current_site_positions, params={"asset_cfg": SceneEntityCfg("robot")})  # 42 dims
        current_site_vel = ObsTerm(func=mdp.obs_current_site_velocities, params={"asset_cfg": SceneEntityCfg("robot")})  # 42 dims
        current_site_orient = ObsTerm(func=mdp.obs_current_site_orientations, params={"asset_cfg": SceneEntityCfg("robot")})  # 84 dims

        # Trajectory goal observations (217 dims)
        traj_joint_pos = ObsTerm(func=mdp.obs_traj_joint_pos)  # 24 dims
        traj_joint_vel = ObsTerm(func=mdp.obs_traj_joint_vel)  # 25 dims
        traj_site_pos = ObsTerm(func=mdp.obs_traj_site_positions)  # 42 dims
        traj_site_orient = ObsTerm(func=mdp.obs_traj_site_orientations)  # 84 dims
        traj_site_vel = ObsTerm(func=mdp.obs_traj_site_velocities)  # 42 dims

        # Explicitly disable parent class observations to prevent inheritance
        projected_gravity = None
        velocity_commands = None
        actions = None
        height_scan = None

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()


@configclass
class H1AMPMimicEnvCfg(H1FlatEnvCfg):
    """H1 humanoid with AMP trajectory mimic observations.

    This configuration creates a task for testing policies trained with loco-mujoco
    AMP (Adversarial Motion Priors). It includes 434 dimensions of observations
    to match loco-mujoco training.
    """

    # Trajectory configuration
    trajectory: TrajectoryManagerCfg = TrajectoryManagerCfg(
        trajectory_path="D:/signalbotics/loco-mujoco/examples/training_examples/jax_amp/expert_traj.npz",
        site_names=[
            "pelvis",
            "torso_link",
            "left_shoulder_pitch_link",
            "left_shoulder_roll_link",
            "left_elbow_link",
            "right_shoulder_pitch_link",
            "right_shoulder_roll_link",
            "right_elbow_link",
            "left_hip_pitch_link",
            "left_knee_link",
            "left_ankle_link",
            "right_hip_pitch_link",
            "right_knee_link",
            "right_ankle_link"
        ]
    )

    def __post_init__(self):
        # Post init of parent
        super().__post_init__()

        # Replace observations with AMP-style observations
        self.observations = AMPObservationsCfg()


@configclass
class H1AMPMimicEnvCfg_PLAY(H1AMPMimicEnvCfg):
    """Play configuration for H1 AMP mimic task.

    This is used for testing/playing trained policies. It:
    - Reduces number of environments
    - Disables randomization
    - Removes external disturbances
    """

    def __post_init__(self) -> None:
        # Post init of parent
        super().__post_init__()

        # Make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5

        # Disable randomization for play
        self.observations.policy.enable_corruption = False

        # Remove random pushing
        self.events.base_external_force_torque = None
        self.events.push_robot = None
