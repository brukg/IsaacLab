# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""H1 navigation in warehouse and hospital environments using Isaac Sim assets."""

from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils import configclass

from .navigation_env_cfg import H1NavigationDepthEnvCfg, H1NavigationRoughVisionEnvCfg


@configclass
class H1NavigationWarehouseEnvCfg(H1NavigationDepthEnvCfg):
    """H1 navigation in warehouse environment with depth camera + RNN.

    This configuration uses the Isaac Sim Simple Warehouse environment
    for real-world-like navigation testing.
    """

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # Replace terrain with warehouse USD
        self.scene.terrain = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="usd",
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Environments/Simple_Warehouse/warehouse.usd",
        )

        # Adjust for warehouse environment
        self.scene.num_envs = 16  # Fewer envs for complex scene
        self.scene.env_spacing = 5.0  # More spacing for warehouse

        # Disable observation noise for cleaner warehouse testing
        self.observations.policy.enable_corruption = False


@configclass
class H1NavigationHospitalEnvCfg(H1NavigationDepthEnvCfg):
    """H1 navigation in hospital environment with depth camera + RNN.

    This configuration uses the Isaac Sim Hospital environment
    for indoor navigation testing.
    """

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # Replace terrain with hospital USD
        self.scene.terrain = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="usd",
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Environments/Hospital/hospital.usd",
        )

        # Adjust for hospital environment
        self.scene.num_envs = 16  # Fewer envs for complex scene
        self.scene.env_spacing = 5.0  # More spacing for hospital

        # Disable observation noise for cleaner testing
        self.observations.policy.enable_corruption = False


@configclass
class H1NavigationWarehouseRoughEnvCfg(H1NavigationRoughVisionEnvCfg):
    """H1 navigation in warehouse environment with depth camera + RNN (rough terrain base).

    This configuration uses the Isaac Sim Simple Warehouse environment
    with rough terrain navigation capabilities for more challenging scenarios.
    """

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # Replace terrain with warehouse USD
        self.scene.terrain = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="usd",
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Environments/Simple_Warehouse/warehouse.usd",
        )

        # Adjust for warehouse environment
        self.scene.num_envs = 16  # Fewer envs for complex scene
        self.scene.env_spacing = 5.0  # More spacing for warehouse

        # Disable observation noise for cleaner warehouse testing
        self.observations.policy.enable_corruption = False


@configclass
class H1NavigationHospitalRoughEnvCfg(H1NavigationRoughVisionEnvCfg):
    """H1 navigation in hospital environment with depth camera + RNN (rough terrain base).

    This configuration uses the Isaac Sim Hospital environment
    with rough terrain navigation capabilities for indoor navigation testing.
    """

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # Replace terrain with hospital USD
        self.scene.terrain = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="usd",
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Environments/Hospital/hospital.usd",
        )

        # Adjust for hospital environment
        self.scene.num_envs = 16  # Fewer envs for complex scene
        self.scene.env_spacing = 5.0  # More spacing for hospital

        # Disable observation noise for cleaner testing
        self.observations.policy.enable_corruption = False
