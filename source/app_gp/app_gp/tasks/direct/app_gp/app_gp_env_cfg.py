# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

import isaaclab.sim as sim_utils
from isaaclab.actuators.actuator_cfg import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.sensors import TiledCamera, TiledCameraCfg


@configclass
class AppGpEnvCfg(DirectRLEnvCfg):
    # env
    episode_length_s = 8.3333  # 500 timesteps
    decimation = 2
    action_space = 8
    observation_space = 20 # 2x8+4
    state_space = 0

    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 120,
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )

    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4096, env_spacing=3.0, replicate_physics=True, clone_in_fabric=True
    )

    # robot
    robot = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path="/home/aaa/yancow/app_gp/source/piper.usd",  # 改为 Piper USD 绝对路径
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=5.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False, solver_position_iteration_count=12, solver_velocity_iteration_count=1
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={
                "joint1": 0.0,
                "joint2": 1.2,
                "joint3": -1.2,
                "joint4": 0.0,
                "joint5": 1.2,
                "joint6": 0.0,
                # 对向滑动爪：一正一负作为“半开”
                "joint7": 0.02,   # [0, 0.05]
                "joint8": -0.02,  # [-0.05, 0]
            },
            pos=(1.0, 0.0, 0.8),
            rot=(0.0, 0.0, 0.0, 1.0),
        ),
        actuators={
            "piper_arm": ImplicitActuatorCfg(
                joint_names_expr=["joint[1-6]"],
                stiffness=80.0, damping=6.0,
            ),
            "piper_gripper": ImplicitActuatorCfg(
                joint_names_expr=["joint7", "joint8"],
                stiffness=2e3, damping=1e2,
            ),
        },
    )

    # ground plane
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )

    action_scale = 6.0
    dof_velocity_scale = 0.1

    # reward scales
    dist_reward_scale = 1.5
    action_penalty_scale = 0.05
    collision_penalty_scale = 1.5
    eef_collision_threshold = 0.05
    time_penalty_interval = 50
    time_penalty_scale = 0.01
    orient_reward_scale = 1.0

    # 桌子
    table: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Table",
        spawn=sim_utils.CuboidCfg(
            size=(2.0, 1.2, 0.8),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.4, 0.4, 0.4)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0.0, 0.4)),
    )

    # 四面墙：围出 ~ 3.0 x 3.0
    wall_w: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Walls/WallW",
        spawn=sim_utils.CuboidCfg(
            size=(0.05, 3.0, 2.5),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.8, 0.8)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-1.0, 0.0, 1.25)),
    )
    wall_e: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Walls/WallE",
        spawn=sim_utils.CuboidCfg(
            size=(0.05, 3.0, 2.5),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.8, 0.8)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(2.0, 0.0, 1.25)),
    )
    wall_s: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Walls/WallS",
        spawn=sim_utils.CuboidCfg(
            size=(3.0, 0.05, 2.5),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.8, 0.8)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, -1.5, 1.25)),
    )
    wall_n: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Walls/WallN",
        spawn=sim_utils.CuboidCfg(
            size=(3.0, 0.05, 2.5),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.8, 0.8)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 1.5, 1.25)),
    )

    # 方块（抓取目标）
    block: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Block",
        spawn=sim_utils.CuboidCfg(
            size=(0.06, 0.06, 0.06),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.2),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.2, 0.2)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.8, 0.0, 0.825)),
    )

    # 目标位置（比例）
    target_x_ratio_range = (0.50, 0.60)
    target_y_ratio_range = (-0.20, 0.20)

    # 障碍采样（比例/角度）
    obs_dist_ratio_range = (0.25, 0.85)
    obs_angle_deg_range = (-15.0, 15.0)

    front_margin_ratio = 0.10
    back_gap_ratio = 0.08

    # 抖动（米）与轴向扰动（度）
    pos_jitter_xy = 0.01
    axis_phi_deg = (-12.0, 12.0)
    tangent_angle_deg = 15.0

    objs_sizes = [
        (0.06, 0.06, 0.06),
        (0.06, 0.06, 0.06),
        (0.06, 0.06, 0.06),
    ]

@configclass
class AppGpVisionEnvCfg(AppGpEnvCfg):
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=1024, env_spacing=3.0, replicate_physics=True, clone_in_fabric=True)
    num_grasp_poses = 0

    # 腕部 D435（用深度即可；若要 RGB-D 可加 "rgb"）
    tiled_camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="/World/envs/env_.*/Robot/link6/wrist_cam",
        data_types=["distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=15.0, focus_distance=400.0, horizontal_aperture=28.0, clipping_range=(0.05, 1.2)
        ),
        width=128, height=96,
        offset=TiledCameraCfg.OffsetCfg(pos=(0.06, 0.0, 0.10), rot=(-0.7071, 0.0, 0.0, 0.7071), convention="ros"),
    )

    observation_space = 20 + 128 * 96 + 7 * num_grasp_poses