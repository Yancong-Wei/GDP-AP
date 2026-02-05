# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch

from isaacsim.core.utils.stage import get_current_stage
from isaacsim.core.utils.torch.transformations import tf_combine, tf_inverse
from pxr import UsdGeom

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import sample_uniform
from isaaclab.assets import Articulation, RigidObject
from isaaclab.sensors import TiledCamera
import isaacsim.core.utils.prims as prim_utils
from .app_gp_env_cfg import AppGpEnvCfg
from isaaclab.assets import RigidObjectCfg

class AppGpEnv(DirectRLEnv):
    # pre-physics step calls
    #   |-- _pre_physics_step(action)
    #   |-- _apply_action()
    # post-physics step calls
    #   |-- _get_dones()
    #   |-- _get_rewards()
    #   |-- _reset_idx(env_ids)
    #   |-- _get_observations()

    cfg: AppGpEnvCfg

    def __init__(self, cfg: AppGpEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        def get_env_local_pose(env_pos: torch.Tensor, xformable: UsdGeom.Xformable, device: torch.device):
            """Compute pose in env-local coordinates"""
            world_transform = xformable.ComputeLocalToWorldTransform(0)
            world_pos = world_transform.ExtractTranslation()
            world_quat = world_transform.ExtractRotationQuat()

            px = world_pos[0] - env_pos[0]
            py = world_pos[1] - env_pos[1]
            pz = world_pos[2] - env_pos[2]
            qx = world_quat.imaginary[0]
            qy = world_quat.imaginary[1]
            qz = world_quat.imaginary[2]
            qw = world_quat.real

            return torch.tensor([px, py, pz, qw, qx, qy, qz], device=device)

        self.dt = self.cfg.sim.dt * self.cfg.decimation
        self.num_grasp_poses = self.cfg.num_grasp_poses
        # create auxiliary variables for computing applied action, observations and rewards
        self.robot_dof_lower_limits = self._robot.data.soft_joint_pos_limits[0, :, 0].to(device=self.device)
        self.robot_dof_upper_limits = self._robot.data.soft_joint_pos_limits[0, :, 1].to(device=self.device)

        self.robot_dof_speed_scales = torch.ones_like(self.robot_dof_lower_limits)
        self.robot_dof_speed_scales[self._robot.find_joints("joint7")[0]] = 0.1
        self.robot_dof_speed_scales[self._robot.find_joints("joint8")[0]] = 0.1

        self.robot_dof_targets = torch.zeros((self.num_envs, self._robot.num_joints), device=self.device)

        stage = get_current_stage()
        hand_pose = get_env_local_pose(
            self.scene.env_origins[0],
            UsdGeom.Xformable(stage.GetPrimAtPath("/World/envs/env_0/Robot/link6")),
            self.device,
        )
        lfinger_pose = get_env_local_pose(
            self.scene.env_origins[0],
            UsdGeom.Xformable(stage.GetPrimAtPath("/World/envs/env_0/Robot/link7")),
            self.device,
        )
        rfinger_pose = get_env_local_pose(
            self.scene.env_origins[0],
            UsdGeom.Xformable(stage.GetPrimAtPath("/World/envs/env_0/Robot/link8")),
            self.device,
        )

        finger_pose = torch.zeros(7, device=self.device)
        finger_pose[0:3] = (lfinger_pose[0:3] + rfinger_pose[0:3]) / 2.0
        finger_pose[3:7] = lfinger_pose[3:7]
        hand_pose_inv_rot, hand_pose_inv_pos = tf_inverse(hand_pose[3:7], hand_pose[0:3])

        robot_local_grasp_pose_rot, robot_local_pose_pos = tf_combine(
            hand_pose_inv_rot, hand_pose_inv_pos, finger_pose[3:7], finger_pose[0:3]
        )
        robot_local_pose_pos += torch.tensor([0, 0.04, 0], device=self.device)
        self.robot_local_grasp_pos = robot_local_pose_pos.repeat((self.num_envs, 1))
        self.robot_local_grasp_rot = robot_local_grasp_pose_rot.repeat((self.num_envs, 1))

        # 方块顶部中央（方块半高 0.025，上取 0.03 留一点余量）
        block_local_grasp_pose = torch.tensor([0.0, 0.0, 0.03, 1.0, 0.0, 0.0, 0.0], device=self.device)
        self.block_local_grasp_pos = block_local_grasp_pose[0:3].repeat((self.num_envs, 1))
        self.block_local_grasp_rot = block_local_grasp_pose[3:7].repeat((self.num_envs, 1))


        self.hand_link_idx = self._robot.find_bodies("link6")[0][0]
        self.left_finger_link_idx = self._robot.find_bodies("link7")[0][0]

        self.robot_grasp_rot = torch.zeros((self.num_envs, 4), device=self.device)
        self.robot_grasp_pos = torch.zeros((self.num_envs, 3), device=self.device)
        self.block_grasp_rot = torch.zeros((self.num_envs, 4), device=self.device)
        self.block_grasp_pos = torch.zeros((self.num_envs, 3), device=self.device)
        
    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot
        self._block = RigidObject(self.cfg.block)
        self.scene.rigid_objects["block"] = self._block

        if hasattr(self.cfg, "tiled_camera"):
            self._wrist_cam = TiledCamera(self.cfg.tiled_camera)
            self.scene.sensors["wrist_cam"] = self._wrist_cam
        if hasattr(self.cfg, "table"):
            self._table = RigidObject(self.cfg.table)
            self.scene.rigid_objects["table"] = self._table
        
        wall_names = ["wall_w", "wall_e", "wall_s", "wall_n"]
        if any(hasattr(self.cfg, n) for n in wall_names):
            prim_utils.create_prim("/World/envs/env_0/Walls", "Xform")
            for name in wall_names:
                if hasattr(self.cfg, name):
                    wall_cfg = getattr(self.cfg, name)
                    wall_obj = RigidObject(wall_cfg)
                    setattr(self, f"_{name}", wall_obj)
                    self.scene.rigid_objects[name] = wall_obj

        # 多物块：障碍（o0..oj-1），目标为 block (oj)
        self._extra_blocks = []
        if hasattr(self.cfg, "objs_sizes") and len(self.cfg.objs_sizes) > 0:
            # 按尺寸从小到大排序：小的靠近基座，大的更远；目标仍在最远
            sizes_sorted = sorted(self.cfg.objs_sizes, key=lambda s: max(s), reverse=False)
            prim_utils.create_prim("/World/envs/env_0/Objs", "Xform")
            for i, sz in enumerate(sizes_sorted):
                cfg_i = RigidObjectCfg(
                    prim_path=f"/World/envs/env_.*/Objs/Obj{i}",
                    spawn=sim_utils.CuboidCfg(
                        size=tuple(sz),
                        collision_props=sim_utils.CollisionPropertiesCfg(),
                        rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                        mass_props=sim_utils.MassPropertiesCfg(mass=0.2),
                        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.2 + 0.15 * i, 0.9)),
                    ),
                    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.8, 0.0, 0.825)),
                )
                obj = RigidObject(cfg_i)
                self.scene.rigid_objects[f"obj_{i}"] = obj
                self._extra_blocks.append(obj)
            self._obstacle_scales = torch.tensor([max(s) for s in sizes_sorted], device=self.device)
        else:
            self._obstacle_scales = torch.tensor([], device=self.device)
        self._target_scale = torch.tensor(max(self.cfg.block.spawn.size), device=self.device)

        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)

        # clone and replicate
        self.scene.clone_environments(copy_from_source=False)
        # we need to explicitly filter collisions for CPU simulation
        if (str(self.device) == "cpu") or (hasattr(self.device, "type") and self.device.type == "cpu"):
            self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])

        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)


    def _pre_physics_step(self, actions: torch.Tensor):
        self.actions = actions.clone().clamp(-1.0, 1.0)
        targets = self.robot_dof_targets + self.robot_dof_speed_scales * self.dt * self.actions * self.cfg.action_scale
        self.robot_dof_targets[:] = torch.clamp(targets, self.robot_dof_lower_limits, self.robot_dof_upper_limits)

    def _apply_action(self):
        self._robot.set_joint_position_target(self.robot_dof_targets)

    # post-physics step calls

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        d = torch.norm(self.robot_grasp_pos - self.block_grasp_pos, p=2, dim=-1)
        terminated = d < 0.03
        truncated = self.episode_length_buf >= self.max_episode_length - 1
        return terminated, truncated

    def _get_rewards(self) -> torch.Tensor:
        # Refresh the intermediate values after the physics steps
        self._compute_intermediate_values()
        return self._compute_rewards(
            self.actions,
            self.robot_grasp_pos,
            self.block_grasp_pos,
            self.cfg.dist_reward_scale,
            self.cfg.action_penalty_scale,
            self.cfg.collision_penalty_scale,
        )

    def _reset_idx(self, env_ids: torch.Tensor | None):
        super()._reset_idx(env_ids)
        # robot state
        joint_pos = self._robot.data.default_joint_pos[env_ids] + sample_uniform(
            -0.125,
            0.125,
            (len(env_ids), self._robot.num_joints),
            self.device,
        )
        joint_pos = torch.clamp(joint_pos, self.robot_dof_lower_limits, self.robot_dof_upper_limits)
        joint_vel = torch.zeros_like(joint_pos)
        self._robot.set_joint_position_target(joint_pos, env_ids=env_ids)
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)

        # 多物块放置
        if hasattr(self, "_extra_blocks") and len(self._extra_blocks) > 0:
            M = len(env_ids)
            base_xy = self._robot.data.root_pos_w[env_ids, 0:2]     # 基座位置
            # 桌面中心、顶面 和 半长宽
            table_center = self._table.data.root_pos_w[env_ids, 0:2]
            table_top = self._table.data.root_pos_w[env_ids, 2] + 0.5 * self.cfg.table.spawn.size[2]
            half_sizes = torch.tensor(self.cfg.table.spawn.size[0:2], device=self.device) * 0.5

            u = table_center - base_xy    # 基轴
            u_norm = torch.norm(u, dim=-1, keepdim=True)
            u = torch.where(u_norm > 1e-6, u / u_norm, torch.tensor([[1.0, 0.0]], device=self.device))
            phi_min, phi_max = getattr(self.cfg, "axis_phi_deg", (-20.0, 20.0))
            phi = (torch.rand(M, device=self.device) * (phi_max - phi_min) + phi_min) * torch.pi / 180.0
            cos_p = torch.cos(phi); sin_p = torch.sin(phi)
            rot_p = torch.stack([torch.stack([cos_p, -sin_p], dim=-1), torch.stack([sin_p, cos_p], dim=-1)], dim=-2)
            u_axis = torch.einsum("nij,nj->ni", rot_p, u)
            u_axis = torch.where(torch.norm(u_axis, dim=-1, keepdim=True) > 1e-6, u_axis, u)
            to_table = table_center - base_xy
            flip = (torch.sum(u_axis * to_table, dim=-1, keepdim=True) < 0)
            u_axis = torch.where(flip, -u_axis, u_axis)

            axis_extent = torch.abs(u_axis[:, 0]) * half_sizes[0] + torch.abs(u_axis[:, 1]) * half_sizes[1]
            axis_len = 2.0 * axis_extent
            near_edge = table_center - u_axis * axis_extent.unsqueeze(-1)

            # 采样参数
            pos_jitter = getattr(self.cfg, "pos_jitter_xy", 0.0)

            s_obs = self._obstacle_scales
            s_tgt = self._target_scale
            if s_obs.numel() > 0:
                s_pairs = torch.cat([s_obs, s_tgt.unsqueeze(0)], dim=0)
                D_pairs = 0.5 * (s_pairs[:-1] + s_pairs[1:])
            else:
                D_pairs = torch.tensor([], device=self.device)

            # 1) 目标先放：比例矩形（沿轴向 x 比例，沿法向 y 比例）
            tx_min, tx_max = getattr(self.cfg, "target_x_ratio_range", (0.80, 0.95))
            ty_min, ty_max = getattr(self.cfg, "target_y_ratio_range", (-0.20, 0.20))
            x_ratio = torch.rand(M, device=self.device) * (tx_max - tx_min) + tx_min
            y_ratio = torch.rand(M, device=self.device) * (ty_max - ty_min) + ty_min
            margin_t = 0.5 * s_tgt
            dist_t = x_ratio * (axis_len - margin_t)  # 沿轴向的距离
            v_axis = torch.stack([-u_axis[:, 1], u_axis[:, 0]], dim=-1)
            pos_t = near_edge + u_axis * dist_t.unsqueeze(-1) + v_axis * (y_ratio.unsqueeze(-1) * half_sizes[1])
            # 桌面裁剪（留目标半边）
            # 投影到桌坐标：center + u_axis*a + v_axis*b，|a|<=axis_extent-margin_t, |b|<=half_sizes[1]-margin_t
            a = torch.sum((pos_t - table_center) * u_axis, dim=-1, keepdim=True)
            b = torch.sum((pos_t - table_center) * v_axis, dim=-1, keepdim=True)
            a = torch.clamp(a, -axis_extent.unsqueeze(-1) + margin_t, axis_extent.unsqueeze(-1) - margin_t)
            b = torch.clamp(b, -half_sizes[1] + margin_t, half_sizes[1] - margin_t)
            pos_t = table_center + u_axis * a + v_axis * b

            # 2) 放置障碍：按“基座→目标”为基轴，扇形角 + 距离比例，按体积从近到远
            K = len(self._extra_blocks)
            # 基轴：基座→目标
            base_axis = pos_t - base_xy
            base_axis_norm = torch.norm(base_axis, dim=-1, keepdim=True)
            base_axis = torch.where(base_axis_norm > 1e-6, base_axis / base_axis_norm, u_axis)

            # 距离比例与角度范围
            rmin, rmax = getattr(self.cfg, "obs_dist_ratio_range", (0.25, 0.85))
            amin, amax = getattr(self.cfg, "obs_angle_deg_range", (-15.0, 15.0))
            amin = amin * torch.pi / 180.0
            amax = amax * torch.pi / 180.0

            # 前后安全距离（按目标距离的比例）
            front_margin = getattr(self.cfg, "front_margin_ratio", 0.10) * base_axis_norm.squeeze(-1)
            back_gap = getattr(self.cfg, "back_gap_ratio", 0.08) * base_axis_norm.squeeze(-1)

            # 生成单调递增的距离比例序列（线性 + 轻抖动）
            ks = torch.arange(1, K + 1, device=self.device, dtype=torch.float32)
            frac = ks / float(K + 1)  # [K]
            frac = frac.unsqueeze(0).repeat(M, 1)  # [M,K]
            rho = rmin + frac * (rmax - rmin)
            rho = rho + (torch.rand_like(rho) * 2.0 - 1.0) * 0.05  # ±0.05 抖动
            rho = torch.clamp(rho, rmin, rmax)
            rho, _ = torch.sort(rho, dim=1)

            # 转实际距离并应用安全前沿/后距
            tgt_dist = base_axis_norm.squeeze(-1)  # [M]
            r_all = rho * tgt_dist.unsqueeze(-1)   # [M,K]
            r_all = torch.clamp(r_all, front_margin.unsqueeze(-1) + 0.5 * s_obs[0], tgt_dist.unsqueeze(-1) - back_gap.unsqueeze(-1))

            for k, obj in enumerate(self._extra_blocks):
                Dk = D_pairs[k] if D_pairs.numel() > 0 else s_tgt
                margin_k = 0.5 * s_obs[k]
                # 本障碍的目标距离（相对基座）
                dist_k = r_all[:, k]

                # 扇形角度相对“基座→目标”
                theta = torch.rand(M, device=self.device) * (amax - amin) + amin
                c = torch.cos(theta); s = torch.sin(theta)
                rot_k = torch.stack([torch.stack([c, -s], dim=-1), torch.stack([s, c], dim=-1)], dim=-2)
                dir_k = torch.einsum("nij,nj->ni", rot_k, base_axis)

                pos_xy = base_xy + dir_k * dist_k.unsqueeze(-1)
                # 桌面裁剪（保留自身半径边距）
                a = torch.sum((pos_xy - table_center) * u_axis, dim=-1, keepdim=True)
                b = torch.sum((pos_xy - table_center) * v_axis, dim=-1, keepdim=True)
                a = torch.clamp(a, -axis_extent.unsqueeze(-1) + margin_k, axis_extent.unsqueeze(-1) - margin_k)
                b = torch.clamp(b, -half_sizes[1] + margin_k, half_sizes[1] - margin_k)
                pos_xy = table_center + u_axis * a + v_axis * b
                if pos_jitter > 0:
                    pos_xy = pos_xy + (torch.rand_like(pos_xy) * 2.0 - 1.0) * pos_jitter

                state_k = obj.data.default_root_state[env_ids].clone()
                state_k[:, 0] = pos_xy[:, 0]
                state_k[:, 1] = pos_xy[:, 1]
                state_k[:, 2] = table_top + margin_k
                state_k[:, 7:] = 0.0
                obj.write_root_state_to_sim(state_k, env_ids=env_ids)

            # 3) 写回目标
            if pos_jitter > 0:
                pos_t = pos_t + (torch.rand_like(pos_t) * 2.0 - 1.0) * pos_jitter
            block_state = self._block.data.default_root_state[env_ids].clone()
            block_state[:, 0] = pos_t[:, 0]
            block_state[:, 1] = pos_t[:, 1]
            block_state[:, 2] = table_top + margin_t
            block_state[:, 7:] = 0.0
            self._block.write_root_state_to_sim(block_state, env_ids=env_ids)

        else:
            # 单目标的桌面随机
            block_state = self._block.data.default_root_state[env_ids].clone()
            origins = self.scene.env_origins[env_ids]
            rand_xy = sample_uniform(-0.15, 0.15, (len(env_ids), 2), self.device)
            block_state[:, 0] = origins[:, 0] + 0.7 + rand_xy[:, 0]
            block_state[:, 1] = origins[:, 1] + 0.0 + rand_xy[:, 1]
            block_state[:, 2] = origins[:, 2] + 0.825
            block_state[:, 7:] = 0.0
            self._block.write_root_state_to_sim(block_state, env_ids=env_ids)

        # Need to refresh the intermediate values so that _get_observations() can use the latest values
        self._compute_intermediate_values(env_ids)

    def _get_observations(self) -> dict:
        dof_pos_scaled = (
            2.0
            * (self._robot.data.joint_pos - self.robot_dof_lower_limits)
            / (self.robot_dof_upper_limits - self.robot_dof_lower_limits)
            - 1.0
        )
        to_target = self.block_grasp_pos - self.robot_grasp_pos
        block_height = (self._block.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]).unsqueeze(-1)

        obs = torch.cat(
            (
                dof_pos_scaled,
                self._robot.data.joint_vel * self.cfg.dof_velocity_scale,
                to_target,
                block_height,
            ),
            dim=-1,
        )
        if hasattr(self, "_wrist_cam"):
            depth_raw = self._wrist_cam.data.output["distance_to_image_plane"].to(self.device)
            depth_raw = torch.nan_to_num(depth_raw, posinf=0.0, neginf=0.0)
            depth_norm = torch.clamp(depth_raw, 0.0, 3.0) / 3.0
            obs = torch.cat((obs, depth_norm.view(self.num_envs, -1)), dim=-1)

            if self.num_grasp_poses > 0:
                if not hasattr(self, "_grasp_estimator"):
                    H, W = depth_raw.shape[-2], depth_raw.shape[-1]
                    from EconomicGrasp.estimator import EconomicGraspEstimator
                    cam_spawn = self.cfg.tiled_camera.spawn
                    self._grasp_estimator = EconomicGraspEstimator(
                        device=str(self.device),
                        width=W, height=H,
                        focal_length=cam_spawn.focal_length,
                        horizontal_aperture=cam_spawn.horizontal_aperture,
                        max_points=1024,
                    )
                centers, quats, scores, _ = self._grasp_estimator.infer_topk_grasp_poses(
                    depth_raw, self.num_grasp_poses
                )
                grasp_feat = torch.cat((centers, quats), dim=-1)  # [N,K,7] 顺序: [cx,cy,cz,qx,qy,qz,qw]
                obs = torch.cat((obs, grasp_feat.view(self.num_envs, -1)), dim=-1)

        return {"policy": torch.clamp(obs, -5.0, 5.0)}

    # auxiliary methods

    def _compute_intermediate_values(self, env_ids: torch.Tensor | None = None):
        if env_ids is None:
            env_ids = self._robot._ALL_INDICES

        hand_pos = self._robot.data.body_pos_w[env_ids, self.hand_link_idx]
        hand_rot = self._robot.data.body_quat_w[env_ids, self.hand_link_idx]
        block_pos = self._block.data.root_pos_w[env_ids]
        block_rot = self._block.data.root_quat_w[env_ids]
        (
            self.robot_grasp_rot[env_ids],
            self.robot_grasp_pos[env_ids],
            self.block_grasp_rot[env_ids],
            self.block_grasp_pos[env_ids],
        ) = self._compute_grasp_transforms(
            hand_rot,
            hand_pos,
            self.robot_local_grasp_rot[env_ids],
            self.robot_local_grasp_pos[env_ids],
            block_rot,
            block_pos,
            self.block_local_grasp_rot[env_ids],
            self.block_local_grasp_pos[env_ids],
        )

    def _compute_rewards(
        self,
        actions,
        robot_grasp_pos,
        block_grasp_pos,
        dist_reward_scale,
        action_penalty_scale,
        collision_penalty_scale,
    ):
        # 1) 距离奖励：末端与目标块抓取点的平滑倒数（<=2cm 加倍）
        d = torch.norm(robot_grasp_pos - block_grasp_pos, p=2, dim=-1)
        dist_reward = 1.0 / (1.0 + d * d)
        dist_reward = dist_reward * dist_reward
        dist_reward = torch.where(d <= 0.02, dist_reward * 2.0, dist_reward)

        # 动作抖动惩罚
        action_penalty = torch.sum(actions**2, dim=-1)

        rewards = dist_reward_scale * dist_reward - action_penalty_scale * action_penalty

        # 2) 末端与“其他物块”的碰撞惩罚：基于距离阈值（默认 0.05m）
        if hasattr(self, "_extra_blocks") and len(self._extra_blocks) > 0:
            eef_pos = robot_grasp_pos  # [N, 3]
            min_d = torch.full((self.num_envs,), float("inf"), device=self.device)
            for blk in self._extra_blocks:
                blk_pos = blk.data.root_pos_w  # [N, 3]
                d_eef_blk = torch.norm(eef_pos - blk_pos, dim=-1)  # [N]
                min_d = torch.minimum(min_d, d_eef_blk)
            thresh = getattr(self.cfg, "eef_collision_threshold", 0.05)
            collision_flag = (min_d < thresh).float()
            collision_penalty = collision_penalty_scale * collision_flag
            rewards = rewards - collision_penalty
        else:
            collision_penalty = torch.zeros_like(rewards)

        # 3) 时间惩罚：每隔 interval 步扣一次
        interval = getattr(self.cfg, "time_penalty_interval", 50)
        time_penalty_scale = getattr(self.cfg, "time_penalty_scale", 0.01)
        if interval > 0 and time_penalty_scale > 0:
            steps = self.episode_length_buf  # [N]
            tick = (torch.remainder(steps + 1, interval) == 0).float()
            time_penalty = time_penalty_scale * tick
            rewards = rewards - time_penalty
        else:
            time_penalty = torch.zeros_like(rewards)

        # 4) 姿态奖励
        if getattr(self.cfg, "orient_reward_scale", 0.0) > 0:
            lfinger_rot = self._robot.data.body_quat_w[:, self.left_finger_link_idx]  # [N,4], [w,x,y,z]
            hand_pos = self._robot.data.body_pos_w[:, self.hand_link_idx]            # [N,3]
            to_tgt = block_grasp_pos - hand_pos                                     # [N,3]
            to_tgt = torch.nn.functional.normalize(to_tgt, dim=-1)

            # 选择 link7 的局部“前向轴”，如 -Z 轴；若方向不对，可改为 [1,0,0] 或 [0,1,0]
            axis_local = torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.num_envs, 3)
            qv = lfinger_rot[:, 1:4]
            qw = lfinger_rot[:, 0:1]
            t = 2.0 * torch.cross(qv, axis_local, dim=-1)
            axis_world = axis_local + qw * t + torch.cross(qv, t, dim=-1)
            axis_world = torch.nn.functional.normalize(axis_world, dim=-1)

            cos_theta = torch.clamp(torch.sum(axis_world * to_tgt, dim=-1), -1.0, 1.0).abs()
            orient_reward = cos_theta * cos_theta
            rewards = rewards + self.cfg.orient_reward_scale * orient_reward

        self.extras["log"] = {
            "dist_reward": (dist_reward_scale * dist_reward).mean(),
            "action_penalty": (-action_penalty_scale * action_penalty).mean(),
            "collision_penalty": (-collision_penalty).mean(),
            "time_penalty": (-time_penalty).mean(),
            "orient_reward": (self.cfg.orient_reward_scale * orient_reward).mean(),
            "reward_total": rewards.mean(),
        }
        return rewards

    def _compute_grasp_transforms(
        self,
        hand_rot,
        hand_pos,
        franka_local_grasp_rot,
        franka_local_grasp_pos,
        block_rot,
        block_pos,
        block_local_grasp_rot,
        block_local_grasp_pos,
    ):
        global_franka_rot, global_franka_pos = tf_combine(
            hand_rot, hand_pos, franka_local_grasp_rot, franka_local_grasp_pos
        )
        global_block_rot, global_block_pos = tf_combine(
            block_rot, block_pos, block_local_grasp_rot, block_local_grasp_pos
        )

        return global_franka_rot, global_franka_pos, global_block_rot, global_block_pos

