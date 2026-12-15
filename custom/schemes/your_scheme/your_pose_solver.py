# custom/schemes/your_scheme/your_pose_solver.py
# 每帧：像素 4 点 -> PnP -> C' 系位姿 -> 平移到 G 系 -> Observation
from __future__ import annotations

import math

import numpy as np

from config import cfg
from core.algorithms.math.transform import rpy_to_R
from core.bus.dataflow import ArmorObservation, Observation
from core.entities.property.entity_types import EntityType
from core.interfaces.pose_solver import PoseSolver, register_pose_solver
from custom.components.armor_solvers import get_solver


@register_pose_solver("yours")
class YourPoseSolver(PoseSolver):
    description = "我的方案：位姿解算（M0）"

    def __init__(self):
        self._solver = get_solver(cfg.sim.pnp_method)

    # ── 每帧被调一次：像素 4 点 -> 三维位姿 ──
    def solve(self, frame, self_state) -> Observation:
        # ── 取自车信息 ──────────────
        cam = self_state.camera             #取出状态参量
        K = cam.K                           #内参矩阵
        R_cam_to_abs = rpy_to_R(cam.rpy)
        camera_pos_gimbal = (np.asarray(cam.pos, float)                 #相机相对云台的距离
                             - np.asarray(self_state.gimbal.pos, float))

        # ── 准备装每块板的观测 ───────────
        obs_armors = []

        # ── 遍历这一帧检测到的每一块板 ─────
        for det in frame.detections:
            if det.center is not None:
                continue
            pts = det.image_points_2d
            if pts is None:
                continue
            pts = np.asarray(pts, float)
            if pts.shape != (4, 2):
                continue

            # 安装俯仰角：车 -15°（朝上抬），前哨站 +15°（朝下低）
            tilt_deg = (cfg.outpost.armor_tilt
                        if det.entity_type == EntityType.Outpost
                        else cfg.robot.armor_tilt)
            mount_pitch = math.radians(float(tilt_deg))     #角度->弧度

            # ── 单板 PnP：像素 4 点 -> C' 系位置 + 姿态 ──
            pos_C, rpy_C = self._solver.estimate(
                camera_k=K,
                armor_size=det.armor_size,
                image_points_2d=pts,
                rot_camera_to_abs_camera=R_cam_to_abs,
                mount_pitch=mount_pitch,
            )
            if pos_C is None:
                continue

            # ── C' 系 -> G 系（轴同向，只平移）──
            rel_pos = np.asarray(pos_C, float) + camera_pos_gimbal
            rel_rpy = np.asarray(rpy_C, float).copy()

            # ── 打包成一条观测 ─────────────
            obs_armors.append(ArmorObservation(
                entity_type=det.entity_type,
                rel_pos=rel_pos,
                rel_rpy=rel_rpy,
                armor_size=det.armor_size,
                image_points_2d=pts,
                lit=det.lit,
            ))

        # ── 交卷 ────────────────
        return Observation(obs_armors, float(frame.timestamp))
