# custom/schemes/your_scheme/your_tracker.py
# 每帧：选板 -> 卡尔曼 -> 前推提前量 -> 弹道补偿 -> 火控 -> 发 ShotSolution
from __future__ import annotations

import math

import numpy as np

from config import cfg
from core.bus import public_bus
from core.bus.dataflow import ArmorObservation, Prediction, ShotSolution
from core.bus.messages import PublicMessages
from core.entities.property.entity_types import EntityType, TargetType
from core.algorithms.filters.kalman import KalmanFilter
from core.interfaces.tracker import Tracker, register_tracker


# ── 弹道参数（17mm 子弹）──────────────
_BB = cfg.bullet._17mm
_V0 = float(_BB.speed)
_K_DRAG = (0.5 * float(cfg.sim.air_density) * float(_BB.drag_cd)
           * math.pi * (float(_BB.caliber) / 2.0) ** 2 / float(_BB.mass))#公式计算得到
_G = float(cfg.sim.gravity)

# ── 正对度阈值 ──────────────────────
HEAD_ON_MIN = 0.5

# ── 卡尔曼参数 ──────────────────────
_KF_MAX_DT = 0.5        #间隔过长防止卡顿
_KF_JUMP_RESET = 0.6    #差值过大，说明换板，要重置
_KF_Q = 3.0             #观测噪声
_KF_R = 0.01 ** 2       #过程噪声

# ── 归车 / 锁定 / 火控 ─────────────────
_GROUP_DIST = 0.8           
_LOCK_KEEP_DIST = 1.0
_FIRE_ANGLE_TOL = math.radians(1.5)


def _wrap_pi(a: float) -> float:
    """角度差折到 (-π, π]。"""
    return math.atan2(math.sin(a), math.cos(a))


def _kf_F(dt: float) -> np.ndarray:
    """状态转移矩阵：x' = x + v·dt，v' = v。"""
    F = np.eye(6)
    F[0, 3] = F[1, 4] = F[2, 5] = dt
    return F


def _kf_Q(dt: float, q: float = None) -> np.ndarray:
    """过程噪声（匀速模型，三个轴各一个 2x2 块）。q=None 时取 _KF_Q。"""
    if q is None:
        q = _KF_Q
    Q = np.zeros((6, 6))
    for i in range(3):
        Q[i, i]         = q * dt ** 3 / 3.0         #位置的方差
        Q[i, i + 3]     = q * dt ** 2 / 2.0         #位置与速度的协方差
        Q[i + 3, i]     = q * dt ** 2 / 2.0
        Q[i + 3, i + 3] = q * dt                    #速度的方差
    return Q


_KF_H = np.zeros((3, 6))
_KF_H[0, 0] = _KF_H[1, 1] = _KF_H[2, 2] = 1.0       #观测矩阵
_KF_R_MAT = np.eye(3) * _KF_R                       #观测噪声

try:
    _FIRE_DELAY = float(cfg.sim.bullet.fire_delay)
except Exception:
    _FIRE_DELAY = 0.02


# ── 弹道：飞行时间 / 下坠量 ───────────────
def flight_time(distance: float) -> float:
    """飞过 distance 米需要多少秒（含空气阻力）。"""
    if distance <= 0.0:
        return 0.0
    return (math.exp(_K_DRAG * distance) - 1.0) / (_K_DRAG * _V0)


def gravity_drop(distance: float) -> float:
    """飞过 distance 米后子弹下坠多少米。"""
    t = flight_time(distance)
    return 0.5 * _G * t * t


# ── 板的正对度 ──────────────────────
def head_on_score(armor) -> float:
    """板外法线与「板->云台」方向的夹角余弦：+1 正对，-1 背对，0 侧面。"""
    try:
        pos = np.asarray(armor.rel_pos, float).reshape(3)
        rpy = np.asarray(armor.rel_rpy, float).reshape(-1)
        if rpy.size < 3 or not np.all(np.isfinite(pos)) or not np.all(np.isfinite(rpy[:3])):
            return -1.0
        dist = float(np.linalg.norm(pos))
        if dist < 1e-6:
            return -1.0
        psi = float(rpy[2])
        theta = float(rpy[1])
    except Exception:   
        return -1.0
    normal = np.array([
        math.cos(psi) * math.cos(theta),
        math.sin(psi) * math.cos(theta),
        -math.sin(theta),
    ])
    to_me = -pos / dist
    return float(normal @ to_me)


# ── 兵种优先级（hero=1 最高 ... outpost=5 最低）──
def vehicle_priority(entity_type) -> float:
    try:
        key = str(entity_type.name).lower()
        return float(getattr(cfg.robot, key).priority)
    except Exception:
        try:
            return float(getattr(cfg.outpost, "priority", 9.0))
        except Exception:
            return 9.0


# ── 同一辆车的板归成一组 ───────────────────
def group_by_vehicle(obs_armors):
    groups = []
    for a in obs_armors:                #遍历板
        p = np.asarray(a.rel_pos, float)
        merged = False
        for g in groups:                #遍历已有的组
            if g["type"] != a.entity_type:      #兵种不同直接筛掉
                continue
            if float(np.linalg.norm(p - g["center"])) < _GROUP_DIST:
                g["armors"].append(a)           #归并
                g["center"] = np.mean(              #更新组中心
                    [np.asarray(x.rel_pos, float) for x in g["armors"]], axis=0)
                merged = True
                break
        if not merged:                  #新建一组
            groups.append({"type": a.entity_type, "armors": [a], "center": p.copy()})
    return groups


@register_tracker("yours")
class YourTracker(Tracker):
    description = "我的跟踪器"

    def __init__(self):                 #初始化
        self.frame = str(cfg.sim.frame).upper()
        self._kf = KalmanFilter(state_dim=6)
        self._kf.P = np.eye(6) * 100.0
        self._kf_t = None
        self._lock_center = None

    # ── 在所有板里挑：正对度最高，打平选近的 ──
    def _pick_armor(self, obs) -> ArmorObservation:
        def key_of(a):
            return (head_on_score(a), -float(np.linalg.norm(np.asarray(a.rel_pos, float))))

        best = obs.obs_armors[0]
        best_key = key_of(best)
        for a in obs.obs_armors[1:]:
            k = key_of(a)
            if k > best_key:
                best, best_key = a, k
        return best

    # ── 归车 -> 选车（带锁定）-> 选板 ────
    def _select_armor(self, obs):
        groups = group_by_vehicle(obs.obs_armors)

        def group_score(g):
            best_head = max(head_on_score(a) for a in g["armors"])#正对度
            prio = vehicle_priority(g["type"])                    #优先级
            dist = float(np.linalg.norm(g["center"]))             #距离
            return (best_head >= HEAD_ON_MIN, -prio, best_head, -dist)

        chosen = None

        if self._lock_center is not None:
            cand = min(groups,              #找离上次锁定最近的车
                       key=lambda g: float(np.linalg.norm(g["center"] - self._lock_center)))
            if float(np.linalg.norm(cand["center"] - self._lock_center)) < _LOCK_KEEP_DIST:
                if max(head_on_score(a) for a in cand["armors"]) >= HEAD_ON_MIN:
                    chosen = cand

        if chosen is None:                  #重新按分数挑
            chosen = max(groups, key=group_score)

        self._lock_center = np.asarray(chosen["center"], float).copy()

        def key_of(a):          #挑正对度最高的板
            return (head_on_score(a),
                    -float(np.linalg.norm(np.asarray(a.rel_pos, float))))
        return max(chosen["armors"], key=key_of)

    # ── 卡尔曼一步：喂观测，返回 (位置, 速度) ──
    def _kf_step(self, z, t):
        need_reset = self._kf_t is None
        dt = 0.0
        if not need_reset:
            dt = t - self._kf_t
            if dt <= 1e-6 or dt > _KF_MAX_DT:       #时间没走、卡退
                need_reset = True
            else:
                pred = self._kf.x[:3] + self._kf.x[3:] * dt     #预测位置（其实是假预测）
                if float(np.linalg.norm(z - pred)) > _KF_JUMP_RESET:    #相差距离过大->重置
                    need_reset = True

        if need_reset:#重置分支
            v_prev = self._kf.x[3:].copy()          #先将上次的速度存起来
            self._kf.restart()
            self._kf.P = np.eye(6) * 100.0
            self._kf.x = np.zeros(6)
            self._kf.x[0:3] = np.asarray(z, float)  #位置直接用观测
            if float(np.linalg.norm(v_prev)) < 5.0: #速度保留
                self._kf.x[3:] = v_prev
        else:                                       #卡尔曼的predict
            self._kf.predict(_kf_F(dt), _kf_Q(dt))

        self._kf.update(np.asarray(z, float), _KF_H, _KF_R_MAT) 
        self._kf_t = t
        return self._kf.x[:3].copy(), self._kf.x[3:].copy()

    # ── 每帧被调一次 ───────────────────
    def step(self, obs, self_state):
        if obs is None or not obs.obs_armors:
            return []

        armor = self._select_armor(obs)                     #选板
        good_angle = head_on_score(armor) >= HEAD_ON_MIN    #火控条件1

        if armor.entity_type == EntityType.Rune:            #兵种决定通道，火控策略不同
            tt = TargetType.RUNE
        elif armor.entity_type == EntityType.Outpost:
            tt = TargetType.OUTPOST
        else:
            tt = TargetType.ROBOT

        meas = np.asarray(armor.rel_pos, float)             #取出pnp给的位姿
        if self.frame == "W":
            meas = meas - np.asarray(self_state.gimbal.pos, float)
        pos_f, vel_f = self._kf_step(meas, float(obs.timestamp))#喂给卡尔曼

        muzzle_rel = (np.asarray(self_state.muzzle.pos, float)   #枪口相对云台的距离
                      - np.asarray(self_state.gimbal.pos, float))
        aim_pos = pos_f.copy()
        total_delay = 0.0             #计算提前量
        for _ in range(2):
            dist_now = float(np.linalg.norm(aim_pos - muzzle_rel))
            total_delay = _FIRE_DELAY + flight_time(dist_now)
            aim_pos = pos_f + vel_f * total_delay

        pred = Prediction(
            target_type=tt,
            center=aim_pos.copy(),
            armors=[aim_pos.copy()],
            timestamp=obs.timestamp,
            is_tracking=True,
        )

        aim = aim_pos - muzzle_rel      #从枪口指向目标的向量
        dx, dy, dz = aim                #拆解成三个分量

        yaw = math.atan2(dy, dx)        #偏航角
        flat_dist = math.hypot(dx, dy)      
        drop = gravity_drop(flat_dist)
        pitch_up = math.atan2(dz + drop, flat_dist) #抬头角

        try:            #火控条件2
            g_rpy = np.asarray(self_state.gimbal.rpy, float).reshape(-1)
            yaw_err = abs(_wrap_pi(g_rpy[2] - yaw))
            pitch_err = abs(_wrap_pi(g_rpy[1] - (-pitch_up)))
            aimed = (yaw_err < _FIRE_ANGLE_TOL) and (pitch_err < _FIRE_ANGLE_TOL)
        except Exception:
            aimed = True

        fire_key = int(round(float(armor.rel_rpy[2]) / (math.pi / 2.0))) % 4
        fire = bool(good_angle and aimed)

        solution = ShotSolution(
            yaw=yaw,
            pitch=pitch_up,
            fire=fire,
            fire_mode="auto",
            fire_key=fire_key,
            timestamp=obs.timestamp,
        )
        public_bus().publish(PublicMessages.CONTROL, solution)

        return [pred]
