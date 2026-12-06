# custom/schemes/your_scheme/your_tracker.py
# =============================================================================
#  这个文件干什么（M1.5：最小自瞄 + 简单的选板）
# =============================================================================
#  平台每来一帧，在 solve() 算完位姿之后，紧接着调一次这里的 step()，问你：
#      "板在 G 系的位置已知了，云台该往哪转？要不要开火？"
#
#  流程位置：
#      pipeline.py:47  你的 solve() 算出 Observation（每块板一条 rel_pos/rel_rpy）
#              ↓
#      pipeline.py:50  调你的 step(obs, self_state)            ← 【本文件】
#              ↓
#      ★ 两件事：
#          ① 返回 List[Prediction]  —— 只给渲染/曲线面板用
#          ② 自己 publish ShotSolution —— ★ 云台只认这个
#              ↓
#      control_manager.py（要求 auto_aiming=KP9 开着）→ 转云台 / 发弹
#
#  ⚠️ 三个已知坑（我踩过）：
#     1) 只 return Prediction 不发 ShotSolution —— 云台永远不动
#     2) 按 R 复位会把 auto_aiming 强制关掉 —— 之后要重按 KP9
#     3) 单独按 1 会切换受控车 —— 你在盯 A 车，实际控制 B 车
# =============================================================================
from __future__ import annotations

import math                    # atan2 / hypot / degrees

import numpy as np             # 数组运算

from config import cfg                                     # 全局配置
from core.bus import public_bus                            # 公告板
from core.bus.dataflow import ArmorObservation, Prediction, ShotSolution
from core.bus.messages import PublicMessages               # 栏目名
from core.entities.property.entity_types import EntityType, TargetType
from core.algorithms.filters.kalman import KalmanFilter
from core.interfaces.tracker import Tracker, register_tracker


# =============================================================================
#  弹道补偿（重力下坠）
# =============================================================================
#  仿真里子弹固定 17mm：初速 25 m/s、质量 0.0032 kg、口径 0.017 m、Cd 0.3。
#  子弹飞行时会下坠，近距离也明显：
#      1.0 m -> 0.79 cm      2.0 m -> 3.22 cm      3.0 m -> 7.33 cm
#  而装甲板半高只有 2.66 cm —— 所以在 2 m 以外不补偿就必打空。
#  所以瞄准点要抬高「下坠量」。
#
#  阻力模型与仿真一致（dv/dt = -k v²），所以飞行时间用解析解：
#      t = (e^{k·d} - 1) / (k·v0)
# =============================================================================
_BB = cfg.bullet._17mm
_V0 = float(_BB.speed)
_K_DRAG = (0.5 * float(cfg.sim.air_density) * float(_BB.drag_cd)
           * math.pi * (float(_BB.caliber) / 2.0) ** 2 / float(_BB.mass))
_G = float(cfg.sim.gravity)

#: 正对度阈值：低于它说明板"斜对/背对"，子弹从侧面进不会结算伤害。
#: cos(60°) = 0.5 —— 约 60 度以内才算正面。
HEAD_ON_MIN = 0.5

# =============================================================================
#  M2：卡尔曼滤波 + 前推提前量
# =============================================================================
#  为什么需要：
#    ① 平滑      —— 观测有噪声，云台会抖
#    ② 估速度    —— 要打移动目标必须知道目标速度
#    ③ 前推      —— 子弹飞过去要时间，等飞到了目标已经跑了
#
#  状态向量 x = [x, y, z, vx, vy, vz]（6 维，G 系：相对云台中心）
#  观测     z = [x, y, z]（3 维，就是 PnP 给的位置）
#
#  匀速模型（Constant Velocity）：
#      x' = x + v·dt
#      v' = v
# =============================================================================
_KF_MAX_DT = 0.5          # 两次观测间隔超过它就不预测，直接重置（防卡顿）
_KF_JUMP_RESET = 0.6      # 观测与预测差超过 0.6 m 视为"换了一块板"→ 重置

#: 过程噪声谱密度（m²/s³）。越大越"不信匀速模型"，跟得快但抖。
_KF_Q = 3.0
#: 观测噪声方差（m²）。PnP 的量化/噪声水平，这里按 1cm 估。
_KF_R = 0.01 ** 2

# =============================================================================
#  M3：多板归车 + 目标优先级 + 锁定
# =============================================================================
#  一辆车有 4 块装甲板（底盘 0.5 × 0.4 m），任意两块板相距不超过 0.64 m。
#  所以「同一 entity_type 且相距 < 0.8 m」基本可以认定是同一辆车。
#
#  为什么要归车：
#    ① 选"打哪辆车"比选"打哪块板"更符合战术（先挑威胁大的兵种）
#    ② 锁定一辆车后不轻易换，云台才不会来回抽搐
# =============================================================================
_GROUP_DIST = 0.8        # m，两块板相距小于它就认为属于同一辆车
_LOCK_KEEP_DIST = 1.0    # m，锁定车的中心移动小于它就一直锁着

#: 云台"已经到位"的判据：瞄准角与云台实际角的差小于它才允许开火。
#: 板宽 13.5cm，2.5m 处 1.5° ≈ 6.5cm ≈ 半个板 —— 再大就飞出去了。
_FIRE_ANGLE_TOL = math.radians(1.5)


def _wrap_pi(a: float) -> float:
    """把角度差折到 (-π, π]，避免 ±180° 处误判。"""
    return math.atan2(math.sin(a), math.cos(a))


def _kf_F(dt: float) -> np.ndarray:
    """状态转移矩阵：x' = x + v·dt, v' = v"""
    F = np.eye(6)
    F[0, 3] = F[1, 4] = F[2, 5] = dt
    return F


def _kf_Q(dt: float, q: float = None) -> np.ndarray:
    """过程噪声：每个轴独立的匀速模型连续化离散（标准 CV 模型）

    ⚠️ q 的默认值刻意写成 None、在函数体内取 _KF_Q：
    Python 的默认参数是在【函数定义时】求值并绑定的，写成 `q: float = _KF_Q`
    会导致之后改模块级 _KF_Q 完全无效（调参调到怀疑人生）。
    """
    if q is None:
        q = _KF_Q
    Q = np.zeros((6, 6))
    for i in range(3):
        Q[i, i]         = q * dt ** 3 / 3.0
        Q[i, i + 3]     = q * dt ** 2 / 2.0
        Q[i + 3, i]     = q * dt ** 2 / 2.0
        Q[i + 3, i + 3] = q * dt
    return Q


_KF_H = np.zeros((3, 6))
_KF_H[0, 0] = _KF_H[1, 1] = _KF_H[2, 2] = 1.0     # 只观测位置
_KF_R_MAT = np.eye(3) * _KF_R

try:
    _FIRE_DELAY = float(cfg.sim.bullet.fire_delay)   # 判定开火到子弹出现的延迟
except Exception:
    _FIRE_DELAY = 0.02


def flight_time(distance: float) -> float:
    """子弹飞过 distance 米需要多少秒（含空气阻力）。"""
    if distance <= 0.0:
        return 0.0
    return (math.exp(_K_DRAG * distance) - 1.0) / (_K_DRAG * _V0)


def gravity_drop(distance: float) -> float:
    """飞 distance 米后子弹下坠多少米。"""
    t = flight_time(distance)
    return 0.5 * _G * t * t


def head_on_score(armor) -> float:
    """这块板"正对我们"的程度。+1 = 完全正对，-1 = 完全背对，0 = 侧面。

    原理：板的外法线方向 与 "板 → 云台" 方向 的夹角余弦。
      板外法线 = Rz(psi) · Ry(theta_0) · [1,0,0]
               = [cosψ·cosθ, sinψ·cosθ, -sinθ]
      （psi = rel_rpy[2]，theta_0 = rel_rpy[1]）
      指向云台的方向 = -rel_pos 的单位向量
    """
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
    to_me = -pos / dist           # 从板指向云台
    return float(normal @ to_me)

def vehicle_priority(entity_type) -> float:
    """从配置读兵种优先级：数字越小越优先（hero=1 最高，outpost=5 最低）。"""
    try:
        key = str(entity_type.name).lower()
        return float(getattr(cfg.robot, key).priority)
    except Exception:
        try:
            return float(getattr(cfg.outpost, "priority", 9.0))
        except Exception:
            return 9.0


def group_by_vehicle(obs_armors):
    """把这一帧的板按「同一辆车」聚成组，返回 list[dict]。

    规则：同一 entity_type 且与组中心的距离 < _GROUP_DIST 就并入该组。
    这是最简单的一遍扫描聚类（目标数很少，够用）。
    """
    groups = []
    for a in obs_armors:
        p = np.asarray(a.rel_pos, float)
        merged = False
        for g in groups:
            if g["type"] != a.entity_type:
                continue
            if float(np.linalg.norm(p - g["center"])) < _GROUP_DIST:
                g["armors"].append(a)
                g["center"] = np.mean(
                    [np.asarray(x.rel_pos, float) for x in g["armors"]], axis=0)
                merged = True
                break
        if not merged:
            groups.append({"type": a.entity_type, "armors": [a], "center": p.copy()})
    return groups


@register_tracker("yours")          # ← 选择界面 Tracker 那列显示的名字
class YourTracker(Tracker):
    description = "我的跟踪器：M1.5（挑最正对的那块板）"

    def __init__(self):
        # G 系：rel_pos 已是相对云台中心；W 系要先减云台位置
        self.frame = str(cfg.sim.frame).upper()
        self._n = 0

        # ---- M2：卡尔曼滤波器（6 维状态：位置 + 速度）----
        self._kf = KalmanFilter(state_dim=6)
        self._kf.P = np.eye(6) * 100.0     # 初始很"不确定"
        self._kf_t = None                  # 上一次观测的时间戳

        # ---- M3：目标锁定（记住上一帧锁的那辆车的中心）----
        self._lock_center = None

    # -------------------------------------------------------------------------
    # 从这一帧所有板里挑一块：先比"正对程度"，打平时选更近的
    # -------------------------------------------------------------------------
    def _pick_armor(self, obs) -> ArmorObservation:
        # 调用方已保证 obs.obs_armors 非空，所以这里一定有一块可返回（永不返回 None）。
        # 打分：先比"正对度"（越大越好），打平时选更近的（距离取负，越大越好）。
        def key_of(a):
            return (head_on_score(a), -float(np.linalg.norm(np.asarray(a.rel_pos, float))))

        best = obs.obs_armors[0]
        best_key = key_of(best)
        for a in obs.obs_armors[1:]:
            k = key_of(a)
            if k > best_key:
                best, best_key = a, k
        return best

    # -------------------------------------------------------------------------
    # M3：先归车、再选车（带锁定）、最后在车里选板
    # -------------------------------------------------------------------------
    def _select_armor(self, obs):
        groups = group_by_vehicle(obs.obs_armors)

        def group_score(g):
            # 排序键（元组比较，从左到右）：
            #   ① 这车里有没有能打的板（有 > 没有）
            #   ② 兵种优先级（数字小的优先，所以取负）
            #   ③ 组内最大正对度（大的优先）
            #   ④ 距离（近的优先，取负）
            best_head = max(head_on_score(a) for a in g["armors"])
            prio = vehicle_priority(g["type"])
            dist = float(np.linalg.norm(g["center"]))
            return (best_head >= HEAD_ON_MIN, -prio, best_head, -dist)

        chosen = None

        # ① 优先维持锁定：找离上次锁定中心最近的那辆车
        if self._lock_center is not None:
            cand = min(groups,
                       key=lambda g: float(np.linalg.norm(g["center"] - self._lock_center)))
            if float(np.linalg.norm(cand["center"] - self._lock_center)) < _LOCK_KEEP_DIST:
                # 但锁定的车如果已经没有能打的板，就放弃它（否则会一直空瞄）
                if max(head_on_score(a) for a in cand["armors"]) >= HEAD_ON_MIN:
                    chosen = cand

        # ② 没锁 / 锁定失效 -> 重新挑
        if chosen is None:
            chosen = max(groups, key=group_score)

        self._lock_center = np.asarray(chosen["center"], float).copy()

        # ③ 在锁定的这辆车里挑最正对的板（打平时选近的）
        def key_of(a):
            return (head_on_score(a),
                    -float(np.linalg.norm(np.asarray(a.rel_pos, float))))
        return max(chosen["armors"], key=key_of)

    # -------------------------------------------------------------------------
    # 卡尔曼一步：喂一个观测位置，返回 (滤波后的位置, 估计速度)
    # -------------------------------------------------------------------------
    def _kf_step(self, z, t):
        need_reset = self._kf_t is None
        dt = 0.0
        if not need_reset:
            dt = t - self._kf_t
            if dt <= 1e-6 or dt > _KF_MAX_DT:
                need_reset = True
            else:
                # 用"上次状态 + 速度×dt"预测本帧，差太多说明换了一块板
                pred = self._kf.x[:3] + self._kf.x[3:] * dt
                if float(np.linalg.norm(z - pred)) > _KF_JUMP_RESET:
                    need_reset = True

        if need_reset:
            # 重启滤波器：位置直接取观测。
            # ★ 但速度要留着 —— 一辆车有 4 块板，最正对的那块会随目标移动而切换，
            #   换板时位置会跳一下，可整辆车的速度没变。丢掉速度就从零重新收敛，很浪费。
            v_prev = self._kf.x[3:].copy()
            self._kf.restart()
            self._kf.P = np.eye(6) * 100.0
            self._kf.x = np.zeros(6)
            self._kf.x[0:3] = np.asarray(z, float)
            if float(np.linalg.norm(v_prev)) < 5.0:      # 只保留合理速度，防止脏数据
                self._kf.x[3:] = v_prev
        else:
            self._kf.predict(_kf_F(dt), _kf_Q(dt))

        self._kf.update(np.asarray(z, float), _KF_H, _KF_R_MAT)
        self._kf_t = t
        return self._kf.x[:3].copy(), self._kf.x[3:].copy()

    # -------------------------------------------------------------------------
    # step 是你的工位：每帧被调一次
    # -------------------------------------------------------------------------
    def step(self, obs, self_state):

        # ---- 第 1 步：没有观测就什么都不做 ----
        if obs is None or not obs.obs_armors:
            return []

        # ---- 第 2 步：归车 -> 选车（带锁定）-> 选板（M3）----
        armor = self._select_armor(obs)

        # ★ 火控条件 1：板必须正对我们（否则子弹从侧面进，命中不结算）
        good_angle = head_on_score(armor) >= HEAD_ON_MIN

        # ---- 第 3 步：实体类型 -> 跟踪通道 ----
        if armor.entity_type == EntityType.Rune:
            tt = TargetType.RUNE
        elif armor.entity_type == EntityType.Outpost:
            tt = TargetType.OUTPOST
        else:
            tt = TargetType.ROBOT

        # ---- 第 4 步：卡尔曼滤波 -> 平滑位置 + 估速度 ----
        # 观测量 = PnP 给的位置（G 系下已经是相对云台）
        meas = np.asarray(armor.rel_pos, float)
        if self.frame == "W":          
            meas = meas - np.asarray(self_state.gimbal.pos, float)
        pos_f, vel_f = self._kf_step(meas, float(obs.timestamp))

        # ---- 第 5 步：前推提前量（子弹飞过去要时间）----
        # total_delay = 发弹延迟 + 飞行时间；而飞行时间取决于距离，
        # 距离又取决于前推到哪儿 —— 所以迭代两次收敛。
        muzzle_rel = (np.asarray(self_state.muzzle.pos, float)
                      - np.asarray(self_state.gimbal.pos, float))
        aim_pos = pos_f.copy()
        total_delay = 0.0
        for _ in range(2):
            dist_now = float(np.linalg.norm(aim_pos - muzzle_rel))
            total_delay = _FIRE_DELAY + flight_time(dist_now)
            aim_pos = pos_f + vel_f * total_delay

        # ---- 第 6 步：组 Prediction（填【前推后】的位置，只给渲染看）----
        pred = Prediction(
            target_type=tt,
            center=aim_pos.copy(),
            armors=[aim_pos.copy()],
            timestamp=obs.timestamp,
            is_tracking=True,
        )

        # ---- 第 7 步：算云台该指的角度（★ 以【枪口】为原点）----
        # 为什么不能用云台中心：子弹从枪口射出，枪口在前 0.2m、高 8cm。
        # 用云台中心算，1.75m 处子弹会高 10.5cm，而板半高只有 2.66cm -> 必飞。
        # （docs/coordinate_systems.md §4.4）
        aim = aim_pos - muzzle_rel
        dx, dy, dz = aim

        yaw = math.atan2(dy, dx)                                   # 绕 Z，+X->+Y 为正

        # ★ 弹道补偿：瞄准点抬高「子弹在这段距离上的下坠量」
        flat_dist = math.hypot(dx, dy)          # 水平距离
        drop = gravity_drop(flat_dist)          # 下坠多少米（正值）
        pitch_up = math.atan2(dz + drop, flat_dist)   # 抬头为正；dz 是板相对云台高度

        # ---- 第 8 步：火控判定 ----
        # ★ 条件 2：云台必须已经转到位（否则子弹朝旧方向飞出去）
        try:
            g_rpy = np.asarray(self_state.gimbal.rpy, float).reshape(-1)
            yaw_err = abs(_wrap_pi(g_rpy[2] - yaw))
            # 云台 pitch 约定是"低头为正"，我们算的是"抬头为正" -> 取负比较
            pitch_err = abs(_wrap_pi(g_rpy[1] - (-pitch_up)))
            aimed = (yaw_err < _FIRE_ANGLE_TOL) and (pitch_err < _FIRE_ANGLE_TOL)
        except Exception:
            aimed = True          # 拿不到云台状态就不拦（别把自己卡死）

        # fire_key：从 psi 推出"这是几号板"（0~3），单发模式靠它判"新一发"
        fire_key = int(round(float(armor.rel_rpy[2]) / (math.pi / 2.0))) % 4

        fire = bool(good_angle and aimed)

        # ---- 第 9 步：发 ShotSolution ★ 云台只认这个 ----
        solution = ShotSolution(
            yaw=yaw,
            pitch=pitch_up,
            fire=fire,
            fire_mode="auto",         # 连发；单发可改 "single" + fire_key
            fire_key=fire_key,
            timestamp=obs.timestamp,
        )
        public_bus().publish(PublicMessages.CONTROL, solution)

        # ---- 第 9 步：临时调试打印（整段包 try：调试代码绝不许弄死 keeper 线程）----
        self._n += 1
        try:
            self._debug_print(obs, armor, self_state, dx, dy, dz, yaw, pitch_up)
        except Exception as e:
            print(f"[debug_print 出错，已忽略] {type(e).__name__}: {e}")

        # ---- 第 10 步：返回预测列表 ----
        return [pred]

    # 调试打印：每 30 次一次。任何异常都由调用方吞掉。
    def _debug_print(self, obs, armor, self_state, dx, dy, dz, yaw, pitch_up):
        if self._n % 30 != 0:
            return
        print(f"\n===== 本帧全部 {len(obs.obs_armors)} 块板 =====")
        for i, a in enumerate(obs.obs_armors):
            rp = np.asarray(a.rel_pos, float)
            print(f"  [{i}] {str(a.entity_type):22s} size={a.armor_size!r:8s} lit={a.lit}"
                  f"  正对度={head_on_score(a):+.2f}"
                  f"  pos=({rp[0]:6.2f},{rp[1]:6.2f},{rp[2]:6.2f})"
                  f"  psi={math.degrees(float(a.rel_rpy[2])):7.1f}deg")

        scores = [round(head_on_score(a), 2) for a in obs.obs_armors]
        # 用 is 比较找下标（不要用 .index()：dataclass 里含 ndarray 时可能炸）
        idx = next((i for i, a in enumerate(obs.obs_armors) if a is armor), -1)
        print(f"\n----- step() 第 {self._n} 次 | 看到 {len(obs.obs_armors)} 块板 -----")
        print(f"  各板正对度: {scores}")
        print(f"  选中第 {idx} 块, 正对度 {head_on_score(armor):.2f}")
        flat = math.hypot(dx, dy)
        print(f"  瞄准点 = [{dx:7.3f}, {dy:7.3f}, {dz:7.3f}] m  距离 {flat:.3f} m")
        print(f"  弹道补偿: 飞行 {flight_time(flat) * 1000:5.1f} ms, 下坠 {gravity_drop(flat) * 100:5.2f} cm"
              f"  (板半高 {0.055 / 2 * math.cos(math.radians(15)) * 100:.2f} cm)")
        print(f"  -> 我算的: yaw {math.degrees(yaw):8.3f} deg   pitch_up {math.degrees(pitch_up):8.3f} deg")
        print(f"  火控: 正对={good_angle}  云台到位={aimed}  fire={fire}  fire_key={fire_key}")

        # ★ 诊断：实际云台/枪口朝向 vs 我们算的
        try:
            g_rpy = np.asarray(self_state.gimbal.rpy, float).reshape(-1)
            m_rpy = np.asarray(self_state.muzzle.rpy, float).reshape(-1)
            # 云台/枪口的 pitch 约定是"低头为正"，所以与 pitch_up 的比较要取负
            d_yaw_g = math.degrees(g_rpy[2] - yaw)
            d_pit_g = math.degrees(g_rpy[1] - (-pitch_up))
            d_yaw_m = math.degrees(m_rpy[2] - yaw)
            d_pit_m = math.degrees(m_rpy[1] - (-pitch_up))
            print(f"  云台实际: yaw {math.degrees(g_rpy[2]):8.3f}  pitch {math.degrees(g_rpy[1]):8.3f}"
                  f"   -> 误差 yaw {d_yaw_g:+7.3f}  pitch {d_pit_g:+7.3f}")
            print(f"  枪口实际: yaw {math.degrees(m_rpy[2]):8.3f}  pitch {math.degrees(m_rpy[1]):8.3f}"
                  f"   -> 误差 yaw {d_yaw_m:+7.3f}  pitch {d_pit_m:+7.3f}")
            print(f"  [参考] 1.4m 处 1 度误差 = {math.tan(math.radians(1.0)) * 1.4 * 100:.2f} cm，"
                  f"板半高 {0.055 / 2 * 100:.1f} cm")
        except Exception as e:
            print(f"  [诊断失败] {type(e).__name__}: {e}")
