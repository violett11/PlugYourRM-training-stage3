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


@register_tracker("yours")          # ← 选择界面 Tracker 那列显示的名字
class YourTracker(Tracker):
    description = "我的跟踪器：M1.5（挑最正对的那块板）"

    def __init__(self):
        # G 系：rel_pos 已是相对云台中心；W 系要先减云台位置
        self.frame = str(cfg.sim.frame).upper()
        self._n = 0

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
    # step 是你的工位：每帧被调一次
    # -------------------------------------------------------------------------
    def step(self, obs, self_state):

        # ---- 第 1 步：没有观测就什么都不做 ----
        if obs is None or not obs.obs_armors:
            return []

        # ---- 第 2 步：挑一块板（M1.5：最正对的）----
        armor = self._pick_armor(obs)

        # ★ 关键：板不够正对时，子弹从侧面/背面进入，命中判定不结算伤害。
        #    这种情况下照样瞄准（云台跟着转），但不开火，省子弹。
        good_angle = head_on_score(armor) >= HEAD_ON_MIN

        # ---- 第 3 步：实体类型 -> 跟踪通道 ----
        if armor.entity_type == EntityType.Rune:
            tt = TargetType.RUNE
        elif armor.entity_type == EntityType.Outpost:
            tt = TargetType.OUTPOST
        else:
            tt = TargetType.ROBOT

        # ---- 第 4 步：组 Prediction（只给渲染看）----
        pred = Prediction(
            target_type=tt,
            center=armor.rel_pos.copy(),
            armors=[armor.rel_pos.copy()],
            timestamp=obs.timestamp,
            is_tracking=True,
        )

        # ---- 第 5 步：算云台该指的角度（★ 必须以【枪口】为原点！）----
        # 为什么不能直接用云台中心：
        #   子弹是从枪口发出的，而枪口装在云台前方 0.2m、且比云台中心高 8cm。
        #   用云台中心算角度，近目标上会差好几度，直接把子弹打到板外面去。
        #   （docs/coordinate_systems.md §4.4 明确警告过这一点）
        armor_pos = np.asarray(armor.rel_pos, float)
        if self.frame == "W":
            # W 系：rel_pos 是绝对坐标，先换成相对云台
            armor_pos = armor_pos - np.asarray(self_state.gimbal.pos, float)

        # 枪口相对云台中心的偏移（self_state 里都是世界绝对坐标，相减即可）
        muzzle_rel = (np.asarray(self_state.muzzle.pos, float)
                      - np.asarray(self_state.gimbal.pos, float))

        # 从枪口看向板的向量
        aim = armor_pos - muzzle_rel
        dx, dy, dz = aim

        yaw = math.atan2(dy, dx)                                   # 绕 Z，+X->+Y 为正

        # ★ 弹道补偿：瞄准点抬高「子弹在这段距离上的下坠量」
        flat_dist = math.hypot(dx, dy)          # 水平距离
        drop = gravity_drop(flat_dist)          # 下坠多少米（正值）
        pitch_up = math.atan2(dz + drop, flat_dist)   # 抬头为正；dz 是板相对云台高度

        # ---- 第 6 步：发 ShotSolution ★ 云台只认这个 ----
        solution = ShotSolution(
            yaw=yaw,
            pitch=pitch_up,
            fire=good_angle,          # ★ 不够正对就不开火（仍瞄准）
            fire_mode="auto",
            timestamp=obs.timestamp,
        )
        public_bus().publish(PublicMessages.CONTROL, solution)

        # ---- 第 7 步：临时调试打印（整段包 try：调试代码绝不许弄死 keeper 线程）----
        self._n += 1
        try:
            self._debug_print(obs, armor, self_state, dx, dy, dz, yaw, pitch_up)
        except Exception as e:
            print(f"[debug_print 出错，已忽略] {type(e).__name__}: {e}")

        # ---- 第 8 步：返回预测列表 ----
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
