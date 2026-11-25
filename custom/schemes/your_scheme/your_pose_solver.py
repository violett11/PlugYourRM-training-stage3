# custom/schemes/your_scheme/your_pose_solver.py
# =============================================================================
#  这个文件干什么
# =============================================================================
#  平台每来一帧图像，就调一次这里的 solve()，问你：
#      "这一帧相机拍到了 4 个像素点，板在三维空间的哪儿？"
#  你算完，把结果打包成 Observation 交回去。
#
#  它在这个流程里的位置：
#
#      sim 造出 DetectionFrame（只有 2D 像素点）
#              ↓ pipeline.py:47 调你的 solve()
#      【本文件】像素 4 点  ──►  三维位置 rel_pos + 角度 rel_rpy
#              ↓ 你返回 Observation
#      pipeline 发到公告板 → 信息面板显示 / 交给你的 tracker 下一步用
#
#  为什么需要 PnP：
#      相机只给你"像素坐标"（2D），没有深度。
#      但板子的真实尺寸是已知的（0.135 m × 0.055 m），
#      用"已知尺寸 + 4 个像素点 + 内参"就能反推出深度 —— 这就是 PnP。
#
#  坐标系的三个名字（背下来）：
#      C1  相机系本身（跟着相机转）
#      C'  和 C1 同原点，但「轴方向和世界一样」——在这系里板的姿态才简单
#      G   云台系：原点在云台中心，轴方向也跟世界一样
#          本文件最后要交的就是 G 系的 rel_pos
# =============================================================================
from __future__ import annotations   # 让下面的类型注解可以延迟求值（Python 写法，照抄）

import math                          # 标准库：要 math.radians() 把「度」转「弧度」

import numpy as np                   # numpy：数组库，对应 C++ 的 cv::Mat 那一套

from config import cfg                       # 全局配置（data.yaml 读完后的对象树）
from core.algorithms.math.transform import rpy_to_R   # 欧拉角[r,p,y] -> 3x3 旋转矩阵
from core.bus.dataflow import ArmorObservation, Observation   # 你要交的两个数据结构
from core.entities.property.entity_types import EntityType    # 实体类型枚举（判断是不是前哨站）
from core.interfaces.pose_solver import PoseSolver, register_pose_solver  # 基类 + 注册函数
from custom.components.armor_solvers import get_solver        # 现成的单板 PnP 实现


# @register_pose_solver("yours") 这叫「装饰器」，作用相当于"把这个类登记进花名册"。
# 没有它，启动时的选择界面里就看不到你的方案。
# 括号里的 "yours" 就是选择界面显示的名字（想改名改这里）。
@register_pose_solver("yours")
class YourPoseSolver(PoseSolver):
    # 选择界面上，你这一行下面显示的小字说明
    description = "我的方案：位姿解算（M0）"

    # -------------------------------------------------------------------------
    # __init__ 是构造函数：程序启动、选择完方案后，只跑一次。
    # 对应 C++ 的 YourPoseSolver() 构造函数。
    # -------------------------------------------------------------------------
    def __init__(self):
        # self 就是"我自己这个对象"（C++ 的 this，但 Python 要显式写出来）。

        # 从配置里读"用哪个 PnP 实现"（data.yaml 里 sim.pnp_method，现在是 "ippe"）。
        # get_solver("ippe") 会返回一个 IppeSolver 对象，它有一个 estimate() 方法。
        # 为什么在这里取而不是每帧取？—— 每帧取要重新创建对象，浪费。
        self._solver = get_solver(cfg.sim.pnp_method)

        # 调试用的计数器（统计 solve 被调了多少次，用来控制打印频率）
        self._n = 0

    # -------------------------------------------------------------------------
    # solve 就是你的工位：平台每来一帧，喊你一次。
    #   frame       : DetectionFrame —— 这一帧检测到的所有板（只有 2D 像素点）
    #   self_state  : SelfState      —— 自车状态（云台在哪、相机在哪、内参多少）
    #   返回值       : Observation    —— 你算出的三维位姿
    # -------------------------------------------------------------------------
    def solve(self, frame, self_state) -> Observation:

        # ---- 第 0 步：先把这一帧用得到的"自车信息"取出来，起短名字 ----
        cam = self_state.camera          # 相机状态对象（里面有 pos / rpy / K 三个字段）

        # K：相机内参矩阵 3x3。本项目约定「主点在图像正中心」，即
        #    K = [[f,0,0],[0,f,0],[0,0,1]]，f = 800 像素。
        #    作用是：像素坐标 ←→ 归一化坐标（射线方向）的换算。
        K = cam.K

        # rpy_to_R：把欧拉角 [roll, pitch, yaw] 转成 3x3 旋转矩阵。
        #    为什么需要它：板子在「绝对方向系 C'」里姿态才有简单形式
        #    （法线只由 psi 决定），所以要把"相机自己转了多少"作为输入交给 PnP。
        R_cam_to_abs = rpy_to_R(cam.rpy)

        # 相机光心相对云台中心的位移。
        #   self_state 里所有 pos 都是「世界绝对坐标」，所以两个位置相减就是位移。
        #   这个值的用途：PnP 算出来的位置是"相对相机光心"的，
        #   而 Observation 要求"相对云台中心"，所以在最后要加上这个偏移。
        camera_pos_gimbal = np.asarray(cam.pos, float) - np.asarray(self_state.gimbal.pos, float)

        # ---- 第 1 步：准备一个空列表，用来装"每块板的观测结果" ----
        # Python 的 [] 就是空列表，对应 C++ 的 std::vector<ArmorObservation> obs;
        obs_armors = []

        # ---- 第 2 步：遍历这一帧检测到的每一块板 ----
        # for det in frame.detections  ==  C++ 的 for (auto& det : frame.detections)
        for det in frame.detections:

            # 2.1 圆靶（能量机关）不是矩形板：它的 center 字段有值。
            #     矩形板的 center 是 None（Python 的 None == C++ 的 nullptr）。
            #     M0 阶段先不做圆靶，直接跳过（continue == C++ 的 continue）。
            if det.center is not None:
                continue

            # 2.2 取出 4 个角点的像素坐标
            pts = det.image_points_2d
            if pts is None:              # 万一没有（理论上不会）
                continue

            # np.asarray 把"可能是 list 的东西"转成 numpy 数组，
            # 后面做数学运算必须是 numpy 数组（就像 OpenCV 运算要求 Mat）。
            pts = np.asarray(pts, float)

            # 2.3 形状检查：必须是 4 行 2 列（4 个点，每个点 x/y）
            #     .shape 对应 C++ 的 .size()/尺寸信息
            if pts.shape != (4, 2):
                continue

            # 2.4 板子的「安装俯仰角」theta_0。
            #     车辆装甲板朝上抬 15°，配置里写成 -15.0（FLU：抬头为负）。
            #     前哨站朝下低 15°，配置里写成 +15.0。
            #     ⚠️ 这是「板装在车上时的固定倾角」，不是自车的 pitch！
            #     下面这行是 Python 的三元表达式：
            #         A if 条件 else B   等价于 C++ 的  条件 ? A : B
            tilt_deg = (cfg.outpost.armor_tilt
                        if det.entity_type == EntityType.Outpost
                        else cfg.robot.armor_tilt)

            # 配置里写的是「度」，数学函数要「弧度」，必须转换。
            # math.radians(-15.0) = -0.2618 弧度
            mount_pitch = math.radians(float(tilt_deg))

            # ---- 第 3 步：真正干活 —— 调现成的单板 PnP ----
            # 注意：函数名后面跟着 camera_k= ... 这种写法叫「关键字参数」，
            #       意思是按「参数名」传值，顺序无所谓，比按位置传更不容易错。
            #       等价于 C++ 里写 Config{.camera_k=K, .armor_size=...}。
            #
            # 输入：
            #   camera_k                 内参 3x3
            #   armor_size               板的规格（"small"/"large"），用来查真实尺寸
            #   image_points_2d          4 个像素点，顺序 LT/RT/RB/LB
            #   rot_camera_to_abs_camera 相机姿态旋转矩阵
            #   mount_pitch              板的安装俯仰（弧度）
            # 输出（Python 可以一次返回多个值，本质是个元组）：
            #   pos_C  板中心在 C' 系的位置，单位「米」，形状 (3,)
            #   rpy_C  板在 C' 系的欧拉角 [0, theta_0, psi]，单位「弧度」
            pos_C, rpy_C = self._solver.estimate(
                camera_k=K,
                armor_size=det.armor_size,
                image_points_2d=pts,
                rot_camera_to_abs_camera=R_cam_to_abs,
                mount_pitch=mount_pitch,
            )

            # 3.1 解不出来（4 点共线、太近、退化等）时，est imate 返回 (None, None)。
            #     那就跳过这块板，不影响其它板。
            if pos_C is None:
                continue

            # ---- 第 4 步：把位置从「相机光心」换到「云台中心」 ----
            # C' 和 G 这两个坐标系「轴方向完全一致，只是原点不同」，
            # 所以换系只需要加一个平移向量，不需要再做旋转。
            #     rel_pos = 板相对相机的位移 + 相机相对云台的位移
            #             = 板相对云台的位移   ✓
            rel_pos = np.asarray(pos_C, float) + camera_pos_gimbal

            # 角度不变（因为两系轴方向一致），但用 .copy() 复制一份，
            # 避免后面万一改动影响原数组（Python 的数组是引用，这点和 C++ 一样）。
            rel_rpy = np.asarray(rpy_C, float).copy()

            # ---- 第 5 步：把这一块板的结果打包成一条观测 ----
            # ArmorObservation 是个 dataclass（相当于 C++ 的 struct），
            # 括号里按「字段名=值」传，字段必须和数据类定义一致。
            obs_armors.append(ArmorObservation(
                entity_type=det.entity_type,   # 原样抄
                rel_pos=rel_pos,               # ★ 你算的：位置（米，G 系）
                rel_rpy=rel_rpy,               # ★ 你算的：角度（弧度）
                armor_size=det.armor_size,     # 原样抄
                image_points_2d=pts,           # 原样抄（方便调试时画点）
                lit=det.lit,                   # 原样抄（灯条是否点亮）
            ))
            # .append(x) == C++ 的 push_back(x)

        # ---- 第 6 步：临时调试打印（M0 验收用，通过后就删掉）----
        # 这段和算法无关，纯粹为了让你在终端看到数值。
        self._n += 1
        if obs_armors and self._n % 30 == 0:   # 有板 且 每 30 次调用打一条（防刷屏）
            a = obs_armors[0]                  # 只看第一块板
            print(f"\n===== solve() 第 {self._n} 次 | 板数 {len(obs_armors)} =====")
            print(f"  rel_pos (G系, m)  = [{a.rel_pos[0]:8.3f}, {a.rel_pos[1]:8.3f}, {a.rel_pos[2]:8.3f}]")
            print(f"  rel_rpy (rad)     = [{a.rel_rpy[0]:.3f}, {a.rel_rpy[1]:.3f}, {a.rel_rpy[2]:.3f}]")
            print(f"  距离 |pos|        = {float(np.linalg.norm(a.rel_pos)):.3f} m")

        # ---- 第 7 步：交卷 ----
        # Observation 两个字段：obs_armors（列表）+ timestamp（时间戳）。
        # float() 是确保类型是 Python 的 float，而不是 numpy 的标量类型。
        return Observation(obs_armors, float(frame.timestamp))
