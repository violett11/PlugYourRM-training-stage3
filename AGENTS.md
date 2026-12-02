# AGENTS.md — PlugYourRM 项目速查

> 给 AI 助手和新会话看的项目简报。**每次开新会话先读这个文件**，别从头翻仓库。

---

## 1. 项目是什么

可插拔的 **RoboMaster 自瞄跟踪器仿真平台**。平台负责物理、传感器、云台伺服、渲染；
**你只写算法**（位姿解算 + 跟踪器）。

- 仓库：https://github.com/Jacob123-p/PlugYourRM
- 本地：`~/PlugYourRM`（WSL，Ubuntu-22.04）
- 训练文档：`C:\Users\lenovo\Desktop\robomaster\培训阶段3.pdf`

---

## 2. 环境与运行

```bash
cd ~/PlugYourRM
source .venv/bin/activate
python main.py
```

- Python 3.10.12；依赖 `numpy 2.2.6 / scipy 1.15.3 / pyyaml 6.0.3 / pygame 2.6.1`
- **没有命令行参数、没有 headless 模式**（`entrance/cli.py` 明确写了）
- 仿真参数改 `config/data/data.yaml`（当前 `frame: G`、`custom.target_fps: 300.0`）

### 游戏内按键

| 键                  | 作用                                   |
| ------------------- | -------------------------------------- |
| `Enter`           | 选择界面逐列确认                       |
| `Enter + 1/2/3/4` | 造 Hero / Infantry / Sentry / Engineer |
| `KP9` / `KP8`   | 开/关自瞄 / 自动开火                   |
| `M`               | 曲线面板                               |
| `R` / `ESC`     | 复位 / 回选择界面                      |
| `1`               | 切换受控车                             |

⚠️ **进场必须先造一辆车**（没有受控车就没有相机）。
⚠️ **必须切英文输入法**，否则按键抓不到。

---

## 3. 要写的两个文件

```
custom/schemes/your_scheme/
├── __init__.py            # 包标记，不要动
├── your_pose_solver.py    # 检测 → 观测（PnP）
└── your_tracker.py        # 观测 → 预测 + 火控
```

**⚠️ 新建目录必须有 `__init__.py`**，否则 `discover()` 扫不到
（现象：代码写了，选择界面里没有）。

---

## 4. 接口契约

### PoseSolver

```python
def solve(self, frame, self_state) -> Observation: ...
def reset(self) -> None: ...
```

- 输入 `DetectionFrame` + `SelfState`
- 输出 `Observation`，**每块看到的板一条 `ArmorObservation`**
- 空帧也要返回 `Observation([], frame.timestamp)`

### Tracker

```python
def step(self, obs, self_state) -> List[Prediction]: ...
def reset(self) -> None: ...
```

- 输入 `Observation` + `SelfState`
- 输出 `List[Prediction]`，**第一条是"该打谁"**
- 没目标 → 返回空列表 `[]`

---

## 5. 数据结构（`core/bus/dataflow/`）

```python
@dataclass
class ArmorObservation:
    entity_type: EntityType
    rel_pos: np.ndarray              # 表达系由 cfg.sim.frame 定（G=相对云台中心 / W=绝对世界）
    rel_rpy: np.ndarray              # [2]=板在绝对系下的偏航 psi，[1]=安装俯仰
    armor_size: str = ""
    image_points_2d: Optional[np.ndarray] = None
    lit: bool = False

@dataclass
class Observation:
    obs_armors: List[ArmorObservation] = field(default_factory=list)
    timestamp: float = 0.0

@dataclass
class Prediction:
    target_type: TargetType
    center: np.ndarray
    armors: List[np.ndarray]          # armors[0] 是【未来时刻】的板位置（已按 total_delay 前推）
    timestamp: float
    is_tracking: bool
    aim_rate: Optional[np.ndarray] = None      # [yaw_rate, pitch_rate] rad/s
    gimbal_target: Optional[GimbalTarget] = None

@dataclass
class ShotSolution:                # core/bus/dataflow/control.py
    yaw: float
    pitch: float
    yaw_rate: float = 0.0
    pitch_rate: float = 0.0
    fire: bool = False
    fire_mode: str = "auto"
    fire_key: Optional[int] = None
    cooldown: float = 0.0
    timestamp: float = 0.0
```

---

## 6. ⚠️ 四个必须记住的坑

1. **`Observation` 是「板」不是「车」** —— 消息不带目标身份，
   **哪两块板属于同一辆车由 tracker 自己判断**。
2. **`Prediction` 只用于渲染，云台不认它。**
   要让云台动，必须自己发：

   ```python
   from core.bus.public_bus import public_bus
   from core.bus.messages import PublicMessages
   public_bus().publish(PublicMessages.CONTROL, solution)
   ```
3. **异常会静默杀死 keeper 线程** —— 现象是"画面还在动、云台再也不动"。
   终端里会有 `[Keeper] 设备线程因异常退出` + traceback。按 `ESC` 回选择界面重进。
4. **只改 `custom/`**；`sim/` 和 `core/` 只在必要时动。

---

## 7. 里程碑与验收

| 里程碑                   | 验收标准                                             |
| ------------------------ | ---------------------------------------------------- |
| **M0 位姿解算**    | 信息面板 `obs_armors` 有数；观测点贴在装甲板上     |
| **M1 最小自瞄**    | 静止靶能打中（观测位置直接算云台角 + `fire=True`） |
| **M2 预测**        | 曲线面板 `pred` 领先 `obs`；能打匀速直线目标     |
| **M3 选板 + 火控** | 小陀螺、前哨站                                       |

**有余力**：自写 PnP / 自写弹道 / 多目标 MOT / 能量机关

---

## 8. 平台给的现成工具（可以不用，也可以对照着看）

| 工具                               | 位置                                                                                   |
| ---------------------------------- | -------------------------------------------------------------------------------------- |
| 单板 PnP（IPPE）                   | `custom/components/armor_solvers/ippe.py`                                            |
| 弹道解算（TJURM）                  | `custom/components/traj_solvers/tjurm_traj_solver.py`                                |
| 卡尔曼 / EKF / UKF                 | `core/algorithms/filters/kalman.py`、`extended_kalman.py`、`unscented_kalman.py` |
| 数学（四元数/变换/角度/距离/求交） | `core/algorithms/math/`                                                              |
| PID / MPC                          | `core/algorithms/control/`                                                           |

---

## 9. 文档索引（按需读，不要全读）

| 文件                             | 什么时候读                     |
| -------------------------------- | ------------------------------ |
| `README.md`                    | 第一次，重点看"三、要补的环节" |
| `docs/coordinate_systems.md`   | 写位姿解算之前**必读**   |
| `docs/writing_your_tracker.md` | 写跟踪器之前**必读**     |
| `docs/architecture.md`         | 想搞清楚 pipeline 怎么串起来时 |
| `docs/bus_and_messages.md`     | 消息传不出去时                 |

**别读 `core/` 和 `sim/` 的实现** —— 那是平台，读了浪费时间。

---

## 10. 调试手段

```python
# 在任意位置打文本（不用 print）
from core.bus.messages import PublicMessages
from core.bus.dataflow import DrawText
public_bus().publish(PublicMessages.DEBUG_TEXT, DrawText(...))
```

- **曲线面板**：游戏里按 `M`
- **终端**：`Keeper` 的 traceback 都在这里，**盯着它**
- 单帧/多帧逻辑**可以脱离 GUI 测**：`Observation` / `Prediction` 都是普通 dataclass，
  直接构造对象调 `solve()` / `step()` 即可（**写单元测试优先用这条路**）

---

## 11. 已验证的环境事实（2026-11-09）

- `pygame` 显示可用：默认 `x11`、`wayland`、`dummy` 三种驱动都能 `set_mode`
- `SDL_VIDEODRIVER=dummy` 能**无头启动** `main.py`（跑满 12 秒不崩，无 traceback）
  → 可在没有窗口的情况下检查启动期错误
- ⚠️ 不要把 `SDL_VIDEODRIVER` 设成空字符串 `""`，会报 `windows not available`
- `KP*` 指**小键盘（Numpad）**，源码只绑了 `K_KP9` 等，**没有备用键**
  （`sim/managers/keyboard_manager.py:78-85`）。笔记本没有小键盘时：
  用 `Fn + NumLock` 开启模拟小键盘（`U I O` → `7 8 9`，即 KP9 = `O`），
  或按需在 `spec_key_func_map` 里补字母备用键
- 用户已实测：**窗口能弹出，小键盘可用**
- git 基线：tag `baseline-before-m0`（commit eebf115）
