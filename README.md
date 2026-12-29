# 基于深度学习的校园垃圾分类识别系统的设计与实现

本科毕业设计项目：面向校园场景的垃圾图像检测与分类系统。

分类标准采用 **GB/T 19095—2019** 生活垃圾四分类：

| 类别 ID | 中文名称 | 英文标识 |
| --- | --- | --- |
| 0 | 可回收物 | recyclable |
| 1 | 有害垃圾 | hazardous |
| 2 | 厨余垃圾 | kitchen |
| 3 | 其他垃圾 | other |

## 本地桌面应用（PyQt5 / Python / SQLite）

Windows 快捷启动：安装依赖后，双击项目根目录的 [launch_desktop.cmd](launch_desktop.cmd) 即可，无需手动输入命令。也可以为该脚本创建桌面快捷方式。

安装原项目依赖后，在仓库根目录运行：

```powershell
py -3.10 -B -S tools/venv_py_boot.py -m src.app
```

已实现五页桌面应用、后台图片/视频/摄像头推理、本地 SQLite 检测记录、模型对比及分类知识提示。GPU 训练期间使用默认 CPU 推理；应用不会启动训练或自动修改数据集。模型正式选型仍以真实实验为准。

详见 [桌面应用操作与复现说明](docs/desktop_app_guide.md)。训练数据、权重、原始日志和数据库保持本地，不自动公开。

## 当前阶段

截至 2026-12-30，E0、C1、E1–E4 已完成统一 80 轮公开集训练及六组最佳权重的验证/独立测试评估。预设协议仅凭验证集冻结 E0（YOLOv8n 基线）为当前部署候选，改进模块未达到综合增益门槛；校园独立评估仍待人工确认和继续采集。详见 [正式实验报告](docs/results/public4_eval_20261230/public4_evaluation_report.md)、[指标汇总 CSV](docs/results/public4_eval_20261230/summary.csv) 和 [消融解读及下一步](docs/results/public4_eval_20261230/analysis_notes.md)。评估可用 `py -3.10 -B -S tools/venv_py_boot.py -m src.eval_all --device 0` 在同一冻结数据及本地权重上重现。

当前已完成 **阶段 0（工程骨架、可复现环境与最小改进链路）** 的代码实现：

- 已具备核心模块代码（CBAM、WIoU、四类映射与 Detector、训练入口）与 3 份改进模型 YAML；
- 已具备单元测试（`tests/test_core.py`）、合成数据链路冒烟脚本（`tests/smoke_train.py`）与 GUI 冒烟脚本（`tests/smoke_gui.py`）；
- **尚未开展校园真实数据集上的正式训练与评测，本文档不包含任何 mAP、准确率等真实精度结果**；下文参数量仅为模型静态结构对比。正式实验结果将在后续阶段如实记录于 `docs/results/`。

## 核心改进方向

- **基线模型**：YOLOv8n（`nc=4`，`n` 尺度首层通道 16）。
- **轻量化**：Ghost 轻量化配置（`configs/yolov8n-ghost.yaml`、`yolov8n-ghost-cbam.yaml`）同时采用 YAML 顶层 `Conv → GhostConv` 与 `C2f → C3Ghost`。实测仅替换 YAML 顶层 `Conv` 只能把参数量降到基线的 90.7%（YOLOv8 大部分参数位于 `C2f` 内部 Bottleneck），叠加 `C3Ghost` 后参数量降至基线的 **57.1%**。
- **注意力机制**：自定义 `CBAM`（`src/modules.py`，通道注意 + 空间注意，注入 Ultralytics `parse_model` 模块表）以显式 `n` 尺度缩放后的输入通道数插入主干第 64/128/256 通道特征后，保持 neck 的 `Concat` 分支通道不变。
- **损失函数**：WIoU v1（`src/losses.py`），通过 `wiou_context` 仅在 `with` 块内替换 `ultralytics.utils.loss.bbox_iou` 的 CIoU 分支（单进程单卡生效），验证集 mAP 所用的 `metrics.box_iou` 与标签分配 `tal` 不受影响；`DFLoss` 保持原样。
- **交互界面**：基于 PyQt5 实现图片 / 视频 / 摄像头的识别与结果展示界面（阶段 2 完善完整交互功能，阶段 0 已提供 `detector.py` 推理内核与 GUI 冒烟验证）。

### 静态参数量对比（`nc=4, scale=n`，非精度指标）

| 配置 | 参数量 | 相对基线 | 首层输出通道 |
| --- | --- | --- | --- |
| 官方 `yolov8n.yaml`（基线） | 3,011,628 | 100.00% | 16 |
| `yolov8n-ghost.yaml`（GhostConv + C3Ghost） | 1,719,728 | 57.10% | 16 |
| `yolov8n-cbam.yaml`（3 处 CBAM） | 3,022,674 | 100.37% | 16 |
| `yolov8n-ghost-cbam.yaml`（Ghost + CBAM） | 1,730,774 | 57.47% | 16 |

### 国标易错投放口径说明

- 大骨头（猪牛大骨等）难以自然降解，属于 **其他垃圾**；小型碎骨、鱼刺等属于厨余垃圾。
- 充电电池、纽扣电池、锂电池属于 **有害垃圾**，不属于可回收物或其他垃圾。
- `src/category_map.py` 中的 `COMMON_MISTAKES` 定位是**数据清洗（细类 → 四类映射核对）与 GUI 人工核对提示参考表**，不代表模型自动识别具体细类物品的能力。
- 系统检测严格按模型输出的 `cls` 分类；对**低置信度**结果提示“建议人工核对”，不篡改类别、不强制归入“其他垃圾”。

## 目录结构

| 路径 | 说明 |
| --- | --- |
| `src/` | 核心代码（训练、评估、模型改进、推理与界面等） |
| `tools/campus_pipeline/` | 校园照片入库、预标注、LabelImg 修框和批次确认 |
| `AGENTS.md` | Codex 的项目工作说明 |
| `configs/` | 数据与模型配置、数据划分清单 |
| `tests/` | 单元测试与冒烟测试 |
| `docs/results/` | 实验与冒烟测试证据 |
| `docs/thesis/` | 论文过程材料 |

以下目录/文件属于本地资源，**不纳入版本控制**（已在 `.gitignore` 中忽略）：

- `.venv/`：本地 Python 虚拟环境
- `datasets/`：原始与清洗后的数据集
- `weights/`：预训练与训练得到的权重
- `runs/`：训练与推理输出
- `.cache/`：pip / torch / ultralytics 本地缓存

## 环境安装与复现步骤

> 注意：若本仓库路径包含空格，Windows PowerShell 中所有路径参数请使用引号包裹。建议将 `PIP_CACHE_DIR`、`TORCH_HOME` 指向仓库下的 `.cache/` 避免占满系统盘（`TMP`/`TEMP` 保持系统默认即可，不要放进工作区沙箱受限目录）。

```powershell
$root = (Get-Location).Path  # 在仓库根目录下执行自动定位
Set-Location -LiteralPath $root
$env:PIP_CACHE_DIR = Join-Path $root '.cache\pip'
$env:TORCH_HOME = Join-Path $root '.cache\torch'
New-Item -ItemType Directory -Force -Path $env:PIP_CACHE_DIR,$env:TORCH_HOME | Out-Null

# 1) 创建 Python 3.10 虚拟环境
py -3.10 -m venv .venv

# 2) 先安装 cu121 版 PyTorch（避免后续依赖解析拉到 CPU 版）
& '.\.venv\Scripts\python.exe' -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
#    国内网络如访问 download.pytorch.org 超时，可改用阿里云 PyTorch wheel 镜像：
#    & '.\.venv\Scripts\python.exe' -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://mirrors.aliyun.com/pytorch-wheels/cu121/

# 3) 再安装 requirements.txt 中的其余依赖（已锁定 numpy==1.26.4、ultralytics==8.3.253 等）
& '.\.venv\Scripts\python.exe' -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
#    纯国内 PyPI 依赖加速可在步骤 3 追加：--index-url https://mirrors.huaweicloud.com/repository/pypi/simple/ --extra-index-url https://download.pytorch.org/whl/cu121
```

> 说明：`requirements.txt` 中 PyTorch 行为 `torch==2.5.1+cu121` 与 `torchvision==0.20.1+cu121`（不带本地文件路径），因此步骤 3 必须保留 cu121 的 `--extra-index-url`。请勿将 `numpy` 升到 2.x，也不要为了跑 YOLOv5 对照去装 PyPI 的 `yolov5` 包或降级 torch/numpy。

安装完成后准备预训练权重（放入 `weights/`，已被 `.gitignore` 忽略）：

- `weights/yolov8n.pt`：基线预训练权重（`https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt`）；
- `weights/yolo11n.pt`：Ultralytics `amp=True` 时 `check_amp` 自检用（`https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt`，缺失时 Ultralytics 会自动下载）；
- `weights/yolov5s.pt`：YOLOv5s 对照权重（可选，仅 YOLOv5s 对照微冒烟使用）。

安装完成后可核验环境：

```powershell
& '.\.venv\Scripts\python.exe' -m pip check
& '.\.venv\Scripts\python.exe' -c "import torch, numpy, ultralytics; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(numpy.__version__, ultralytics.__version__)"
```

## 已实现模块与可用命令

### 核心代码与配置

| 路径 | 说明 |
| --- | --- |
| `src/modules.py` | `CBAM(c1, kernel_size=7, reduction=16)` 及通道/空间子模块，注入 `ultralytics.nn.tasks.CBAM` |
| `src/losses.py` | `wiou_loss`（xyxy 输入）、`wiou_context(enabled=True)` 上下文管理器（退出/异常自动恢复） |
| `src/category_map.py` | 国标四类（0–3）中英文映射、投放建议、`COMMON_MISTAKES` 核对参考表 |
| `src/detector.py` | `Detector`、`build_result`、`ModelLoadError`；中文/空格路径读图写图，低置信黄框提示不改 `cls` |
| `src/train.py` | `build_model`、`resolve_data_arg`、`train_model`；支持 `--iou ciou\|wiou` 等 CLI 参数 |
| `configs/data.yaml` | `nc: 4`、`path: datasets/yolo`（正式数据路径，冒烟不会改动它） |
| `configs/yolov8n-{ghost,cbam,ghost-cbam}.yaml` | 三份改进结构 YAML，均显式 `nc: 4`、`scale: n` 与完整 `scales` |

### 测试与冒烟命令

```powershell
# 1) 核心单元测试（不污染仓库缓存目录）
& '.\.venv\Scripts\python.exe' -B -m pytest tests/test_core.py -v -p no:cacheprovider

# 2) 训练入口 CLI
& '.\.venv\Scripts\python.exe' -m src.train --help
& '.\.venv\Scripts\python.exe' -m src.train --cfg configs/yolov8n-cbam.yaml --weights weights/yolov8n.pt --data configs/data.yaml --iou ciou --epochs 100 --imgsz 640 --batch 16 --device 0 --name exp_cbam

# 3) 阶段 0 合成小数据冒烟（仅验证训练/反传/权重回读链路，结果不代表真实精度，不写入 datasets/）
#    需 GPU 可用；YOLOv5s 对照首次运行若缺 .cache/yolov5 会自动 git clone v7.0
& '.\.venv\Scripts\python.exe' -B tests/smoke_train.py
#    冒烟产物：docs/results/phase0_smoke_summary.json、phase0_smoke_metrics.csv（权重在 runs/phase0_smoke/ 下）

# 4) GUI 离屏冒烟（自动加载冒烟 E2 的 best.pt 推理并截图到 docs/results/phase0_gui_smoke.png）
$env:QT_QPA_PLATFORM = 'offscreen'
& '.\.venv\Scripts\python.exe' -B tests/smoke_gui.py
Remove-Item Env:QT_QPA_PLATFORM
```

## 开源与学术规范

本项目基于 Ultralytics YOLOv8 开源项目二次开发，遵循其开源许可证（AGPL-3.0）及相关组件的许可证要求；实验数据、标注与结果均如实记录，不伪造、不篡改。
