# Codex 项目说明

本项目协作模式由 Codex 负责规划、任务拆分及评审，Dot 侧执行 Agent 负责代码实现与验收测试。测试统一使用 py -3.10 -B -S tools/venv_py_boot.py -m pytest tests。

请从仓库根目录工作。

- Python 3.10 虚拟环境位于 `.venv/`。安装方式见 [README.md](README.md)。
- 模型与数据流水线代码在 `src/`，校园照片入库、预标注与人工复核工具在 `tools/campus_pipeline/`。操作步骤见[校园采集与标注手册](docs/campus_collection_and_labeling_guide.md)。
- 用户确认整批照片已经人工修框后，才运行批次确认步骤。
- 在 Windows 上运行全量测试（含离屏 Qt 用例）。报告实验成绩时注明数据来源及划分。
- 原始照片、数据清单中的本机路径、模型权重、运行日志和个人论文材料保存在本地。提交前核对暂存差异。
