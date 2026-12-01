# 源码目录 (Source Code)

本目录按 12 个递进学习阶段组织课程的概念解析与核心教学代码。

## 目录规范

- `phase-1-spatial-math/` ~ `phase-12-capstone-deployment/`：
  - `README.md`：本阶段目标、文件索引、运行命令与完成检查清单；
  - `CONCEPT.md`：本阶段深度核心概念解析（资深程序员心智映射 + 数学直觉 + 架构演进 + 避坑指南）；
  - `01-*.py`, `02-*.py` ...：单文件自包含教学脚本，遵循「概念引入 → 从零实现 → 可视化验证 → 练习与思考题（附答案）」四段式设计。
- `utils/`：跨阶段复用的轻量级纯 Python/NumPy/PyTorch 刚体变换工具库 (`transforms.py`) 与三维可视化辅助工具 (`viz_3d.py`)。

## 运行方式

始终建议在仓库根目录下运行任意阶段脚本，输出的可视化图表将统一归档至 `outputs/phase-X/`：

```bash
python src/phase-1-spatial-math/01-3d-vectors-frames.py
```
