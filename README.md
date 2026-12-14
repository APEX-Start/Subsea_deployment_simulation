# Subsea Deployment Simulation

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Source code and documentation for the subsea deployment simulations published in *Ocean Engineering*.

**[Dynamic modeling and response analysis of subsea deployment with variable-length wire rope and complex terminal payload](https://doi.org/10.1016/j.oceaneng.2026.130054)**<br>
Yuecheng Shen, Baoping Cai, Chuntan Gao, Xintong Wang, Yinhang Zhang, Xinquan Jia, Lei Gao, and Jing Liu<br>
*Ocean Engineering*, **377** (2027), 130054 · [DOI: 10.1016/j.oceaneng.2026.130054](https://doi.org/10.1016/j.oceaneng.2026.130054)

<details>
<summary>Cite this paper / 引用本文（BibTeX）</summary>

```bibtex
@article{Shen2027SubseaDeployment,
  author = {Shen, Yuecheng and Cai, Baoping and Gao, Chuntan and Wang, Xintong and Zhang, Yinhang and Jia, Xinquan and Gao, Lei and Liu, Jing},
  title = {Dynamic modeling and response analysis of subsea deployment with variable-length wire rope and complex terminal payload},
  journal = {Ocean Engineering},
  year = {2027},
  volume = {377},
  pages = {130054},
  doi = {10.1016/j.oceaneng.2026.130054}
}
```

</details>

**[English](#english) | [中文](#chinese)**

---

<a id="english"></a>

## English

### Overview

The model simulates a vessel lowering a pressure control head (PCH) and tool string on a variable-length wire rope. It predicts deployment time, horizontal landing offset, top-end tension, and nominal axial stress.

- **Vessel motion:** Wave response amplitude operators (RAOs) determine the six-degree-of-freedom vessel motion that drives the suspension point.
- **Wire rope:** The top element grows as the winch pays out rope. New nodes are inserted to represent the increasing length.
- **Payload:** Each segment of the PCH and tool string has geometry-dependent buoyancy, drag, and added mass.

The simulation engine uses `scipy.integrate.solve_ivp` to solve the coupled nonlinear ODE system.

### Project Structure

```
Subsea_deployment_simulation/
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── src/
│   └── subsea_deployment_simulation/
│       ├── __init__.py
│       ├── high_fidelity_sim.py      # Core simulation model
│       └── plotting_style.py          # Publication-style plotting helpers
├── scripts/
│   ├── convergence_analysis.py        # Mesh/solver convergence study
│   ├── sensitivity_analysis.py        # LHS-based parameter sensitivity
│   └── visualization/                 # Paper figure generators (plot_01 … plot_12)
├── notebooks/
│   └── sea_current.ipynb              # Interactive ocean current exploration
├── data/                              # Small example data (if any)
├── results/                           # Generated outputs (not tracked)
│   ├── visualization/                 # Simulation payloads (npz)
│   └── figures/                       # Generated SVG figures
├── docs/
│   ├── usage.md
│   ├── visualization.md
│   └── reproduction.md
└── tests/
    └── test_imports.py
```

### Installation

```bash
git clone https://github.com/APEX-Start/Subsea_deployment_simulation.git
cd Subsea_deployment_simulation
python -m venv .venv
# Windows:
.\.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

### Quick Start

**Run the main simulation:**

```bash
python -m subsea_deployment_simulation.high_fidelity_sim
```

**Run convergence analysis:**

```bash
python scripts/convergence_analysis.py --mode catenary
python scripts/convergence_analysis.py --mode mesh --quick
```

**Run sensitivity analysis:**

```bash
python scripts/sensitivity_analysis.py --quick
python scripts/sensitivity_analysis.py --samples 50
```

**Generate paper figures** (requires simulation output first):

```bash
python scripts/visualization/plot_01_upper_boundary_heave_disturbance.py
python scripts/visualization/plot_11_operational_window.py
```

### Configuration

All default simulation parameters are in `src/subsea_deployment_simulation/high_fidelity_sim.py` as the `DEFAULT_CONFIG` dictionary. Key parameters include:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `N` | 2 | Number of wire rope segments |
| `L` | 100 m | Wire rope length |
| `d` | 0.032 m | Wire rope diameter |
| `m_b` | 500 kg | Payload mass |
| `total_water_depth` | 1500 m | Water depth |
| `release_speed` | 0.6 m/s | Lowering speed |

---

<a id="chinese"></a>

## 中文

### 项目简介

本仓库提供发表于《Ocean Engineering》的[论文](https://doi.org/10.1016/j.oceaneng.2026.130054)所用的仿真代码及文档。引用信息和 BibTeX 见页首。

模型模拟母船通过变长钢丝绳下放压力控制头（PCH）和工具串的过程，主要计算下放时间、着底水平偏移量、绳顶张力和钢丝绳名义轴向应力。

- **母船运动**：根据波浪响应幅值算子（RAO）计算母船六自由度运动，确定悬挂点的运动边界条件。
- **变长钢丝绳**：通过伸长顶部单元并插入新节点，模拟绞车连续放绳的过程。
- **末端载荷**：根据压力控制头和工具串各段的几何形状，分别计算浮力、阻力和附加质量。

### 核心功能

- **`high_fidelity_sim.py`** — 主仿真模块，集成母船运动、波浪激励、钢丝绳非线性动力学
- **`convergence_analysis.py`** — 网格/步长收敛性验证与静态悬链线对比
- **`sensitivity_analysis.py`** — 拉丁超立方采样（LHS）参数敏感性分析
- **`scripts/visualization/`** — 论文图表生成脚本（12 张图）
- **`sea_current.ipynb`** — 海流流速剖面交互分析

### 安装与使用

```bash
git clone https://github.com/APEX-Start/Subsea_deployment_simulation.git
cd Subsea_deployment_simulation
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install -e .
```

运行主仿真：

```bash
python -m subsea_deployment_simulation.high_fidelity_sim
```

参数修改请编辑 `src/subsea_deployment_simulation/high_fidelity_sim.py` 顶部的 `DEFAULT_CONFIG` 字典。

### 注释说明

主仿真代码内含详细中文工程参数释义。更多使用说明请参阅 `docs/` 目录。
