# 水下下放仿真

[![English](https://img.shields.io/badge/English-64748b?style=for-the-badge)](./README.md) [![简体中文](https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-0969da?style=for-the-badge)](./README.zh-CN.md)

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

本仓库提供以下《Ocean Engineering》论文所用的水下下放仿真代码及文档。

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

---

## 项目简介

模型模拟母船通过变长钢丝绳下放压力控制头（PCH）和工具串的过程，主要计算下放时间、着底水平偏移量、绳顶张力和钢丝绳名义轴向应力。

- **母船运动**：根据波浪响应幅值算子（RAO）计算母船六自由度运动，确定悬挂点的运动边界条件。
- **变长钢丝绳**：通过伸长顶部单元并插入新节点，模拟绞车连续放绳的过程。
- **末端载荷**：根据压力控制头和工具串各段的几何形状，分别计算浮力、阻力和附加质量。

## 核心功能

- **`high_fidelity_sim.py`** — 主仿真模块，集成母船运动、波浪激励、钢丝绳非线性动力学
- **`convergence_analysis.py`** — 网格/步长收敛性验证与静态悬链线对比
- **`sensitivity_analysis.py`** — 拉丁超立方采样（LHS）参数敏感性分析
- **`scripts/visualization/`** — 论文图表生成脚本（12 张图）
- **`sea_current.ipynb`** — 海流流速剖面交互分析

## 安装与使用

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

## 注释说明

主仿真代码内含详细中文工程参数释义。更多使用说明请参阅 `docs/` 目录。
