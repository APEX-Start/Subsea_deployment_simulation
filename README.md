# Subsea Deployment Simulation

[![English](https://img.shields.io/badge/English-0969da?style=for-the-badge)](./README.md) [![简体中文](https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-64748b?style=for-the-badge)](./README.zh-CN.md)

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

---

## Overview

The model simulates a vessel lowering a pressure control head (PCH) and tool string on a variable-length wire rope. It predicts deployment time, horizontal landing offset, top-end tension, and nominal axial stress.

- **Vessel motion:** Wave response amplitude operators (RAOs) determine the six-degree-of-freedom vessel motion that drives the suspension point.
- **Wire rope:** The top element grows as the winch pays out rope. New nodes are inserted to represent the increasing length.
- **Payload:** Each segment of the PCH and tool string has geometry-dependent buoyancy, drag, and added mass.

The simulation engine uses `scipy.integrate.solve_ivp` to solve the coupled nonlinear ODE system.

## Project Structure

```
Subsea_deployment_simulation/
├── README.md
├── README.zh-CN.md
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

## Installation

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

## Quick Start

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

## Configuration

All default simulation parameters are in `src/subsea_deployment_simulation/high_fidelity_sim.py` as the `DEFAULT_CONFIG` dictionary. Key parameters include:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `N` | 2 | Number of wire rope segments |
| `L` | 100 m | Wire rope length |
| `d` | 0.032 m | Wire rope diameter |
| `m_b` | 500 kg | Payload mass |
| `total_water_depth` | 1500 m | Water depth |
| `release_speed` | 0.6 m/s | Lowering speed |
