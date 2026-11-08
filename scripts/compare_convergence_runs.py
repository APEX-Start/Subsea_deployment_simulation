# -*- coding: utf-8 -*-
"""对比两次网格收敛测试（修改核心代码前 / 后）的结果。

用法：
    python scripts/compare_convergence_runs.py \
        --old results/r2_stress_convergence \
        --new results/r2_stress_convergence_v2 \
        --out results/r2_stress_convergence_v2/figures

输出：
- comparison_summary.xlsx     每个工况、每个 N 的旧/新指标并列
- convergence_compare_3x2.png  旧 vs 新 的应力收敛误差对比
- convergence_compare_table.csv 纯文本表格
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

METRICS = [
    # (列名, 中文名, 单位)
    ("error_stress_metric", "应力指标误差(p95)", "%"),
    ("error_max_stress_value", "最大应力误差", "%"),
    ("error_top_stress_max_mpa", "顶端应力误差", "%"),
    ("max_stress_mpa", "最大应力", "MPa"),
    ("stress_95pct_mpa", "应力 sigma95", "MPa"),
    ("top_stress_max_mpa", "顶端峰值应力", "MPa"),
    ("error_deployment_time", "下放时间误差", "%"),
    ("error_horizontal_offset", "水平偏移误差", "%"),
]


def _load(run_dir: Path) -> pd.DataFrame:
    path = run_dir / "data" / "mesh_convergence_detail.xlsx"
    if not path.exists():
        raise FileNotFoundError(f"找不到收敛明细文件: {path}")
    return pd.read_excel(path)


def build_comparison(old_df: pd.DataFrame, new_df: pd.DataFrame) -> pd.DataFrame:
    keys = ["scenario_key", "scenario_name", "N"]
    merged = old_df.merge(new_df, on=keys, suffixes=("_old", "_new"), how="outer")

    rows: List[Dict] = []
    for _, r in merged.iterrows():
        row: Dict = {
            "scenario_key": r.get("scenario_key"),
            "scenario_name": r.get("scenario_name"),
            "N": int(r["N"]),
        }
        for col, cn, unit in METRICS:
            o = r.get(f"{col}_old", np.nan)
            n = r.get(f"{col}_new", np.nan)
            row[f"{cn}_旧({unit})"] = o
            row[f"{cn}_新({unit})"] = n
            if np.isfinite(o) and np.isfinite(n) and abs(o) > 1e-12:
                row[f"{cn}_变化(%)"] = (n - o) / abs(o) * 100.0
            else:
                row[f"{cn}_变化(%)"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["scenario_name", "N"]).reset_index(drop=True)


def plot_comparison(old_df: pd.DataFrame, new_df: pd.DataFrame, out_path: Path) -> None:
    """3x2：旧/新应力收敛误差 + 旧/新绝对应力值。"""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    scenarios = (
        old_df[["scenario_key", "scenario_name"]]
        .drop_duplicates()
        .sort_values("scenario_name")
        .reset_index(drop=True)
    )
    colors = ["#2ca02c", "#1f77b4", "#d62728"]
    markers = ["o", "^", "D"]

    panels = [
        ("error_stress_metric", "Stress metric error (sigma95): old vs new", "Relative error (%)", True),
        ("max_stress_mpa", "Maximum rope stress (= peak top-segment stress): old vs new", "Stress (MPa)", False),
        ("stress_95pct_mpa", "Stress sigma95: old vs new", "Stress (MPa)", False),
        ("error_horizontal_offset", "Horizontal offset error: old vs new", "Relative error (%)", True),
    ]

    for idx, (col, title, ylabel, is_error) in enumerate(panels):
        ax = axes[idx // 2, idx % 2]
        for s_i, (_, sc) in enumerate(scenarios.iterrows()):
            key = sc["scenario_key"]
            o = old_df[old_df["scenario_key"] == key].sort_values("N")
            n = new_df[new_df["scenario_key"] == key].sort_values("N")
            if o.empty or n.empty:
                continue
            if col in o.columns and col in n.columns:
                vals_o = o[col].to_numpy(dtype=float)
                vals_n = n[col].to_numpy(dtype=float)
                scale = 100.0 if is_error else 1.0
                ax.plot(
                    o["N"], vals_o * scale,
                    marker=markers[s_i], color=colors[s_i], linestyle="--",
                    linewidth=1.4, markersize=5, alpha=0.65,
                    label=f"{sc['scenario_name']} (old)",
                )
                ax.plot(
                    n["N"], vals_n * scale,
                    marker=markers[s_i], color=colors[s_i], linestyle="-",
                    linewidth=1.7, markersize=6,
                    label=f"{sc['scenario_name']} (new)",
                )
        ax.set_title(title)
        ax.set_xlabel("Number of rope segments N")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(loc="best", frameon=False, fontsize=9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved: {out_path}")


def print_table(comp: pd.DataFrame) -> None:
    for scen, grp in comp.groupby("scenario_name", sort=True):
        print("\n" + "=" * 100)
        print(f"工况: {scen}")
        print("=" * 100)
        header = (
            f"{'N':>4} | {'应力误差旧%':>12} {'应力误差新%':>12} | "
            f"{'最大应力旧':>11} {'最大应力新':>11} | "
            f"{'顶端应力旧':>11} {'顶端应力新':>11} | {'偏移误差旧%':>12} {'偏移误差新%':>12}"
        )
        print(header)
        print("-" * len(header))
        for _, r in grp.iterrows():
            print(
                f"{int(r['N']):>4} | "
                f"{r.get('应力指标误差(p95)_旧(%)', np.nan):>12.2f} "
                f"{r.get('应力指标误差(p95)_新(%)', np.nan):>12.2f} | "
                f"{r.get('最大应力_旧(MPa)', np.nan):>11.2f} "
                f"{r.get('最大应力_新(MPa)', np.nan):>11.2f} | "
                f"{r.get('顶端峰值应力_旧(MPa)', np.nan):>11.2f} "
                f"{r.get('顶端峰值应力_新(MPa)', np.nan):>11.2f} | "
                f"{r.get('水平偏移误差_旧(%)', np.nan):>12.3f} "
                f"{r.get('水平偏移误差_新(%)', np.nan):>12.3f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="对比两次网格收敛测试结果")
    parser.add_argument("--old", default="results/r2_stress_convergence", help="旧结果目录")
    parser.add_argument("--new", default="results/r2_stress_convergence_v2", help="新结果目录")
    parser.add_argument("--out", default=None, help="图片输出目录")
    args = parser.parse_args()

    old_dir = Path(args.old)
    new_dir = Path(args.new)
    out_dir = Path(args.out) if args.out else new_dir / "figures"
    data_dir = new_dir / "data"

    old_df = _load(old_dir)
    new_df = _load(new_dir)
    print(f"旧结果: {old_dir}  rows={len(old_df)}")
    print(f"新结果: {new_dir}  rows={len(new_df)}")

    comp = build_comparison(old_df, new_df)
    data_dir.mkdir(parents=True, exist_ok=True)
    comp.to_excel(data_dir / "convergence_comparison_summary.xlsx", index=False)
    comp.to_csv(
        data_dir / "convergence_comparison_summary.csv", index=False, encoding="utf-8-sig"
    )
    print(f"\n对比表: {data_dir / 'convergence_comparison_summary.xlsx'}")

    plot_comparison(old_df, new_df, out_dir / "convergence_compare_old_vs_new.png")
    print_table(comp)


if __name__ == "__main__":
    main()
