"""Run a three-level RAO amplitude sensitivity case with the EOM model.

Usage from the repository root:
    python scripts/rao_eom_sensitivity.py
"""
from __future__ import annotations

import hashlib
import json
import argparse
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from subsea_deployment_simulation.high_fidelity_sim_EOM import (  # noqa: E402
    DEFAULT_CONFIG,
    DynamicWireRopeSystem3D,
)
from convergence_analysis import extract_dynamic_metrics  # noqa: E402


OUT = ROOT / "results" / "r2_recomputed" / "rao_eom_sensitivity"
RAO_KEYS = ("heave_RAO", "roll_RAO", "pitch_RAO", "surge_RAO", "sway_RAO", "yaw_RAO")
METRICS = {
    "max_stress_mpa": "Maximum stress (MPa)",
    "stress_95pct_mpa": "95th percentile stress (MPa)",
    "deployment_time_s": "Deployment time (s)",
    "horizontal_offset_m": "Horizontal offset (m)",
    "pch_tilt_deg": "Mean PCH tilt (deg)",
}


def plot_results(frame: pd.DataFrame) -> None:
    labels = ["RAO × 0.8", "Baseline", "RAO × 1.2"]
    values = [
        float(frame.loc[frame.scenario == scenario, "max_stress_mpa"].iloc[0])
        for scenario in ("Low", "Baseline", "High")
    ]
    colors = ["#3478a8", "#668b55", "#d17a35"]
    fig, ax = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    bars = ax.bar(labels, values, color=colors, width=0.62)
    ax.axhline(220.0, color="#b23b35", linestyle="--", linewidth=1.5,
               label="Allowable stress (220 MPa)")
    ax.bar_label(bars, fmt="%.1f MPa", padding=4)
    ax.set_ylabel("Maximum rope stress (MPa)")
    ax.set_ylim(0, max(250.0, max(values) * 1.14))
    ax.set_title("RAO sensitivity at the representative deployment condition")
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.savefig(OUT / "rao_sensitivity.png", dpi=220)
    fig.savefig(OUT / "rao_sensitivity.svg")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true", help="Regenerate figures from the saved CSV")
    args = parser.parse_args()
    if args.plot_only:
        frame = pd.read_csv(OUT / "rao_sensitivity.csv")
        frame["stress_status_220_mpa"] = np.where(
            frame.max_stress_mpa < 220.0, "below_limit", "exceeds_limit"
        )
        frame.to_csv(OUT / "rao_sensitivity.csv", index=False)
        plot_results(frame)
        print(f"Saved plots to {OUT}", flush=True)
        return

    base = dict(DEFAULT_CONFIG)
    base.update(
        verbose=False,
        wave_period=9.0,
        wave_height=2.5,
        wave_amplitude=1.25,
        release_speed=0.6,
    )

    rows = []
    for label, factor in (("Low", 0.8), ("Baseline", 1.0), ("High", 1.2)):
        config = dict(base)
        config.update({key: base[key] * factor for key in RAO_KEYS})
        system = DynamicWireRopeSystem3D(config)
        t_end = system.release_duration * system.total_segments + max(
            100.0, float(system.config.get("extra_sim_time_after_target", 0.0))
        )
        start = time.perf_counter()
        solution = system.simulate_dynamic_release(t_end=t_end, dt_output=0.5)
        metrics = extract_dynamic_metrics(system, solution)
        row = {
            "scenario": label,
            "rao_scale": factor,
            "target_reached": system.target_reach_time is not None,
            "duration_s": float(solution.t[-1]),
            "runtime_s": time.perf_counter() - start,
            **{name: float(metrics[name]) for name in METRICS},
        }
        row["stress_status_220_mpa"] = (
            "below_limit" if row["max_stress_mpa"] < 220.0 else "exceeds_limit"
        )
        rows.append(row)
        print(
            f"{label}: success={row['target_reached']}, "
            f"peak_stress={row['max_stress_mpa']:.3f} MPa, "
            f"runtime={row['runtime_s']:.1f} s",
            flush=True,
        )

    frame = pd.DataFrame(rows)
    reference = frame.loc[frame.scenario == "Baseline"].iloc[0]
    for name in METRICS:
        frame[f"{name}_change_pct"] = (frame[name] - reference[name]) / reference[name] * 100.0
    frame.to_csv(OUT / "rao_sensitivity.csv", index=False)

    source_hash = hashlib.sha256(
        (ROOT / "src" / "subsea_deployment_simulation" / "high_fidelity_sim_EOM.py").read_bytes()
    ).hexdigest()
    metadata = {
        "model": "high_fidelity_sim_EOM.py",
        "source_sha256": source_hash,
        "conditions": {
            "total_depth_m": base["total_depth"],
            "segments": base["total_segments"],
            "wave_height_m": base["wave_height"],
            "wave_period_s": base["wave_period"],
            "release_speed_mps": base["release_speed"],
            "wave_direction_deg": base["wave_direction"],
            "output_interval_s": 0.5,
        },
        "baseline_rao": {key: base[key] for key in RAO_KEYS},
        "stress_allowable_mpa": 220.0,
        "scenarios": ["all six RAOs scaled together by 0.8, 1.0, and 1.2"],
    }
    (OUT / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    plot_results(frame)
    print(f"Saved results to {OUT}", flush=True)


if __name__ == "__main__":
    main()
