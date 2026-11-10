"""Run EOM RAO scale cases for the standard Tw=11 s deployment condition."""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from subsea_deployment_simulation.high_fidelity_sim_EOM import (  # noqa: E402
    DEFAULT_CONFIG,
    DynamicWireRopeSystem3D,
)

PLOT_PATH = ROOT / "scripts" / "visualization" / "plot_09_wire_rope_stress_time_history.py"
RAO_KEYS = ("heave_RAO", "roll_RAO", "pitch_RAO", "surge_RAO", "sway_RAO", "yaw_RAO")


def load_plot_module():
    spec = importlib.util.spec_from_file_location("fig09_rao_sweep", PLOT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def summarize_payload(payload_path: Path, summary: dict, scale: float, plot_module) -> dict:
    with np.load(payload_path, allow_pickle=True) as payload:
        times = np.asarray(payload["times"], dtype=float)
        values = np.asarray(payload["filtered_max_stress"], dtype=float) / 1e6
        sampled_t, sampled_values = plot_module.sparsify_for_plot(
            times, values, max_points=plot_module.MAX_PLOT_POINTS
        )
        return {
            "rao_scale": scale,
            "target_reached": bool(summary["target_reached"]),
            "filtered_max_stress_full_mpa": float(np.max(values)),
            "filtered_stress_p95_full_mpa": float(np.percentile(values, 95)),
            "filtered_max_stress_fig09_mpa": float(np.max(sampled_values)),
            "filtered_stress_p95_fig09_mpa": float(np.percentile(sampled_values, 95)),
            "stress_peak_time_s": float(times[int(np.argmax(values))]),
            "deployment_time_s": float(summary["target_reach_time"]),
            "simulation_end_time_s": float(summary["total_simulation_time"]),
            "final_instantaneous_offset_m": float(summary["final_horizontal_offset"]),
            "final_mean_offset_m": float(summary["avg_horizontal_offset"]),
            "mean_pch_tilt_deg": float(summary["avg_pch_tilt_deg"]),
            "sample_count_full": int(len(values)),
            "sample_count_fig09": int(len(sampled_values)),
        }


def save_case_plot(payload_path: Path, output_path: Path, plot_module) -> None:
    plot_module.load_payload = lambda: np.load(payload_path, allow_pickle=True)
    plot_module._resolve_output_dir = lambda: output_path
    plot_module.main()
    plt.close("all")


def main() -> None:
    previous_run = Path(
        (ROOT / "results" / "reruns" / "latest_standard_T11.txt")
        .read_text(encoding="utf-8-sig")
        .strip()
    )
    baseline_payload = previous_run / "visualization_payload.npz"
    baseline_summary = json.loads((previous_run / "deployment_summary.json").read_text(encoding="utf-8"))
    if not baseline_payload.exists() or not baseline_summary.get("target_reached"):
        raise RuntimeError("The completed Tw=11 s baseline run was not found.")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = ROOT / "results" / "reruns" / f"rao_scale_T11_{stamp}"
    output_root.mkdir(parents=True, exist_ok=False)
    plot_module = load_plot_module()
    config = dict(DEFAULT_CONFIG)
    config.update(verbose=False, wave_period=11.0, wave_height=1.0, wave_amplitude=0.5, release_speed=0.6)

    cases = [(1.0, baseline_payload, baseline_summary, previous_run)]
    for scale in (0.6, 0.8, 1.2, 1.4):
        case_dir = output_root / f"rao_x{scale:.1f}"
        case_dir.mkdir()
        case_config = dict(config)
        case_config.update({key: config[key] * scale for key in RAO_KEYS})
        system = DynamicWireRopeSystem3D(case_config)
        t_end = system.release_duration * system.total_segments + max(
            100.0, float(system.config.get("extra_sim_time_after_target", 0.0))
        )
        started = time.perf_counter()
        log_path = case_dir / "simulation.log"
        with log_path.open("w", encoding="utf-8") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            solution = system.simulate_dynamic_release(t_end=t_end, dt_output=0.2)
            summary = system.print_deployment_summary(solution)
            payload_path = case_dir / "visualization_payload.npz"
            system.export_visualization_payload(str(payload_path), solution)
        summary["runtime_s"] = time.perf_counter() - started
        (case_dir / "deployment_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)),
            encoding="utf-8",
        )
        cases.append((scale, payload_path, summary, case_dir))
        print(
            f"RAO x{scale:.1f}: target={summary['target_reached']}, "
            f"deployment={summary['target_reach_time']:.2f}s, "
            f"peak_filtered={summary['max_stress_MPa_filtered']:.2f}MPa, "
            f"runtime={summary['runtime_s']:.1f}s",
            flush=True,
        )

    records = []
    for scale, payload_path, summary, case_dir in cases:
        row = summarize_payload(payload_path, summary, scale, plot_module)
        row["scenario"] = "Baseline RAO" if scale == 1.0 else f"RAO x{scale:.1f}"
        row["source_run"] = str(case_dir)
        records.append(row)
        if scale != 1.0:
            plot_dir = case_dir / "figures"
            plot_dir.mkdir()
            save_case_plot(payload_path, plot_dir, plot_module)

    frame = pd.DataFrame(records).sort_values("rao_scale")
    frame.to_csv(output_root / "rao_scale_summary.csv", index=False)
    source_hash = hashlib.sha256((ROOT / "src" / "subsea_deployment_simulation" / "high_fidelity_sim_EOM.py").read_bytes()).hexdigest()
    metadata = {
        "model": "src/subsea_deployment_simulation/high_fidelity_sim_EOM.py",
        "source_sha256": source_hash,
        "standard_conditions": {
            "total_depth_m": config["total_depth"], "segments": config["total_segments"],
            "wave_height_m": config["wave_height"], "wave_period_s": config["wave_period"],
            "release_speed_mps": config["release_speed"], "wave_direction_deg": config["wave_direction"],
            "dt_output_s": 0.2,
        },
        "rao_baseline": {key: config[key] for key in RAO_KEYS},
        "baseline_reused_from": str(previous_run),
        "plot_downsampling_max_points": plot_module.MAX_PLOT_POINTS,
    }
    (output_root / "run_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    x = np.arange(len(frame))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.7), constrained_layout=True)
    for ax, full_metric, fig_metric, title, ylabel in (
        (axes[0], "filtered_max_stress_full_mpa", "filtered_max_stress_fig09_mpa", "Filtered maximum stress", "Stress (MPa)"),
        (axes[1], "filtered_stress_p95_full_mpa", "filtered_stress_p95_fig09_mpa", "Filtered 95th percentile stress", "Stress (MPa)"),
    ):
        a = frame[full_metric].to_numpy()
        b = frame[fig_metric].to_numpy()
        ax.bar(x - width / 2, a, width, color="#3478a8", label="Full saved history")
        ax.bar(x + width / 2, b, width, color="#d17a35", label="400-point Fig. 09 series")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, [f"{v:.1f}" for v in frame.rao_scale])
        ax.set_xlabel("RAO scale")
        ax.grid(axis="y", color="#dddddd", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("RAO sensitivity at the standard Tw = 11 s condition")
    fig.savefig(output_root / "rao_scale_comparison.png", dpi=220)
    fig.savefig(output_root / "rao_scale_comparison.svg")
    plt.close(fig)
    print(f"Saved five-case summary to {output_root}", flush=True)
    print(frame[["scenario", "filtered_max_stress_full_mpa", "filtered_stress_p95_full_mpa", "filtered_max_stress_fig09_mpa", "filtered_stress_p95_fig09_mpa", "deployment_time_s", "final_instantaneous_offset_m", "final_mean_offset_m"]].to_string(index=False))


if __name__ == "__main__":
    main()
