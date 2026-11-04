"""Run the heave-only Case B and export endpoint tension and payload trajectory."""

from __future__ import annotations

import csv
import argparse
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt

def find_repo_root() -> Path:
    script_path = Path(globals().get("__file__", Path.cwd())).resolve()
    starts = [script_path.parent, Path.cwd()]
    candidates = []
    for start in starts:
        candidates.extend([start, *start.parents])
        candidates.extend(start / child for child in (
            "Subsea_deployment_simulation",
            "R2/Subsea_deployment_simulation",
        ))
    for candidate in dict.fromkeys(candidates):
        if (candidate / "src" / "subsea_deployment_simulation" / "high_fidelity_sim.py").is_file():
            return candidate
    raise RuntimeError(
        "Could not locate src/subsea_deployment_simulation. Run the script from the "
        "R2 folder or the Subsea_deployment_simulation repository."
    )


ROOT = find_repo_root()
sys.path.insert(0, str(ROOT / "src"))

_simulation_module = importlib.import_module(
    "subsea_deployment_simulation.high_fidelity_sim"
)
_simulation_module = importlib.reload(_simulation_module)
DEFAULT_CONFIG = _simulation_module.DEFAULT_CONFIG
DynamicWireRopeSystem3D = _simulation_module.DynamicWireRopeSystem3D
ORCAFLEX_TENSION_FILE = Path(r"D:\Desktop\钢丝绳顶端张力时变3.xlsx")
ORCAFLEX_PAYLOAD_FILE = ROOT.parent / "Orcaflex结果" / "重物位置时变2.xlsx"


def main() -> None:
    # Jupyter adds ``--f=<kernel.json>`` to sys.argv; without this setting,
    # argparse treats ``--f`` as an abbreviation of ``--fast-orcaflex``.
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--plots-only", action="store_true",
                        help="Regenerate figures from the saved simulation results without rerunning")
    parser.add_argument("--orig-eom", action="store_true",
                        help="Disable the variable-mass momentum-flux term for the original-EOM comparison")
    parser.add_argument("--orcaflex-numerics", action="store_true",
                        help="Use the exact OrcaFlex 0.01 s integration max step and 0.1 s output interval")
    parser.add_argument("--fast-orcaflex", action="store_true",
                        help="Use 0.1 s integration max step and output interval for a faster comparison run")
    parser.add_argument("--match-orcaflex-damping", action="store_true",
                        help="Disable Python structural damping to match the shown OrcaFlex line type")
    parser.add_argument("--segments", type=int, default=30,
                        help="Number of rope elements; increase for mesh-convergence checks")
    args, _unknown_args = parser.parse_known_args()
    if args.orcaflex_numerics and args.fast_orcaflex:
        parser.error("Choose either --orcaflex-numerics or --fast-orcaflex")
    if args.segments < 2:
        parser.error("--segments must be at least 2")

    result_name = "orcaflex_case_b_heave_only"
    if args.orig_eom:
        result_name += "_orig"
    if args.orcaflex_numerics:
        result_name += "_ofx_numerics"
    if args.fast_orcaflex:
        result_name += "_fast_ofx"
    if args.match_orcaflex_damping:
        result_name += "_ofx_damping"
    output_dir = ROOT / "results" / result_name
    if args.plots_only:
        regenerate_plots(output_dir)
        return

    config = DEFAULT_CONFIG.copy()
    config.update({
        "verbose": True,
        "wave_height": 1.8,
        "wave_amplitude": 0.9,
        "wave_period": 11.0,
        "wave_direction": 0.0,
        "vessel_speed": 0.0,
        "vessel_rao_enabled": True,
        "wave_compensation_enabled": True,
        "heave_RAO": 0.45,
        "heave_ratio": 0.35,
        "surge_RAO": 0.0,
        "sway_RAO": 0.0,
        "roll_RAO": 0.0,
        "pitch_RAO": 0.0,
        "yaw_RAO": 0.0,
        "winch_offset": [0.0, 0.0, 0.0],
        "total_depth": 1500.0,
        "total_segments": args.segments,
        "release_speed": 0.6,
        "growth_initial_length": 10.0,
        "conservative_node_remap_enabled": True,
        "active_tension_control_enabled": False,
        "extra_sim_time_after_target": 0.0,
        "rope_mass_flux_enabled": not args.orig_eom,
        "initial_static_equilibrium_enabled": True,
    })
    if args.orcaflex_numerics:
        config["solver_max_step"] = 0.01
    elif args.fast_orcaflex:
        config["solver_max_step"] = 0.1
    else:
        config["solver_max_step"] = 0.1
    if args.match_orcaflex_damping:
        config.update({
            "xi_axial": 0.0,
            "xi_transverse": 0.0,
            "rayleigh_alpha_M": 0.0,
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    system = DynamicWireRopeSystem3D(config)
    dt_output = 0.1
    solution = system.simulate_dynamic_release(t_end=2408.0, dt_output=dt_output)

    times = np.asarray(solution.t, dtype=float)
    node_counts = np.asarray(solution.N_of_t, dtype=int)
    total_tension_history = np.asarray(system._hist_top_tension, dtype=float).copy()
    if len(total_tension_history) != len(times):
        raise RuntimeError("Cached integration-time top tension is not aligned with solution times")
    max_nodes = int(np.max(node_counts))
    release_times = np.asarray(system.release_data["times"], dtype=float)

    rows = []
    for i, (time_s, node_count) in enumerate(zip(times, node_counts)):
        positions = solution.y[: 3 * node_count, i].reshape(node_count, 3).copy()
        positions[0] = system.top_position_abs(float(time_s))
        velocities = solution.y[
            3 * max_nodes : 3 * max_nodes + 3 * node_count, i
        ].reshape(node_count, 3).copy()
        velocities[0] = system.top_velocity_abs(float(time_s))
        # At a release timestamp, the saved state is the final state of the
        # previous mesh block; the new block's first state is intentionally
        # omitted when blocks are concatenated. Keep the boundary sample on
        # the previous payout stage (except at the initial t=0 state).
        if float(time_s) <= float(times[0]) + 1e-8:
            eligible_starts = release_times[release_times <= float(time_s) + 1e-8]
        else:
            eligible_starts = release_times[release_times < float(time_s) - 1e-8]
        growth_start = float(eligible_starts[-1]) if len(eligible_starts) else 0.0
        elapsed_growth = max(float(time_s) - growth_start, 0.0)
        growth_fraction = min(elapsed_growth / system.release_duration, 1.0)
        target_time = system.target_reach_time
        is_growing = (
            (target_time is None or float(time_s) <= float(target_time) + 1e-8)
            and elapsed_growth < system.release_duration - 1e-8
        )
        if not is_growing and target_time is not None:
            elapsed_to_stop = max(float(target_time) - growth_start, 0.0)
            growth_fraction = min(elapsed_to_stop / system.release_duration, 1.0)
        top_rest_length = (
            system.growth_initial_length
            + growth_fraction * (system.growth_target_length - system.growth_initial_length)
        )
        _, damping, _ = system._compute_axial_tension_components(
            positions, velocities, float(time_s),
            elastic_override=[0.0],
            top_rest_length_override=top_rest_length,
            top_is_growing_override=is_growing,
        )
        total = np.asarray([float(total_tension_history[i])])
        elastic = np.maximum(total - damping, 0.0)
        payload_xyz = system.compute_payload_reference_point(positions)
        top_xyz = positions[0]
        offset_x = float(payload_xyz[0] - top_xyz[0])
        offset_y = float(payload_xyz[1] - top_xyz[1])
        rows.append({
            "time_s": float(time_s),
            "top_end_tension_kN": float(total[0] / 1000.0),
            "top_end_tension_filtered_kN": np.nan,
            "top_end_elastic_tension_kN": float(elastic[0] / 1000.0),
            "top_end_elastic_tension_filtered_kN": np.nan,
            "top_end_axial_damping_kN": float(damping[0] / 1000.0),
            "top_end_nominal_axial_stress_MPa": float(total[0] / system.A / 1e6),
            "top_end_nominal_axial_stress_filtered_MPa": np.nan,
            "top_end_elastic_stress_MPa": float(elastic[0] / system.A / 1e6),
            "top_end_elastic_stress_filtered_MPa": np.nan,
            "payload_x_m": float(payload_xyz[0]),
            "payload_y_m": float(payload_xyz[1]),
            "payload_z_m": float(payload_xyz[2]),
            "depth_below_surface_m": float(-payload_xyz[2]),
            "offset_x_from_top_m": offset_x,
            "offset_y_from_top_m": offset_y,
            "horizontal_offset_m": float(np.hypot(offset_x, offset_y)),
        })

    raw_tension = np.asarray([row["top_end_tension_kN"] for row in rows])
    raw_elastic = np.asarray([row["top_end_elastic_tension_kN"] for row in rows])
    payout_period = system.release_duration
    wet_line_weight_kN_m = (
        (config["rho_c"] - config["rho_w"]) * system.A * config["g"] / 1000.0
    )
    filtered_tension = orcaflex_comparison_series(
        times, raw_tension, config["wave_period"], release_times,
        payout_period, config["release_speed"] * wet_line_weight_kN_m,
    )
    filtered_elastic = orcaflex_comparison_series(
        times, raw_elastic, config["wave_period"], release_times,
        payout_period, config["release_speed"] * wet_line_weight_kN_m,
    )
    for row, total_smooth, elastic_smooth in zip(rows, filtered_tension, filtered_elastic):
        row["top_end_tension_filtered_kN"] = float(total_smooth)
        row["top_end_elastic_tension_filtered_kN"] = float(elastic_smooth)
        row["top_end_nominal_axial_stress_filtered_MPa"] = float(total_smooth * 1000.0 / system.A / 1e6)
        row["top_end_elastic_stress_filtered_MPa"] = float(elastic_smooth * 1000.0 / system.A / 1e6)

    csv_path = output_dir / "endpoint_tension_and_payload_trajectory.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "case": "Case B, heave-only vessel motion, original EOM" if args.orig_eom else "Case B, heave-only vessel motion",
        "settings": {
            "wave_height_m": config["wave_height"],
            "wave_period_s": config["wave_period"],
            "current_profile": {
                "u_background_m_s": config["current_u_background"],
                "u_surface_excess_m_s": config["current_u_surface_excess"],
                "v_background_m_s": config["current_v_background"],
                "v_surface_excess_m_s": config["current_v_surface_excess"],
                "decay_depth_m": config["current_decay_depth"],
            },
            "heave_amplitude_m": config["wave_amplitude"] * config["heave_RAO"] * config["heave_ratio"],
            "heave_period_s": config["wave_period"],
            "payout_speed_m_s": config["release_speed"],
            "segments": config["total_segments"],
            "segment_length_m": system.segment_length,
            "segment_payout_interval_s": system.release_duration,
            "line_total_length_m": config["total_depth"],
            "initial_static_top_tension_kN": getattr(system, "initial_static_top_tension_n", None) / 1000.0,
            "initial_static_residual_N": getattr(system, "initial_static_residual_n", None),
            "actual_payout_speed_m_s": (
                system.growth_target_length - system.growth_initial_length
            ) / system.release_duration,
            "effective_EA_kN": system.config["E"] * system.A / 1000.0,
            "orcaflex_reference_EA_kN": 84.45e3,
            "orcaflex_to_python_EA_ratio": 84.45e3 / (system.config["E"] * system.A / 1000.0),
            "rope_mass_flux_enabled": config.get("rope_mass_flux_enabled"),
            "conservative_node_remap_enabled": config.get("conservative_node_remap_enabled"),
            "growth_initial_length_m": system.growth_initial_length,
            "growth_rate_ramp_s": config.get("growth_rate_ramp_s", 0.0),
            "initial_dynamic_settle_periods": config.get("initial_dynamic_settle_periods", 0.0),
            "solver_max_step_s": system._get_solver_settings()["primary_max_step"],
            "output_interval_s": dt_output,
            "axial_damping_ratio": config.get("xi_axial"),
            "transverse_damping_ratio": config.get("xi_transverse"),
            "rayleigh_mass_damping": config.get("rayleigh_alpha_M"),
        },
        "simulation_end_s": float(times[-1]),
        "deployment_time_s": None if system.target_reach_time is None else float(system.target_reach_time),
        "tension_definition": "elastic axial force plus axial dashpot force, clipped at zero",
        "endpoint_tension_max_kN": float(max(row["top_end_tension_kN"] for row in rows)),
        "endpoint_tension_filtered_max_kN": float(np.max(filtered_tension)),
        "endpoint_tension_filter": "continuous wet-weight trend plus wave-band residual; display/comparison only",
        "continuous_wet_weight_slope_kN_s": float(config["release_speed"] * wet_line_weight_kN_m),
        "endpoint_tension_mean_kN": float(np.mean([row["top_end_tension_kN"] for row in rows])),
        "endpoint_elastic_tension_max_kN": float(
            max(row["top_end_elastic_tension_kN"] for row in rows)
        ),
        "endpoint_axial_damping_min_kN": float(min(row["top_end_axial_damping_kN"] for row in rows)),
        "endpoint_axial_damping_max_kN": float(max(row["top_end_axial_damping_kN"] for row in rows)),
        "top_end_nominal_axial_stress_max_MPa": float(
            max(row["top_end_nominal_axial_stress_MPa"] for row in rows)
        ),
        "final_payload_xyz_m": [
            rows[-1]["payload_x_m"], rows[-1]["payload_y_m"], rows[-1]["payload_z_m"]
        ],
        "final_horizontal_offset_m": rows[-1]["horizontal_offset_m"],
        "max_horizontal_offset_m": max(row["horizontal_offset_m"] for row in rows),
        "data_csv": csv_path.name,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    final_positions = solution.y[: 3 * node_counts[-1], -1].reshape(node_counts[-1], 3)
    create_plots(times, rows, final_positions, output_dir)
    print(f"Visualization completed: {output_dir}")

    system.export_data_to_excel(str(output_dir / "simulation_data.xlsx"), solution)
    system.export_visualization_payload(str(output_dir / "visualization_payload.npz"), solution)
    print(f"Endpoint tension and payload trajectory: {csv_path}")
    print(f"Plots: {output_dir / 'top_end_tension.png'}, {output_dir / 'top_end_nominal_stress.png'}, {output_dir / 'terminal_offset_vs_depth.png'}, {output_dir / 'final_rope_configuration.png'}")
    print(f"Summary: {summary_path}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    show_plots(output_dir)


def create_plots(times, rows, final_positions, output_dir):
    """Write offset-versus-depth and final rope-shape figures."""
    depths = np.asarray([row["depth_below_surface_m"] for row in rows])
    offsets = np.asarray([row["horizontal_offset_m"] for row in rows])
    tension = np.asarray([row["top_end_tension_kN"] for row in rows])
    filtered_tension = np.asarray([
        row.get("top_end_tension_filtered_kN", np.nan) for row in rows
    ], dtype=float)
    elastic_tension = np.asarray([
        row.get("top_end_elastic_tension_kN", row["top_end_tension_kN"])
        for row in rows
    ])
    filtered_elastic_tension = np.asarray([
        row.get("top_end_elastic_tension_filtered_kN", np.nan) for row in rows
    ], dtype=float)
    stress = np.asarray([
        row.get("top_end_nominal_axial_stress_MPa", np.nan) for row in rows
    ], dtype=float)
    elastic_stress = np.asarray([
        row.get("top_end_elastic_stress_MPa", np.nan) for row in rows
    ], dtype=float)
    filtered_stress = np.asarray([
        row.get("top_end_nominal_axial_stress_filtered_MPa", np.nan) for row in rows
    ], dtype=float)
    filtered_elastic_stress = np.asarray([
        row.get("top_end_elastic_stress_filtered_MPa", np.nan) for row in rows
    ], dtype=float)
    if not np.all(np.isfinite(filtered_tension)):
        filtered_tension = engineering_filter_series(times, tension, DEFAULT_CONFIG["wave_period"])
    if not np.all(np.isfinite(filtered_elastic_tension)):
        filtered_elastic_tension = engineering_filter_series(times, elastic_tension, DEFAULT_CONFIG["wave_period"])
    if not np.all(np.isfinite(filtered_stress)):
        filtered_stress = engineering_filter_series(times, stress, DEFAULT_CONFIG["wave_period"])
    if not np.all(np.isfinite(filtered_elastic_stress)):
        filtered_elastic_stress = engineering_filter_series(times, elastic_stress, DEFAULT_CONFIG["wave_period"])
    if not np.all(np.isfinite(stress)):
        effective_area = np.pi * (DEFAULT_CONFIG["d"] / 2.0) ** 2
        stress = tension * 1000.0 / effective_area / 1e6
    if not np.all(np.isfinite(elastic_stress)):
        effective_area = np.pi * (DEFAULT_CONFIG["d"] / 2.0) ** 2
        elastic_stress = elastic_tension * 1000.0 / effective_area / 1e6

    orcaflex_time, orcaflex_tension = load_orcaflex_tension()

    fig = plt.figure(figsize=(11.5, 8.2), constrained_layout=True)
    grid = fig.add_gridspec(2, 3, height_ratios=(2.15, 1.0))
    ax = fig.add_subplot(grid[0, :])
    ax.plot(times, tension, color="#176b87", linewidth=1.15, alpha=1.0,
            label="Instantaneous tension (elastic + damping)")
    ax.plot(times, filtered_tension, color="#8bb8c5", linewidth=0.9, alpha=0.3,
            label="Continuous wet-weight + wave response")
    ax.plot(times, filtered_elastic_tension, color="#bd3b32", linewidth=0.8,
            alpha=0.3, label="Filtered elastic-only tension")
    if orcaflex_time is not None:
        ax.plot(orcaflex_time, orcaflex_tension, color="#d55e00", linewidth=1.0,
                alpha=0.9, label="OrcaFlex effective tension")
    ax.set(xlabel="Time (s)", ylabel="Top-end tension (kN)",
           title="Case B: top-end tension comparison")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", ncol=3, fontsize=8)

    if orcaflex_time is not None:
        common_end = min(float(times[-1]), float(orcaflex_time[-1]))
        windows = [
            ("Initial", 0.0, min(80.0, common_end)),
            ("Middle", max(0.0, common_end / 2.0 - 40.0), min(common_end, common_end / 2.0 + 40.0)),
            ("Final", max(0.0, common_end - 80.0), common_end),
        ]
        window_axes = [fig.add_subplot(grid[1, i]) for i in range(3)]
        model_mask = times <= common_end
        compare_time = times[model_mask]
        compare_model = tension[model_mask]
        compare_orcaflex = np.interp(compare_time, orcaflex_time, orcaflex_tension)
        metric_ranges = [("Overall", 0.0, common_end), *windows]
        metric_rows = []
        metric_text = []
        for label, start, end in metric_ranges:
            mask = (compare_time >= start) & (compare_time <= end)
            delta = compare_model[mask] - compare_orcaflex[mask]
            reference = compare_orcaflex[mask]
            if delta.size == 0:
                continue
            rmse = float(np.sqrt(np.mean(delta ** 2)))
            nrmse = float(100.0 * rmse / np.ptp(reference)) if np.ptp(reference) > 0 else np.nan
            mae = float(np.mean(np.abs(delta)))
            bias = float(np.mean(delta))
            metric_rows.append({
                "period": label, "start_s": start, "end_s": end,
                "n_samples": int(delta.size), "RMSE_kN": rmse,
                "NRMSE_range_percent": nrmse, "MAE_kN": mae,
                "bias_model_minus_orcaflex_kN": bias,
            })
            if label == "Overall":
                metric_text.append(f"Overall: RMSE {rmse:.2f} kN; NRMSE {nrmse:.1f}% (range-normalized)")
            else:
                metric_text.append(f"{label}: {rmse:.2f} kN / {nrmse:.1f}%")

        for index, ((label, start, end), zoom_ax) in enumerate(zip(windows, window_axes)):
            ax.axvspan(start, end, color="#56B4E9", alpha=0.12, linewidth=0)
            zoom_ax.plot(times, tension, color="#176b87", linewidth=1.05, alpha=1.0,
                         label="Instantaneous tension")
            zoom_ax.plot(times, filtered_tension, color="#8bb8c5", linewidth=0.8,
                         alpha=0.3, label="Continuous wet-weight")
            zoom_ax.plot(orcaflex_time, orcaflex_tension, color="#d55e00", linewidth=1.1,
                         alpha=1.0,
                         label="OrcaFlex")
            zoom_ax.set_xlim(start, end)
            visible = (compare_time >= start) & (compare_time <= end)
            low = min(float(compare_model[visible].min()), float(compare_orcaflex[visible].min()))
            high = max(float(compare_model[visible].max()), float(compare_orcaflex[visible].max()))
            pad = max((high - low) * 0.12, 0.5)
            zoom_ax.set_ylim(low - pad, high + pad)
            zoom_ax.set_title(label, fontsize=9)
            zoom_ax.set_xlabel("Time (s)", fontsize=8)
            if index == 0:
                zoom_ax.set_ylabel("Tension (kN)", fontsize=8)
                zoom_ax.legend(frameon=False, fontsize=7, loc="best")
            zoom_ax.tick_params(labelsize=7)
            zoom_ax.grid(True, alpha=0.25)
        ax.text(0.99, 0.03, "\n".join(metric_text), transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8,
                bbox={"facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.9, "pad": 4})
        pd.DataFrame(metric_rows).to_csv(
            output_dir / "top_end_tension_metrics.csv", index=False, float_format="%.6g"
        )
    else:
        for i in range(3):
            fig.add_subplot(grid[1, i]).set_axis_off()
    fig.savefig(output_dir / "top_end_tension.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    ax.plot(times, tension, color="#176b87", linewidth=1.15, alpha=1.0,
            label="Instantaneous tension (elastic + damping)")
    ax.plot(times, elastic_tension, color="#f0aaa3", linewidth=0.65, alpha=0.35,
            label="Instantaneous elastic tension")
    ax.plot(times, filtered_tension, color="#8bb8c5", linewidth=0.9, alpha=0.4,
            label="Continuous wet-weight trend + wave response")
    if orcaflex_time is not None:
        ax.plot(orcaflex_time, orcaflex_tension, color="#f2b98f", linewidth=0.8,
                alpha=0.4, label="OrcaFlex effective tension")
    ax.set(xlabel="Time (s)", ylabel="Top-end tension (kN)",
           title="Case B: instantaneous and OrcaFlex top-end tension")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.savefig(output_dir / "top_end_tension_raw.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    ax.plot(times, filtered_stress, color="#176b87", linewidth=1.15,
            label="Filtered nominal axial stress")
    ax.plot(times, filtered_elastic_stress, color="#bd3b32", linewidth=0.9,
            alpha=0.9, label="Filtered elastic-only stress")
    ax.set(xlabel="Time (s)", ylabel="Top-end nominal axial stress (MPa)",
           title="Case B: top-end nominal axial stress")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.savefig(output_dir / "top_end_nominal_stress.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    ax.plot(times, stress, color="#176b87", linewidth=0.55, alpha=0.35,
            label="Instantaneous nominal stress (elastic + damping)")
    ax.plot(times, elastic_stress, color="#bd3b32", linewidth=0.55, alpha=0.28,
            label="Instantaneous elastic stress")
    ax.plot(times, filtered_stress, color="#176b87", linewidth=1.25,
            label="Continuous wet-weight trend + wave response")
    ax.set(xlabel="Time (s)", ylabel="Top-end nominal axial stress (MPa)",
           title="Case B: instantaneous and OrcaFlex-comparable top-end stress")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.savefig(output_dir / "top_end_nominal_stress_raw.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 5.2), constrained_layout=True)
    ax.plot(offsets, depths, color="#176b87", linewidth=1.3,
            label="Proposed model: offset from top end")
    orcaflex_depth, orcaflex_offset = load_orcaflex_payload_position()
    if orcaflex_depth is not None:
        ax.plot(orcaflex_offset, orcaflex_depth, color="#d55e00", linewidth=1.1,
                alpha=0.9, label="OrcaFlex payload displacement from initial position")
    ax.scatter(offsets[0], depths[0], color="#16834a", s=32, zorder=3, label="Start")
    ax.scatter(offsets[-1], depths[-1], color="#bd3b32", marker="s", s=32,
               zorder=3, label="Final")
    ax.set(xlabel="Horizontal offset / displacement (m)",
           ylabel="Terminal depth below surface (m)",
           title="Payload offset versus deployment depth")
    ax.invert_yaxis()
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.savefig(output_dir / "terminal_offset_vs_depth.png", dpi=200)

    fig, ax = plt.subplots(figsize=(7.2, 6.0), constrained_layout=True)
    horizontal_from_top = np.hypot(
        final_positions[:, 0] - final_positions[0, 0],
        final_positions[:, 1] - final_positions[0, 1],
    )
    ax.plot(horizontal_from_top, -final_positions[:, 2], "o-",
            color="#176b87", linewidth=1.5, markersize=3.5)
    ax.scatter(horizontal_from_top[0], -final_positions[0, 2], color="#16834a",
               s=45, zorder=3, label="Vessel end")
    ax.scatter(horizontal_from_top[-1], -final_positions[-1, 2], color="#bd3b32",
               marker="s", s=45, zorder=3, label="Terminal payload")
    ax.set(xlabel="Horizontal distance from vessel end (m)", ylabel="Depth below surface (m)",
           title="Final wire-rope configuration")
    ax.invert_yaxis()
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.savefig(output_dir / "final_rope_configuration.png", dpi=200)


def load_orcaflex_tension():
    """Load OrcaFlex Time/Effective tension data for comparison plots."""
    if not ORCAFLEX_TENSION_FILE.exists():
        return None, None

    raw = pd.read_excel(ORCAFLEX_TENSION_FILE, sheet_name=0, header=None)
    header_rows = raw.index[
        raw.iloc[:, 0].astype(str).str.strip().eq("Time")
    ]
    if len(header_rows) != 1:
        raise ValueError(
            f"Could not identify the OrcaFlex data header row in {ORCAFLEX_TENSION_FILE}"
        )
    data = raw.iloc[int(header_rows[0]) + 1:, :2].copy()
    data.columns = ["time_s", "tension_kN"]
    data = data.apply(pd.to_numeric, errors="coerce").dropna()
    if data.empty:
        raise ValueError(f"No numeric OrcaFlex tension data found in {ORCAFLEX_TENSION_FILE}")
    return data["time_s"].to_numpy(), data["tension_kN"].to_numpy()


def load_orcaflex_payload_position():
    """Load OrcaFlex payload position and derive horizontal displacement."""
    if not ORCAFLEX_PAYLOAD_FILE.exists():
        return None, None

    raw = pd.read_excel(ORCAFLEX_PAYLOAD_FILE, sheet_name=0, header=None)
    header_rows = raw.index[
        raw.iloc[:, 0].astype(str).str.strip().eq("Time")
    ]
    if len(header_rows) != 1:
        raise ValueError(
            f"Could not identify the OrcaFlex payload header row in {ORCAFLEX_PAYLOAD_FILE}"
        )
    data = raw.iloc[int(header_rows[0]) + 1:, :4].copy()
    data.columns = ["time_s", "x_m", "y_m", "z_m"]
    data = data.apply(pd.to_numeric, errors="coerce").dropna()
    if data.empty:
        raise ValueError(f"No numeric OrcaFlex payload data found in {ORCAFLEX_PAYLOAD_FILE}")
    offset = np.hypot(
        data["x_m"].to_numpy() - data["x_m"].iloc[0],
        data["y_m"].to_numpy() - data["y_m"].iloc[0],
    )
    return -data["z_m"].to_numpy(), offset


def show_plots(output_dir):
    """Display saved figures in GUI runs and VS Code's Interactive Window."""
    if "ipykernel" in sys.modules:
        from IPython.display import Image, display
        display(Image(filename=str(output_dir / "top_end_tension.png")))
        display(Image(filename=str(output_dir / "top_end_nominal_stress.png")))
        display(Image(filename=str(output_dir / "terminal_offset_vs_depth.png")))
        display(Image(filename=str(output_dir / "final_rope_configuration.png")))
    elif "agg" not in matplotlib.get_backend().lower():
        plt.show()


def engineering_filter_series(times, values, wave_period_s):
    """Suppress short numerical spikes while retaining wave-scale response."""
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    if values.size < 5 or values.size != times.size:
        return values.copy()
    dt = float(np.median(np.diff(times)))
    if dt <= 0.0:
        return values.copy()
    window = max(3, int(round(1.5 / dt)))
    if window % 2 == 0:
        window += 1
    half = window // 2
    padded = np.pad(values, (half, half), mode="edge")
    median = np.asarray([
        np.median(padded[i:i + window])
        for i in range(len(values))
    ])
    cutoff = min(4.0 / max(float(wave_period_s), 1e-6), 0.45, 0.4 / dt)
    if median.size <= 18 or cutoff <= 0.0 or cutoff >= 0.5 / dt:
        return np.maximum(median, 0.0)
    filtered = np.maximum(
        sosfiltfilt(butter(4, cutoff, btype="lowpass", fs=1.0 / dt, output="sos"), median),
        0.0,
    )
    edge_count = min(len(filtered) // 2, int(np.ceil(3.0 / dt)))
    if edge_count:
        filtered[:edge_count] = np.linspace(values[0], filtered[edge_count], edge_count + 1)[:-1]
        filtered[-edge_count:] = np.linspace(filtered[-edge_count - 1], values[-1], edge_count + 1)[1:]
    return filtered


def orcaflex_comparison_series(
    times, values, wave_period_s, release_times, payout_period_s, wet_weight_slope_kN_s
):
    """Replace mesh-cycle drift with continuous payout weight for comparisons."""
    times = np.asarray(times, dtype=float)
    raw = np.asarray(values, dtype=float)
    filtered = engineering_filter_series(times, raw, wave_period_s)
    if filtered.size < 20 or times.size != filtered.size:
        return filtered

    trend = filtered[0] + float(wet_weight_slope_kN_s) * (times - times[0])
    residual = filtered - trend
    dt = float(np.median(np.diff(times)))
    fs = 1.0 / dt
    low_cut = max(
        0.5 / max(float(wave_period_s), 1e-6),
        1.5 / max(float(payout_period_s), dt),
    )
    high_cut = min(4.0 / max(float(wave_period_s), 1e-6), 0.45, 0.4 * fs)
    if low_cut < high_cut and residual.size > 24:
        sos = butter(4, [low_cut, high_cut], btype="bandpass", fs=fs, output="sos")
        residual = sosfiltfilt(sos, residual)

    edge_seconds = min(3.0, max(float(payout_period_s) * 0.1, dt))
    edge_count = min(len(residual) // 2, int(np.ceil(edge_seconds / dt)))
    if edge_count:
        fade = np.linspace(0.0, 1.0, edge_count, endpoint=False)
        residual[:edge_count] *= fade
        residual[-edge_count:] *= fade[::-1]

    event_window = min(5.0, max(float(payout_period_s) * 0.06, dt))
    for event in np.unique(np.asarray(release_times, dtype=float)):
        if event <= times[0] + dt or event >= times[-1] - dt:
            continue
        distance = np.abs(times - event)
        mask = distance < event_window
        progress = np.clip(distance[mask] / event_window, 0.0, 1.0)
        fade = progress * progress * (3.0 - 2.0 * progress)
        residual[mask] *= fade

    return np.maximum(trend + residual, 0.0)


def regenerate_plots(output_dir):
    """Rebuild figures from saved CSV and NPZ data, without another simulation."""
    csv_path = output_dir / "endpoint_tension_and_payload_trajectory.csv"
    npz_path = output_dir / "visualization_payload.npz"
    with csv_path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
        fieldnames = list(rows[0]) if rows else []
    npz_path = output_dir / "visualization_payload.npz"
    data = np.load(npz_path, allow_pickle=True)
    summary_path = output_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    settings = summary.get("settings", {})
    for row in rows:
        for key in row:
            row[key] = float(row[key])
        row.setdefault("depth_below_surface_m", -row["payload_z_m"])
        row.setdefault(
            "top_end_nominal_axial_stress_MPa",
            row["top_end_tension_kN"] * 1000.0
            / (np.pi * (DEFAULT_CONFIG["d"] / 2.0) ** 2) / 1e6,
        )
    if rows:
        times = np.asarray([row["time_s"] for row in rows], dtype=float)
        segment_count = max(int(settings.get("segments", DEFAULT_CONFIG["total_segments"])), 1)
        initial_length = float(settings.get("growth_initial_length_m", DEFAULT_CONFIG["growth_initial_length"]))
        total_depth = float(settings.get("line_total_length_m", DEFAULT_CONFIG["total_depth"]))
        segment_length = (total_depth + max(segment_count - 1, 0) * initial_length) / segment_count
        payout_speed = float(settings.get("payout_speed_m_s", DEFAULT_CONFIG["release_speed"]))
        payout_period = max((segment_length - initial_length) / max(payout_speed, 1e-9), 1e-6)
        wet_weight_slope = (
            (DEFAULT_CONFIG["rho_c"] - DEFAULT_CONFIG["rho_w"])
            * np.pi * (DEFAULT_CONFIG["d"] / 2.0) ** 2
            * DEFAULT_CONFIG["g"] * payout_speed / 1000.0
        )
        wave_period = float(settings.get("wave_period_s", DEFAULT_CONFIG["wave_period"]))
        release_times = np.asarray(
            data["release_times"] if "release_times" in data.files else [], dtype=float
        )
        smooth_total = orcaflex_comparison_series(
            times, np.asarray([row["top_end_tension_kN"] for row in rows]),
            wave_period, release_times, payout_period, wet_weight_slope,
        )
        smooth_elastic = orcaflex_comparison_series(
            times,
            np.asarray([row.get("top_end_elastic_tension_kN", row["top_end_tension_kN"]) for row in rows]),
            wave_period, release_times, payout_period, wet_weight_slope,
        )
        for row, total_smooth, elastic_smooth in zip(rows, smooth_total, smooth_elastic):
            row["top_end_tension_filtered_kN"] = float(total_smooth)
            row["top_end_elastic_tension_filtered_kN"] = float(elastic_smooth)
            row["top_end_nominal_axial_stress_filtered_MPa"] = float(
                total_smooth * 1000.0 / (np.pi * (DEFAULT_CONFIG["d"] / 2.0) ** 2) / 1e6
            )
            row["top_end_elastic_stress_filtered_MPa"] = float(
                elastic_smooth * 1000.0 / (np.pi * (DEFAULT_CONFIG["d"] / 2.0) ** 2) / 1e6
            )
    if rows:
        for key in (
            "depth_below_surface_m",
            "top_end_nominal_axial_stress_MPa",
            "top_end_tension_filtered_kN",
            "top_end_elastic_tension_filtered_kN",
            "top_end_nominal_axial_stress_filtered_MPa",
            "top_end_elastic_stress_filtered_MPa",
        ):
            if key not in fieldnames:
                fieldnames.append(key)
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        if summary:
            summary["endpoint_tension_filter"] = (
                "continuous wet-weight trend plus wave-band residual; display/comparison only"
            )
            summary["continuous_wet_weight_slope_kN_s"] = float(wet_weight_slope)
            summary["endpoint_tension_filtered_max_kN"] = float(np.max(smooth_total))
            summary_path.write_text(
                json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
            )
    final_positions = np.asarray(data["positions_history"][-1], dtype=float)
    create_plots(np.asarray(data["times"], dtype=float), rows, final_positions, output_dir)
    print(f"Visualization completed: {output_dir}")
    show_plots(output_dir)


if __name__ == "__main__":
    main()
