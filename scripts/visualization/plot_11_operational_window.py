# -*- coding: utf-8 -*-
"""
plot_11_operational_window.py - Recommended Operational Window

Generates a publication-ready operational window diagram in (H, v_rel) space,
showing safe / caution / prohibited regions based on three physical constraints:

  1. sigma_max < sigma_allow    (wire rope stress)
  2. theta_PCH  < theta_limit   (PCH tilt angle)
  3. R_offset   < R_limit       (horizontal offset)

Data source: complete high-fidelity sweep results within their sampled domain.

Output: fig_11_operational_window.svg  (vector, SCI-paper standard)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

import sys

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _PROJECT_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from subsea_deployment_simulation.plotting_style import apply_times_new_roman_style

apply_times_new_roman_style()

# ==============================================================================
# Adopted case-study constraint thresholds
# ==============================================================================
# Wire rope: d=0.032m, A=8.042e-4 m2, MBL=560 kN, SF=3
SIGMA_ALLOW_MPA = 230.0   # MPa; retained case-study assumption, not a new code check
THETA_LIMIT = 20.0        # deg  - PCH tilt limit
R_LIMIT = 100.0            # m    - horizontal offset limit (landing accuracy)


# ==============================================================================
# Helper: resolve project directories
# ==============================================================================
def _resolve_project_root() -> Path:
    """Locate the project root by walking up from this script."""
    return Path(__file__).resolve().parents[2]


def _resolve_data_dir() -> Path:
    """Return the directory containing operational-window sweep data."""
    root = _resolve_project_root()
    candidates = [
        root / "results" / "visualization" / "eom_operational_window",
        root / "results" / "visualization",
        root / "SCI_paper",
        Path.cwd() / "results" / "visualization" / "eom_operational_window",
        Path.cwd() / "results" / "visualization",
        Path.cwd() / "SCI_paper",
    ]
    for d in candidates:
        if d.exists():
            return d
    return root / "results" / "visualization"


def _resolve_output_dir() -> Path:
    """Return the directory for generated figures."""
    root = _resolve_project_root()
    out = root / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    return out


# ==============================================================================
# Data loading and interpolation
# ==============================================================================
def _interpolate_sweep_grid(
    sweep_path: Path,
    hs_fine: np.ndarray,
    vr_fine: np.ndarray,
):
    """
    Load the saved sweep and interpolate within its sampled (H, v_rel) domain.

    Requests outside the simulated domain raise an error.

    Returns (sigma_grid, theta_grid, offset_grid) each of shape (n_vr, n_hs).
    """
    from scipy.interpolate import RegularGridInterpolator

    data = np.load(sweep_path, allow_pickle=True)

    hs_sweep = data["hs_grid"]        # (10,)
    vr_sweep = data["vrel_grid"]      # (10,)
    sigma_sweep = data["sigma_grid"]  # (10, 10)  rows=v_rel, cols=Hs
    theta_sweep = data["theta_grid"]
    offset_sweep = data["offset_grid"]

    # Build fine mesh for querying
    HS_fine, VR_fine = np.meshgrid(hs_fine, vr_fine)  # VR on rows, HS on cols
    pts = np.column_stack([VR_fine.ravel(), HS_fine.ravel()])  # (v_rel, Hs) pairs

    grids = {}
    labels = ["sigma", "theta", "offset"]
    sweeps = [sigma_sweep, theta_sweep, offset_sweep]

    for name, sweep in zip(labels, sweeps):
        # RegularGridInterpolator expects (v_rel, Hs) order
        interp = RegularGridInterpolator(
            (vr_sweep, hs_sweep),
            sweep,
            method="linear",
            bounds_error=True,
        )
        grid_flat = interp(pts)
        grids[name] = grid_flat.reshape(HS_fine.shape)

    return grids["sigma"], grids["theta"], grids["offset"]


# ==============================================================================
# Region classifier
# ==============================================================================
def classify_region(
    sigma: np.ndarray,
    theta: np.ndarray,
    offset: np.ndarray,
) -> np.ndarray:
    """
    Classify each point:

        0 - Safe       (all constraints satisfied with margin > 20 %)
        1 - Caution    (at least one constraint within  0-20 % of limit)
        2 - Prohibited (at least one constraint violated)
    """
    r_sigma = sigma / SIGMA_ALLOW_MPA
    r_theta = theta / THETA_LIMIT
    r_offset = offset / R_LIMIT

    r_max = np.maximum(np.maximum(r_sigma, r_theta), r_offset)

    region = np.full(sigma.shape, 0, dtype=int)
    region[(r_max >= 0.8) & (r_max < 1.0)] = 1
    region[r_max >= 1.0] = 2
    return region


# ==============================================================================
# Main plot
# ==============================================================================
def main(sweep_path=None, output_dir=None, show=True) -> None:
    data_dir = _resolve_data_dir()
    output_dir = _resolve_output_dir() if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sweep_path = data_dir / "sweep_results.npz" if sweep_path is None else Path(sweep_path)
    if not sweep_path.exists():
        raise FileNotFoundError("Run the high-fidelity operational sweep before plotting.")
    with np.load(sweep_path, allow_pickle=False) as sweep:
        hs_sampled = np.asarray(sweep["hs_grid"], dtype=float)
        vr_sampled = np.asarray(sweep["vrel_grid"], dtype=float)
        model_source = str(sweep.get("model_source", ""))
        wave_period = float(sweep.get("wave_period_s", np.nan))
        if bool(sweep.get("incomplete", False)):
            raise ValueError("Incomplete sweep cannot define an operational window.")
        shape = (len(vr_sampled), len(hs_sampled))
        for key in ("sigma_grid", "theta_grid", "offset_grid"):
            values = np.asarray(sweep[key], dtype=float)
            if values.shape != shape or not np.all(np.isfinite(values)):
                raise ValueError(f"Incomplete or invalid sweep metric: {key}")

    # ---- Fine grid for plotting ----
    n_hs, n_vrel = 201, 201
    hs_vals = np.linspace(hs_sampled[0], min(hs_sampled[-1], 4.5), n_hs)
    vr_vals = np.linspace(vr_sampled[0], vr_sampled[-1], n_vrel)
    HS, VR = np.meshgrid(hs_vals, vr_vals)

    sigma_grid, theta_grid, offset_grid = _interpolate_sweep_grid(sweep_path, hs_vals, vr_vals)
    data_source = "Interpolated high-fidelity sweep results"
    if model_source.endswith("high_fidelity_sim_EOM.py"):
        data_source = f"EOM sweep, T = {wave_period:g} s (interpolated)"

    region_grid = classify_region(sigma_grid, theta_grid, offset_grid)

    # ---- Figure ----
    fig, ax = plt.subplots(figsize=(12, 9.25), constrained_layout=True)

    # ---- Custom discrete colormap ----
    cmap = ListedColormap(["#2ca02c", "#ffd700", "#d62728"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], ncolors=3)

    ax.pcolormesh(HS, VR, region_grid, cmap=cmap, norm=norm,
                  shading="auto", rasterized=True, alpha=0.85)

    # ---- Constraint boundary contour lines ----
    def constraint_contour(values, level, linestyle):
        if np.min(values) < level < np.max(values):
            return ax.contour(HS, VR, values, levels=[level],
                              colors="black", linewidths=3.5, linestyles=linestyle)
        return None

    cs_sigma = constraint_contour(sigma_grid, SIGMA_ALLOW_MPA, "--")
    cs_theta = constraint_contour(theta_grid, THETA_LIMIT, "-.")
    cs_offset = constraint_contour(offset_grid, R_LIMIT, ":")

    # ---- Contour labels ----
    fmt_sigma = (r"$\sigma_{\mathrm{max}}="
                 + f"{SIGMA_ALLOW_MPA:.0f}" + r"\,\mathrm{MPa}$")
    fmt_theta = (r"$\theta_{\mathrm{PCH}}="
                 + f"{THETA_LIMIT:.0f}" + r"^\circ$")
    fmt_offset = (r"$R_{\mathrm{offset}}="
                  + f"{R_LIMIT:.0f}" + r"\,\mathrm{m}$")

    if cs_sigma is not None:
        ax.clabel(cs_sigma, inline=True, fontsize=22,
                  fmt={SIGMA_ALLOW_MPA: fmt_sigma}, manual=[(3.73, 0.85)])
    for contour, level, label in [
        (cs_theta, THETA_LIMIT, fmt_theta),
        (cs_offset, R_LIMIT, fmt_offset),
    ]:
        if contour is not None:
            ax.clabel(contour, inline=True, fontsize=22, fmt={level: label})

    # ---- Stress contour lines (supplementary) ----
    stress_min = max(60, np.nanmin(sigma_grid))
    stress_max = min(300, np.nanmax(sigma_grid))
    stress_levels = np.linspace(stress_min, stress_max, 6)[1:-1]
    cs_sigma_fill = ax.contour(HS, VR, sigma_grid, levels=stress_levels,
                               colors="#555555", linewidths=1.2, alpha=0.4)
    ax.clabel(cs_sigma_fill, inline=True, fontsize=18,
              fmt=lambda v: f"{v:.0f} MPa")

    # ---- Legend ----
    legend_elements = [
        Patch(facecolor="#2ca02c", alpha=0.85,
              label="Preferred (all constraints, margin > 20 %)"),
        Patch(facecolor="#ffd700", alpha=0.85,
              label="Caution (within 0-20 % of limit)"),
        Patch(facecolor="#d62728", alpha=0.85,
              label="Prohibited (constraint violated)"),
    ]
    leg = ax.legend(handles=legend_elements, loc="upper right",
                    frameon=True, edgecolor="black", facecolor="white",
                    framealpha=1.0, prop={"size": 22, "weight": "bold"})
    leg.set_zorder(30)

    # ---- Constraint annotation box ----
    annotation_text = (
        r"$\bf{Physical\ Criteria:}$" + "\n"
        + r"$\sigma_{\mathrm{max}} < \sigma_{\mathrm{allow}}$"
        + f"  ($\\sigma_{{\\mathrm{{allow}}}} = {SIGMA_ALLOW_MPA:.0f}$ MPa)" + "\n"
        + r"$\theta_{\mathrm{PCH}} < \theta_{\mathrm{limit}}$"
        + f"  ($\\theta_{{\\mathrm{{limit}}}} = {THETA_LIMIT:.0f}" + r"^\circ$)" + "\n"
        + r"$R_{\mathrm{offset}} < R_{\mathrm{limit}}$"
        + f"  ($R_{{\\mathrm{{limit}}}} = {R_LIMIT:.0f}$ m)"
    )
    ax.text(0.02, 0.02, annotation_text, transform=ax.transAxes,
            fontsize=20, verticalalignment="bottom", horizontalalignment="left", zorder=20,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white",
                      edgecolor="black", linewidth=2.0, alpha=1.0))

    # ---- Data source watermark ----
    ax.text(0.98, 0.98,
            f"Data: {data_source}",
            transform=ax.transAxes, fontsize=14, fontstyle="italic",
            color="#888888", verticalalignment="top", horizontalalignment="right")

    # ---- Axis styling (matched to plots 01-10) ----
    ax.set_xlabel(r"Equivalent regular wave height $H$ (m)", fontsize=40, labelpad=15)
    ax.set_ylabel(r"Deployment speed $v_{\mathrm{rel}}$ (m/s)", fontsize=40, labelpad=15)
    ax.set_xlim(hs_vals[0], hs_vals[-1])
    ax.set_ylim(vr_vals[0], vr_vals[-1])
    ax.grid(False)
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(4.0)
    ax.tick_params(direction="in", length=14, width=3.5, labelsize=36, pad=14)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.5))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.2))

    # ---- Save ----
    out_path = output_dir / "fig_11_operational_window.svg"
    fig.savefig(out_path, format="svg", bbox_inches="tight", facecolor="white")
    print(f"Saved SVG: {out_path}")

    if show:
        plt.show()


if __name__ == "__main__":
    main()
