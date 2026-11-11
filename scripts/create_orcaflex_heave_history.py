"""Create the simplified Case B heave-only vessel motion file for OrcaFlex."""

from pathlib import Path
import math


DT = 0.1
T_START = -20.0
T_END = 3408.0
PERIOD = 11.0
HEAVE_AMPLITUDE = 0.14175

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "orcaflex_case_b_heave_only" / "vessel_motion_heave_only.txt"


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    n = round((T_END - T_START) / DT)
    with OUTPUT.open("w", encoding="ascii", newline="\n") as f:
        for i in range(n + 1):
            t = T_START + i * DT
            heave = HEAVE_AMPLITUDE * math.sin(2.0 * math.pi * t / PERIOD)
            # OrcaFlex external vessel time-history columns:
            # time, surge, sway, heave, roll, pitch, yaw.
            f.write(f"{t:.1f}\t0\t0\t{heave:.9f}\t0\t0\t0\n")
    print(f"Wrote {n + 1} rows to {OUTPUT}")


if __name__ == "__main__":
    main()
