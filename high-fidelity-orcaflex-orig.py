"""Run Case B with the original EOM, omitting the variable-mass flux force."""

from pathlib import Path
import runpy
import sys


def find_script() -> Path:
    starts = []
    if "__file__" in globals():
        starts.append(Path(__file__).resolve().parent)
    starts.append(Path.cwd().resolve())
    starts.extend(Path(p).resolve() for p in sys.path if p)
    for start in starts:
        for candidate in (start, *start.parents):
            script = candidate / "high-fidelity-orcaflex.py"
            if script.is_file():
                return script
    raise FileNotFoundError(
        "Cannot locate high-fidelity-orcaflex.py. Open this file from the "
        "Subsea_deployment_simulation repository."
    )


SCRIPT = find_script()
if "--orig-eom" not in sys.argv:
    sys.argv.append("--orig-eom")
runpy.run_path(str(SCRIPT), run_name="__main__")
