"""Reproduce all final R2 computations and audit their outputs.

Historical 15-segment and z=15 m diagnostic designs are not final paper inputs.
"""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    commands=[
        ["scripts/recompute_r2.py","--workers",str(args.workers),"--groups","paired","mesh","rao"],
        ["scripts/recompute_r2_final.py","--workers",str(args.workers)],
        ["scripts/summarize_r2.py"],
        ["scripts/audit_r2_outputs.py"],
    ]
    for command in commands:
        subprocess.run([sys.executable,"-X","utf8",*command],cwd=root,check=True)


if __name__=="__main__":
    main()
