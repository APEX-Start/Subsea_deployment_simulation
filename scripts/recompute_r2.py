"""Checkpointed R2 reruns; all outputs stay under results/r2_recomputed.

Run from the repository root:
    python scripts/recompute_r2.py --workers 8
    python scripts/recompute_r2.py --postprocess-only

Existing checkpoints are reused only when the source/configuration hash matches.
The historical LHS mapping is retained in lhs15_eom_only for a controlled EOM
comparison. lhs30_paper maps sampled m_b to the actual PCH + tool mass and uses
the 30 segments stated in the manuscript. These are separate datasets.
"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import contextlib
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "r2_recomputed"
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from subsea_deployment_simulation.high_fidelity_sim import DEFAULT_CONFIG, DynamicWireRopeSystem3D
from convergence_analysis import PaperVerificationRunner, ScaledCurrentDynamicSystem, extract_dynamic_metrics, compute_relative_error
import sensitivity_analysis as sa


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)), encoding="utf-8")
    tmp.replace(path)


def source_hash():
    h = hashlib.sha256()
    for path in [ROOT / "src/subsea_deployment_simulation/high_fidelity_sim.py", Path(__file__), ROOT / "scripts/sensitivity_analysis.py", ROOT / "scripts/convergence_analysis.py"]:
        h.update(path.read_bytes())
    return h.hexdigest()


def jobs():
    base = dict(DEFAULT_CONFIG, verbose=False)
    tasks = []
    def add(key, group, cfg, dt=0.5, t_end=None, export=False, meta=None):
        tasks.append(dict(key=key, group=group, config=cfg, dt=dt, t_end=t_end, export=export, meta=meta or {}))
    # Keep the default T_w=11 s case separate from the manuscript T_w=9 s.
    for name, cfg in [("default11", base), ("paper9", dict(base, wave_period=9.0)), ("case_b", dict(base, wave_height=1.8, wave_amplitude=0.9, wave_period=11.0, winch_offset=[0.5,0.0,3.1]))]:
        for variant in ("legacy", "corrected"):
            c = dict(cfg, rope_mass_flux_enabled=variant == "corrected", conservative_node_remap_enabled=variant == "corrected")
            add(f"{name}_{variant}", "paired", c, export=True)
    # Replay saved LHS inputs, not a new random design.
    samples = pd.read_csv(ROOT / "scripts/results/sensitivity_analysis/data/lhs_samples.csv")
    if len(samples) != 80 or list(samples.columns) != sa.PARAM_NAMES:
        raise ValueError("Expected the saved 80 x 8 LHS design")
    for i, row in samples.iterrows():
        for group, n in [("lhs15_eom_only",15), ("lhs30_paper",30)]:
            c = sa.create_config_from_sample(row.to_numpy(), list(samples.columns))
            c.update(total_segments=n, verbose=False)
            c['winch_offset'][2] = 15.0  # Explicit historical diagnostic setting.
            if group == "lhs30_paper":
                # m_b is otherwise an unused legacy field in the core model.
                c["pch_mass"] = float(row.m_b) * 3.0/7.0
                c["tool_mass"] = float(row.m_b) * 4.0/7.0
            else:
                c['pch_mass'] = DEFAULT_CONFIG['pch_mass']
                c['tool_mass'] = DEFAULT_CONFIG['tool_mass']
            add(f"{group}_{i:03d}", group, c, dt=2.0, meta={"sample_id":int(i), **row.to_dict()})
    # Original operational-window grid; resolve wave-cycle stress maxima.
    for j, speed in enumerate(np.linspace(0.2,1.4,13)):
        for i, height in enumerate(np.linspace(0.5,5.0,10)):
            c = dict(base, release_speed=float(speed), wave_height=float(height), wave_amplitude=float(height/2))
            add(f"sweep_{j:02d}_{i:02d}", "sweep", c, dt=0.5, meta={"j":j,"i":i})
    runner = PaperVerificationRunner(str(OUT / "mesh"))
    for scenario in runner.mesh_scenarios:
        for n in range(10,81,10):
            c = runner._build_dynamic_case_config(scenario,n)
            add(f"mesh_{scenario.key}_{n:02d}", "mesh", c, dt=1.0, t_end=runner._estimate_dynamic_t_end(c), meta={"scenario_key":scenario.key,"scenario_name":scenario.name_en,"N":n})
    # Explicit, modest amplitude perturbations; no vessel-specific RAO claim.
    for mode in ("all", "heave", "roll", "pitch"):
        for factor in (0.8,1.2):
            c = dict(base, wave_period=9.0)
            keys = ["heave_RAO","roll_RAO","pitch_RAO","surge_RAO","sway_RAO","yaw_RAO"] if mode == "all" else [f"{mode}_RAO"]
            c.update({k:base[k]*factor for k in keys})
            add(f"rao_{mode}_{factor}", "rao", c, meta={"mode":mode,"factor":factor})
    # Long cases start early, but interleave with baseline jobs.
    return tasks[:6] + sorted(tasks[6:], key=lambda x: (x["group"] != "mesh", -x["config"].get("total_segments",30), x["key"]))


def run_job(job, fingerprint):
    folder = OUT / "checkpoints"
    path = folder / (job["key"] + ".json")
    signature = hashlib.sha256((fingerprint + json.dumps(job, sort_keys=True)).encode()).hexdigest()
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("signature") == signature:
            return old
    folder.mkdir(parents=True, exist_ok=True)
    start = time.time()
    record = dict(key=job["key"], group=job["group"], signature=signature, source_sha256=fingerprint, meta=job["meta"], config=job["config"], dt_output_s=job["dt"])
    try:
        with (folder / (job["key"] + ".log")).open("w",encoding="utf-8") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            system = ScaledCurrentDynamicSystem(dict(job["config"]))
            end = job["t_end"] or system.release_duration * system.total_segments + max(100.0,float(system.config["extra_sim_time_after_target"]))
            sol = system.simulate_dynamic_release(t_end=end,dt_output=job["dt"])
            m = extract_dynamic_metrics(system,sol)
            if job['group'] == 'sweep_aligned':
                m['max_pch_tilt_deg'] = max(
                    system.compute_pch_tilt_and_offset(
                        sol.y[:3*int(n),k].reshape(int(n),3)
                    )[0]
                    for k,n in enumerate(sol.N_of_t)
                )
            summary = system.print_deployment_summary(sol)
            if job["group"] == "paired":
                tension = system._build_tension_history_bundle(sol.t,sol.y,sol.N_of_t,include_segment_details=True)
                m["mean_top_tension_kn"] = float(np.mean(tension["top_tension_hist"])/1000)
            m["peak_tension_kn"] = m["max_stress_mpa"] * system.A * 1000
            remaps = getattr(system,"momentum_remaps",[])
            record.update(metrics=m, summary=summary, target_reached=system.target_reach_time is not None,
                          max_remap_mass_error_kg=max((abs(r["mass_error"]) for r in remaps),default=0.0),
                          max_remap_momentum_error_kg_mps=max((r["momentum_error_norm"] for r in remaps),default=0.0))
            if job["export"]:
                dest = OUT / "paired" / job["key"]
                dest.mkdir(parents=True,exist_ok=True)
                system.export_visualization_payload(str(dest / "visualization_payload.npz"),sol)
                system.export_data_to_excel(str(dest / "simulation_data.xlsx"),sol)
            record["success"] = bool(record["target_reached"] and all(np.isfinite(m[k]) for k in ["deployment_time_s","horizontal_offset_m","max_stress_mpa","stress_95pct_mpa"]))
            if not record["success"]:
                record["error"] = "Target not reached or nonfinite metrics; excluded from final analyses"
    except Exception:
        record.update(success=False,error=traceback.format_exc())
    record["runtime_s"] = time.time()-start
    dump(path,record)
    return record


def redraw_baseline():
    import matplotlib.pyplot as plt
    data = OUT / "paired/paper9_corrected/visualization_payload.npz"
    if not data.exists():
        return
    dest = OUT / "figures" / "baseline_paper9"
    dest.mkdir(parents=True,exist_ok=True)
    for path in sorted((ROOT / "scripts/visualization").glob("plot_*.py")):
        if int(path.name.split("_")[1]) > 10:
            continue
        spec = importlib.util.spec_from_file_location(path.stem,path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.load_payload = lambda *a: np.load(data,allow_pickle=True)
        module._resolve_output_dir = lambda: dest
        module.main()
        plt.gcf().savefig(dest / (path.stem.replace('plot_', 'fig_', 1) + '.png'), dpi=160, bbox_inches='tight')
        plt.close("all")


def postprocess():
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((OUT/"checkpoints").glob("*.json"))]
    if not records:
        return
    status = pd.DataFrame([{k:r.get(k) for k in ("key","group","success","target_reached","runtime_s","error")} for r in records])
    status.to_csv(OUT/"run_status.csv",index=False)
    for group in ("lhs15_eom_only","lhs30_paper"):
        group_records = [r for r in records if r["group"] == group]
        rows=[]
        for r in group_records:
            m=r.get("metrics",{})
            rows.append(dict(**r["meta"],T=m.get("deployment_time_s",np.nan),R_offset=m.get("horizontal_offset_m",np.nan),sigma_max=m.get("max_stress_mpa",np.nan),sigma95=m.get("stress_95pct_mpa",np.nan),success=r["success"],target_reached=r.get("target_reached",False)))
        if not rows:
            continue
        dest=OUT/group
        dest.mkdir(exist_ok=True)
        frame=pd.DataFrame(rows).sort_values("sample_id")
        frame.to_csv(dest/"simulation_results.csv",index=False)
        if len(frame)!=80 or not frame.success.all():
            continue
        indices=sa.compute_all_sensitivity(frame,sa.PARAM_NAMES,sa.OUTPUT_NAMES,circular_params=sa.CIRCULAR_PARAMS)
        sa.create_sensitivity_table(indices,sa.PARAM_NAMES,sa.OUTPUT_NAMES).to_csv(dest/"sensitivity_indices.csv",index=False)
        dump(dest/"sensitivity_indices.json",indices)
        for kind in ("SRC","SRRC"):
            sa.plot_sensitivity_heatmap(indices,sa.PARAM_NAMES,sa.OUTPUT_NAMES,index_type=kind,save_path=str(dest/f"sensitivity_heatmap_{kind}.png"))
        sa.plot_sensitivity_bar(indices,sa.PARAM_NAMES,sa.OUTPUT_NAMES,save_dir=str(dest))
        sa.plot_bar_with_boxplot(frame,indices,sa.PARAM_NAMES,sa.OUTPUT_NAMES,save_dir=str(dest))
        sa.plot_sigma_max_nonlinear_trends(frame,save_path=str(dest/"sigma_max_nonlinear_trends.png"))
    sweep=[r for r in records if r["group"]=="sweep"]
    if len(sweep)==130 and all(r["success"] for r in sweep):
        dest=OUT/"operational_window"
        dest.mkdir(exist_ok=True)
        grids=[np.full((13,10),np.nan) for _ in range(3)]
        for r in sweep:
            j,i=r["meta"]["j"],r["meta"]["i"]
            for g,k in zip(grids,["max_stress_mpa","pch_tilt_deg","horizontal_offset_m"]):
                g[j,i]=r["metrics"][k]
        np.savez(dest/"sweep_results.npz",hs_grid=np.linspace(.5,5,10),vrel_grid=np.linspace(.2,1.4,13),sigma_grid=grids[0],theta_grid=grids[1],offset_grid=grids[2],incomplete=False)
        path=ROOT/"scripts/visualization/plot_11_operational_window.py"
        spec=importlib.util.spec_from_file_location("window",path)
        module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        module._resolve_data_dir=lambda:dest
        module._resolve_output_dir=lambda:dest
        module.main()
        import matplotlib.pyplot as plt
        plt.gcf().savefig(dest/"fig_11_operational_window.png",dpi=180,bbox_inches="tight")
        plt.close("all")
    mesh=[r for r in records if r["group"]=="mesh" and r["success"]]
    if mesh:
        rows=[]
        for r in mesh:
            ref=next((x for x in mesh if x["meta"]["scenario_key"]==r["meta"]["scenario_key"] and x["meta"]["N"]==80),None)
            if ref is None:
                continue
            row=dict(**r["meta"],**r["metrics"],stress_postprocess="raw",stress_metric_mpa=r["metrics"]["stress_95pct_mpa"])
            for col,err in [("deployment_time_s","error_deployment_time"),("horizontal_offset_m","error_horizontal_offset"),("stress_95pct_mpa","error_stress_metric")]:
                row[err]=compute_relative_error(row[col],ref["metrics"][col])
            rows.append(row)
        if rows:
            dest=OUT/"mesh"
            frame=pd.DataFrame(rows).sort_values(["scenario_key","N"])
            frame.to_csv(dest/"mesh_convergence.csv",index=False)
            runner=PaperVerificationRunner(str(dest))
            runner.plot_mesh_convergence(frame,list(range(10,81,10)),.05,save_path=dest/"mesh_convergence.png")
            runner.plot_mesh_solver_cost(frame,save_path=dest/"mesh_solver_cost.png")
    redraw_baseline()
    dump(OUT/"summary.json",dict(completed=len(records),successful=int(status.success.sum()),by_group=status.groupby("group").success.agg(["count","sum"]).to_dict("index")))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--postprocess-only",action="store_true")
    parser.add_argument("--groups",nargs="*",help="Optional explicit groups to run")
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if not args.postprocess_only:
        tasks=[j for j in jobs() if not args.groups or j["group"] in args.groups]
        fingerprint=source_hash()
        dump(OUT/"manifest.json",dict(source_sha256=fingerprint,git_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),jobs=tasks,workers=args.workers))
        print(f"R2: {len(tasks)} jobs, {args.workers} processes; source={fingerprint}",flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            pending={pool.submit(run_job,j,fingerprint):j for j in tasks}
            for n,future in enumerate(as_completed(pending),1):
                result=future.result()
                print(f"[{n}/{len(tasks)}] {result['key']} success={result['success']} wall={result['runtime_s']:.1f}s",flush=True)
                if not result["success"]:
                    print(result.get("error"),flush=True)
    postprocess()


if __name__=="__main__":
    main()
