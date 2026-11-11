"""Final manuscript-aligned LHS and operational window, with checkpoints.

LHS: N=30, z_w=3.10 m, actual sampled payload masses, saved 80-row design.
Window: N=30, T_w=9 s as in Section 3.4; maximum PCH tilt as in Section 3.6.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
import recompute_r2 as run


def final_jobs():
    samples=pd.read_csv(run.ROOT/"scripts/results/sensitivity_analysis/data/lhs_samples.csv")
    tasks=[]
    for i,row in samples.iterrows():
        cfg=run.sa.create_config_from_sample(row.to_numpy(),list(samples.columns))
        cfg.update(total_segments=30,verbose=False,pch_mass=float(row.m_b)*3/7,tool_mass=float(row.m_b)*4/7)
        cfg["winch_offset"][2]=3.10
        tasks.append(dict(key=f"lhs30_aligned_{i:03d}",group="lhs30_aligned",config=cfg,dt=2.0,t_end=None,export=False,meta={"sample_id":int(i),**row.to_dict()}))
    for j,speed in enumerate(np.linspace(.2,1.4,13)):
        for i,height in enumerate(np.linspace(.5,5,10)):
            cfg=dict(run.DEFAULT_CONFIG,verbose=False,wave_period=9.0,wave_height=float(height),wave_amplitude=float(height/2),release_speed=float(speed))
            tasks.append(dict(key=f"sweep9_{j:02d}_{i:02d}",group="sweep_aligned",config=cfg,dt=.5,t_end=None,export=False,meta={"j":j,"i":i}))
    return sorted(tasks,key=lambda j:1/j['config']['release_speed'],reverse=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    tasks=final_jobs()
    fingerprint=run.source_hash()
    run.dump(run.OUT/"final_batch_manifest.json",dict(source_sha256=fingerprint,jobs=tasks,workers=args.workers))
    print(f"Final aligned batch: {len(tasks)} jobs, {args.workers} workers",flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(run.run_job,j,fingerprint) for j in tasks]
        for n,future in enumerate(as_completed(futures),1):
            r=future.result()
            print(f"[{n}/{len(tasks)}] {r['key']} success={r['success']} wall={r['runtime_s']:.1f}s",flush=True)
            if not r['success']:
                print(r.get('error',''),flush=True)


if __name__=="__main__":
    main()
