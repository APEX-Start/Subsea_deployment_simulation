"""Check numerical/serialization consistency of the completed R2 batch."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/r2_recomputed"


def audit_final_plan(records, issues):
    """Require every final checkpoint to match its frozen job specification."""
    manifest=json.loads((OUT/'final_batch_manifest.json').read_text(encoding='utf-8'))
    indexed={r['key']:r for r in records}
    fingerprint=manifest['source_sha256']
    digest=hashlib.sha256()
    for relative in [
        'src/subsea_deployment_simulation/high_fidelity_sim.py',
        'scripts/recompute_r2.py', 'scripts/sensitivity_analysis.py',
        'scripts/convergence_analysis.py',
    ]:
        digest.update((ROOT/relative).read_bytes())
    if digest.hexdigest()!=fingerprint:
        issues.append('Live numerical source differs from final-batch source')
    for job in manifest['jobs']:
        record=indexed.get(job['key'])
        signature=hashlib.sha256(
            (fingerprint+json.dumps(job,sort_keys=True)).encode()
        ).hexdigest()
        if record is None or record.get('signature')!=signature:
            issues.append(f"Missing/mismatched final checkpoint: {job['key']}")
    lhs=[r for r in records if r['group']=='lhs30_aligned']
    samples=pd.read_csv(ROOT/'scripts/results/sensitivity_analysis/data/lhs_samples.csv')
    for r in lhs:
        sample=samples.iloc[r['meta']['sample_id']]
        cfg=r['config']
        if (cfg['total_segments']!=30 or cfg['winch_offset'][2]!=3.10
                or not np.isclose(cfg['pch_mass']+cfg['tool_mass'],sample.m_b)):
            issues.append(f"LHS physical-input mismatch: {r['key']}")
        if not np.allclose([r['meta'][p] for p in samples.columns],sample.to_numpy()):
            issues.append(f"LHS design mismatch: {r['key']}")
    lhs_path=OUT/'lhs30_aligned/simulation_results.csv'
    if lhs_path.exists():
        lhs_frame=pd.read_csv(lhs_path)
        if len(lhs_frame)!=80 or lhs_frame.sample_id.duplicated().any():
            issues.append('Final LHS CSV is incomplete or duplicates sample IDs')
        for r in lhs:
            rows=lhs_frame[lhs_frame.sample_id==r['meta']['sample_id']]
            if len(rows)!=1:
                continue
            row=rows.iloc[0]
            if not np.allclose(
                [row['T'],row.R_offset,row.sigma_max,row.sigma95],
                [r['metrics']['deployment_time_s'],r['summary']['final_horizontal_offset'],
                 r['metrics']['max_stress_mpa'],r['metrics']['stress_95pct_mpa']],
            ):
                issues.append(f"Final LHS CSV/checkpoint mismatch: {r['key']}")
    else:
        issues.append('Missing final LHS CSV')
    window=[r for r in records if r['group']=='sweep_aligned']
    grid_path=OUT/'operational_window/sweep_results.npz'
    csv_path=OUT/'operational_window/sweep_metrics_and_regions.csv'
    if grid_path.exists() and csv_path.exists():
        frame=pd.read_csv(csv_path)
        with np.load(grid_path,allow_pickle=False) as grid:
            if bool(grid['incomplete']) or float(grid['wave_period_s'])!=9.0:
                issues.append('Final operational grid metadata mismatch')
            for r in window:
                j,i=r['meta']['j'],r['meta']['i']
                for field,metric in [
                    ('sigma_grid','max_stress_mpa'),
                    ('theta_grid','max_pch_tilt_deg'),
                    ('offset_grid','horizontal_offset_m'),
                ]:
                    if not np.isclose(grid[field][j,i],r['metrics'][metric]):
                        issues.append(f"Final grid/checkpoint mismatch: {r['key']}/{field}")
                rows=frame[
                    np.isclose(frame.wave_height_m,r['config']['wave_height'])
                    &np.isclose(frame.release_speed_mps,r['config']['release_speed'])
                ]
                if len(rows)==1:
                    row=rows.iloc[0]
                    ratio=max(r['metrics']['max_stress_mpa']/220,
                              r['metrics']['max_pch_tilt_deg']/20,
                              r['metrics']['horizontal_offset_m']/100)
                    region='prohibited' if ratio>=1 else 'caution' if ratio>=.8 else 'safe'
                    if row.region!=region or not np.isclose(row.maximum_constraint_ratio,ratio):
                        issues.append(f"Final region/checkpoint mismatch: {r['key']}")
        if len(frame)!=130 or frame[['wave_height_m','release_speed_mps']].duplicated().any():
            issues.append('Final operational CSV is incomplete or duplicates grid points')
    else:
        issues.append('Missing final operational grid or CSV')
    for path in [
        OUT/'lhs30_aligned/sensitivity_comparison_SRC_SRCC.png',
        OUT/'operational_window/fig_11_operational_window.png',
        OUT/'figures/baseline_paper9/fig_09_wire_rope_stress_time_history.png',
    ]:
        if not path.exists() or path.stat().st_size==0:
            issues.append(f'Missing final figure: {path.relative_to(OUT)}')
    return fingerprint


def main():
    records=[json.loads(p.read_text(encoding="utf-8")) for p in (OUT/"checkpoints").glob("*.json")]
    expected={"paired":6,"mesh":24,"rao":8,"lhs30_aligned":80,"sweep_aligned":130}
    issues=[]
    groups={}
    for group,n in expected.items():
        subset=[r for r in records if r["group"]==group]
        groups[group] = dict(expected=n,completed=len(subset),successful=sum(r["success"] for r in subset))
        if len(subset)!=n or not all(r["success"] for r in subset):
            issues.append(f"Incomplete/failed group: {group}")
    for group in sorted(set(r["group"] for r in records)-set(expected)):
        subset=[r for r in records if r["group"]==group]
        groups[group]=dict(diagnostic_only=True,completed=len(subset),successful=sum(r["success"] for r in subset))
    final_fingerprint=audit_final_plan(records,issues)
    for r in records:
        if not r["success"]:
            continue
        m=r["metrics"]
        if not np.isfinite(list(m.values())).all():
            issues.append(f"Nonfinite metric: {r['key']}")
        if m["stress_95pct_mpa"]>m["max_stress_mpa"]:
            issues.append(f"Stress percentile exceeds maximum: {r['key']}")
        if r['group']=='sweep_aligned' and (r['config']['wave_period']!=9.0 or m['max_pch_tilt_deg']<m['pch_tilt_deg']):
            issues.append(f"Window baseline or maximum-tilt inconsistency: {r['key']}")
        area=np.pi*(r["config"]["d"]/2)**2
        if not np.isclose(m["peak_tension_kn"],m["max_stress_mpa"]*area*1000):
            issues.append(f"Inconsistent tension/stress units: {r['key']}")
        if r["config"]["conservative_node_remap_enabled"]:
            if r["max_remap_mass_error_kg"]>1e-8 or r["max_remap_momentum_error_kg_mps"]>1e-8:
                issues.append(f"Conservative remapping residual: {r['key']}")
        if r["group"]=="paired":
            folder=OUT/"paired"/r["key"]
            with np.load(folder/"visualization_payload.npz",allow_pickle=True) as payload:
                if not np.isclose(np.percentile(payload["raw_max_stress"],95)/1e6,m["stress_95pct_mpa"]):
                    issues.append(f"NPZ percentile mismatch: {r['key']}")
                if not np.isclose(np.mean(payload["top_tension"])/1000,m["mean_top_tension_kn"]):
                    issues.append(f"NPZ mean tension mismatch: {r['key']}")
                excel=pd.read_excel(folder/"simulation_data.xlsx",sheet_name="张力")
                if not np.allclose(excel["Max_Tension_kN"],payload["raw_max_stress"]*area/1000):
                    issues.append(f"Excel tension mismatch: {r['key']}")
    corrected=[r for r in records if r["success"] and r["config"]["conservative_node_remap_enabled"]]
    summary=dict(status="PASS" if not issues else "INCOMPLETE_OR_FAILED",groups=groups,issues=issues,
        final_source_sha256=final_fingerprint,
        max_structural_mass_remap_error_kg=max((r["max_remap_mass_error_kg"] for r in corrected),default=0),
        max_structural_momentum_remap_error_kg_mps=max((r["max_remap_momentum_error_kg_mps"] for r in corrected),default=0),
        scope="Numerical and serialization consistency; not external-model validation or proof of mesh-independent stress")
    (OUT/"output_audit.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    files=[]
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and p.name!="artifact_checksums.csv":
            files.append(dict(path=p.relative_to(OUT).as_posix(),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    pd.DataFrame(files).to_csv(OUT/"artifact_checksums.csv",index=False)
    print(json.dumps(summary,indent=2))
    if issues:
        raise SystemExit(1)


if __name__=="__main__":
    main()
