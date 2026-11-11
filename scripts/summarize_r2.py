"""Audit R2 checkpoints, compare paired results, and draw review figures."""
from pathlib import Path
import json
import importlib.util
import sys
import os
os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/r2_recomputed"
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
import sensitivity_analysis as sa
from convergence_analysis import estimate_convergence_order, PaperVerificationRunner
from subsea_deployment_simulation.plotting_style import apply_times_new_roman_style
apply_times_new_roman_style()


def read_records():
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((OUT/"checkpoints").glob("*.json"))]


def paired(records):
    rows=[]
    for name in ("default11","paper9","case_b"):
        pair={v:next((r for r in records if r["key"]==f"{name}_{v}" and r["success"]),None) for v in ("legacy","corrected")}
        if not all(pair.values()):
            continue
        for variant in ("legacy","corrected"):
            payload=np.load(OUT/f"paired/{name}_{variant}/visualization_payload.npz",allow_pickle=True)
            record=pair[variant]
            mean_top=float(np.mean(payload["top_tension"])/1000)
            if record["metrics"].get("mean_top_tension_kn") != mean_top:
                record["postprocessing_note"]="Mean top tension uses cached integration-time forces; recomputing historical forces with final l0 is invalid."
                record["discarded_mean_top_tension_kn"]=record["metrics"].get("mean_top_tension_kn")
                record["metrics"]["mean_top_tension_kn"]=mean_top
                (OUT/f"checkpoints/{name}_{variant}.json").write_text(json.dumps(record,indent=2,ensure_ascii=False),encoding="utf-8")
            # The original Excel exporter recalculated past tension using final
            # segment lengths. Restore physical forces from integration caches.
            excel=OUT/f"paired/{name}_{variant}/simulation_data.xlsx"
            if excel.exists():
                sheet=pd.read_excel(excel,sheet_name="张力")
                area=np.pi*(record["config"]["d"]/2)**2
                max_kn=payload["raw_max_stress"]*area/1000
                if not np.allclose(sheet["Max_Tension_kN"],max_kn):
                    sheet["Max_Tension_kN"]=max_kn
                    sheet["Mean_Tension_kN"]=payload["raw_mean_stress"]*area/1000
                    with pd.ExcelWriter(excel,engine="openpyxl",mode="a",if_sheet_exists="replace") as writer:
                        sheet.to_excel(writer,sheet_name="张力",index=False)
        for metric,a in pair["legacy"]["metrics"].items():
            b=pair["corrected"]["metrics"][metric]
            rows.append(dict(case=name,metric=metric,legacy=a,corrected=b,change_percent=100*(b-a)/abs(a) if abs(a)>1e-12 else np.nan))
        fig,axs=plt.subplots(2,2,figsize=(11,7),layout="constrained")
        for variant in ("legacy","corrected"):
            data=np.load(OUT/f"paired/{name}_{variant}/visualization_payload.npz",allow_pickle=True)
            t=data["times"]
            label="Original EOM" if variant=="legacy" else "Corrected EOM"
            axs[0,0].plot(t,data["raw_max_stress"]/1e6,label=label,lw=.8)
            axs[0,1].plot(t,data["top_tension"]/1e3,label=label,lw=.8)
            xyz=data["payload_ref_xyz"]
            axs[1,0].plot(t,np.hypot(xyz[:,0],xyz[:,1]),label=label,lw=.8)
            axs[1,1].plot(t,data["pch_tilt"],label=label,lw=.8)
        for ax,y in zip(axs.flat,["Maximum rope stress (MPa)","Top tension (kN)","Payload offset (m)","PCH tilt (deg)"]):
            ax.set(xlabel="Time (s)",ylabel=y)
            ax.legend(fontsize=8)
        dest=OUT/"comparisons"; dest.mkdir(exist_ok=True)
        fig.savefig(dest/f"{name}_old_vs_new.png",dpi=180)
        fig.savefig(dest/f"{name}_old_vs_new.svg")
        plt.close(fig)
    frame=pd.DataFrame(rows)
    if len(frame):
        frame.to_csv(OUT/"paired_comparison.csv",index=False)
    return frame


def lhs(records):
    summary=[]
    archived=pd.read_csv(ROOT/"scripts/results/sensitivity_analysis/data/simulation_results.csv")
    for group in ("lhs15_eom_only","lhs30_paper","lhs30_aligned"):
        rec=[r for r in records if r["group"]==group]
        if not rec:
            continue
        rows=[]
        for r in rec:
            m=r.get("metrics",{}); s=r.get("summary",{})
            rows.append(dict(**r["meta"],T=m.get("deployment_time_s",np.nan),R_offset=s.get("final_horizontal_offset",np.nan),R_offset_mean=m.get("horizontal_offset_m",np.nan),sigma_max=m.get("max_stress_mpa",np.nan),sigma95=m.get("stress_95pct_mpa",np.nan),success=r["success"],target_reached=r.get("target_reached",False)))
        frame=pd.DataFrame(rows).sort_values("sample_id")
        dest=OUT/group; dest.mkdir(exist_ok=True)
        frame.to_csv(dest/"simulation_results.csv",index=False)
        if len(frame)!=80 or not frame.success.all():
            continue
        # Match the original analysis's instantaneous final offset definition.
        indices=sa.compute_all_sensitivity(frame,sa.PARAM_NAMES,sa.OUTPUT_NAMES,circular_params=sa.CIRCULAR_PARAMS)
        table=sa.create_sensitivity_table(indices,sa.PARAM_NAMES,sa.OUTPUT_NAMES)
        table.to_csv(dest/"sensitivity_indices.csv",index=False)
        table.rename(columns={c:c.replace("SRRC","SRCC") for c in table.columns}).to_csv(dest/"sensitivity_indices_SRC_SRCC.csv",index=False)
        fig,axes=plt.subplots(1,3,figsize=(14,5),layout="constrained")
        positions=np.arange(len(sa.PARAM_NAMES))
        for ax,output,title in zip(axes,sa.OUTPUT_NAMES,["Deployment time","Final offset","Maximum rope stress"]):
            ax.barh(positions-.18,[indices[output][p]["SRC"] for p in sa.PARAM_NAMES],height=.35,label="SRC")
            ax.barh(positions+.18,[indices[output][p]["SRRC"] for p in sa.PARAM_NAMES],height=.35,label="SRCC")
            ax.set_yticks(positions,labels=[sa.PARAM_LABELS[p].replace("v_{rel}",r"v_{\mathrm{rel}}") for p in sa.PARAM_NAMES])
            ax.invert_yaxis();ax.axvline(0,color="black",lw=.6)
            ax.set(xlabel="Sensitivity coefficient",title=f"{title} ($R^2$={indices[output]['R2']:.3f})")
            ax.legend(fontsize=9)
        for ext in ("png","svg"):
            fig.savefig(dest/f"sensitivity_comparison_SRC_SRCC.{ext}",dpi=200)
        plt.close(fig)
        if group in ("lhs15_eom_only","lhs30_aligned"):
            diff=frame[["sample_id"]+sa.OUTPUT_NAMES].copy()
            for col in sa.OUTPUT_NAMES:
                diff[col+"_archived"]=archived[col].to_numpy()
                diff[col+"_change_pct"]=100*(diff[col]-diff[col+"_archived"])/abs(diff[col+"_archived"])
            diff.to_csv(dest/"vs_archived_results.csv",index=False)
        for output in sa.OUTPUT_NAMES:
            ranking=sorted(sa.PARAM_NAMES,key=lambda p:abs(indices[output][p]["SRC"]),reverse=True)
            summary.append(dict(group=group,output=output,R2=indices[output]["R2"],ranking=", ".join(ranking)))
        # Paired row bootstrap: empirical ranking stability, not independent reruns.
        rng=np.random.default_rng(20261102)
        X=frame[sa.PARAM_NAMES].to_numpy()
        # Match the original circular expansion, then combine sin/cos norms.
        expanded=np.column_stack([X[:,:5],np.sin(np.deg2rad(X[:,5])),np.cos(np.deg2rad(X[:,5])),X[:,6:]])
        boot=[]
        for output in sa.OUTPUT_NAMES:
            y=frame[output].to_numpy()
            coeffs=[]
            for _ in range(1000):
                ids=rng.integers(0,80,80); xb=expanded[ids]; yb=y[ids]
                std=xb.std(axis=0); std[std<1e-12]=1
                beta=LinearRegression().fit((xb-xb.mean(axis=0))/std,(yb-yb.mean())/max(yb.std(),1e-12)).coef_
                coeffs.append(np.r_[beta[:5],np.hypot(beta[5],beta[6]),beta[7:]])
            beta=np.asarray(coeffs); ranks=np.argsort(-abs(beta),axis=1)
            for j,param in enumerate(sa.PARAM_NAMES):
                lo,hi=np.percentile(beta[:,j],[2.5,97.5])
                boot.append(dict(output=output,parameter=param,SRC=indices[output][param]["SRC"],bootstrap_low=lo,bootstrap_high=hi,top1_probability=float(np.mean(ranks[:,0]==j)),top3_probability=float(np.mean(np.any(ranks[:,:3]==j,axis=1)))))
        pd.DataFrame(boot).to_csv(dest/"bootstrap_rank_stability.csv",index=False)
        for kind in ("SRC","SRRC"):
            sa.plot_sensitivity_heatmap(indices,sa.PARAM_NAMES,sa.OUTPUT_NAMES,index_type=kind,save_path=str(dest/f"sensitivity_heatmap_{kind}.png"))
        sa.plot_sensitivity_bar(indices,sa.PARAM_NAMES,sa.OUTPUT_NAMES,save_dir=str(dest))
        sa.plot_bar_with_boxplot(frame,indices,sa.PARAM_NAMES,sa.OUTPUT_NAMES,save_dir=str(dest))
        plt.close("all")
    if summary:
        pd.DataFrame(summary).to_csv(OUT/"sensitivity_rankings.csv",index=False)
    return summary


def mesh_summary(records):
    rows=[]
    for key in sorted(set(r["meta"]["scenario_key"] for r in records if r["group"]=="mesh")):
        group=[r for r in records if r["group"]=="mesh" and r["meta"]["scenario_key"]==key and r["success"]]
        ref=next((r for r in group if r["meta"]["N"]==80),None)
        if ref is None:
            continue
        for col in ["deployment_time_s","horizontal_offset_m","stress_95pct_mpa"]:
            rr=sorted([r for r in group if r["meta"]["N"]<80],key=lambda r:r["meta"]["N"])
            errors=[abs(r["metrics"][col]-ref["metrics"][col])/max(abs(r["metrics"][col]),abs(ref["metrics"][col]),1e-8) for r in rr]
            p,r2=estimate_convergence_order([r["meta"]["N"] for r in rr],errors)
            n30=next((e for r,e in zip(rr,errors) if r["meta"]["N"]==30),np.nan)
            rows.append(dict(scenario=key,metric=col,reference_N=80,reference_value=ref["metrics"][col],order=p,R2=r2,N30_error_percent=100*n30,completed_meshes=len(group)))
    if rows:
        pd.DataFrame(rows).to_csv(OUT/"mesh_order_summary.csv",index=False)
    diagnostic=[]
    for r in records:
        if r["group"]!="mesh_legacy" or not r["success"]:
            continue
        ref=next((x for x in records if x["group"]=="mesh_legacy" and x["success"] and x["meta"]["scenario_key"]==r["meta"]["scenario_key"] and x["meta"]["N"]==80),None)
        corrected=next((x for x in records if x["group"]=="mesh" and x["success"] and x["meta"]==r["meta"]),None)
        if ref and corrected:
            for col in ["deployment_time_s","horizontal_offset_m","stress_95pct_mpa","max_stress_mpa"]:
                old=r["metrics"][col]; new=corrected["metrics"][col]
                diagnostic.append(dict(**r["meta"],metric=col,legacy=old,corrected=new,EOM_change_percent=100*(new-old)/abs(old),legacy_error_vs_N80_percent=100*abs(old-ref["metrics"][col])/max(abs(old),abs(ref["metrics"][col]))))
    if diagnostic:
        pd.DataFrame(diagnostic).to_csv(OUT/"mesh_legacy_diagnostic.csv",index=False)
    mesh_csv=OUT/'mesh/mesh_convergence.csv'
    if mesh_csv.exists():
        frame=pd.read_csv(mesh_csv)
        runner=PaperVerificationRunner(str(OUT/'mesh'))
        runner.plot_mesh_convergence(frame,list(range(10,81,10)),.05,
            save_path=OUT/'mesh/mesh_convergence.svg')
        runner.plot_mesh_solver_cost(frame,save_path=OUT/'mesh/mesh_solver_cost.svg')
    return rows


def scalar_audits(records):
    # Values transcribed from the supplied manuscript Table 7, not new OrcaFlex runs.
    reference={"deployment_time_s":(2389.51,2386.45,.13),"horizontal_offset_m":(67.78,70.44,2.66),"mean_top_tension_kn":(41.66,45.02,7.48),"max_stress_mpa":(116.32,103.84,12.02),"stress_95pct_mpa":(101.06,97.19,3.98)}
    rows=[]
    for metric,(old,orca,claimed) in reference.items():
        row=dict(metric=metric,manuscript_proposed=old,archived_OrcaFlex=orca,manuscript_claimed_error_percent=claimed,manuscript_recalculated_error_percent=100*abs(old-orca)/abs(orca))
        for variant in ("legacy","corrected"):
            r=next((r for r in records if r["key"]==f"case_b_{variant}" and r["success"]),None)
            if r:
                value=r["summary"]["final_horizontal_offset"] if metric=="horizontal_offset_m" else r["metrics"][metric]
                row[f"current_{variant}"]=value
                row[f"current_{variant}_vs_archived_percent"]=100*abs(value-orca)/abs(orca)
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/"orcaflex_scalar_audit_NOT_revalidated.csv",index=False)
    baseline=next((r for r in records if r["key"]=="paper9_corrected" and r["success"]),None)
    if baseline:
        rows=[]
        for r in records:
            if r["group"]!="rao" or not r["success"]:
                continue
            for col in ["deployment_time_s","horizontal_offset_m","max_stress_mpa","stress_95pct_mpa"]:
                nominal=baseline["metrics"][col]
                rows.append(dict(**r["meta"],metric=col,nominal=nominal,perturbed=r["metrics"][col],change_percent=100*(r["metrics"][col]-nominal)/abs(nominal)))
        if rows:
            pd.DataFrame(rows).to_csv(OUT/"rao_amplitude_sensitivity.csv",index=False)


def operational_summary(records):
    sweep=[r for r in records if r["group"]=="sweep_aligned"]
    if len(sweep)!=130 or not all(r["success"] for r in sweep):
        return []
    rows=[]
    for r in sweep:
        m=r["metrics"]
        ratio=max(m["max_stress_mpa"]/220,m["max_pch_tilt_deg"]/20,m["horizontal_offset_m"]/100)
        region="prohibited" if ratio>=1 else "caution" if ratio>=.8 else "safe"
        rows.append(dict(wave_height_m=r["config"]["wave_height"],wave_period_s=r["config"]["wave_period"],release_speed_mps=r["config"]["release_speed"],sigma_max_mpa=m["max_stress_mpa"],sigma95_mpa=m["stress_95pct_mpa"],max_pch_tilt_deg=m["max_pch_tilt_deg"],mean_pch_tilt_deg=m["pch_tilt_deg"],offset_m=m["horizontal_offset_m"],maximum_constraint_ratio=ratio,region=region))
    frame=pd.DataFrame(rows).sort_values(["release_speed_mps","wave_height_m"])
    dest=OUT/"operational_window";dest.mkdir(exist_ok=True)
    frame.to_csv(dest/"sweep_metrics_and_regions.csv",index=False)
    counts=frame.groupby(["wave_height_m","region"]).size().unstack(fill_value=0)
    counts.to_csv(dest/"region_counts_by_wave_height.csv")
    grids=[np.full((13,10),np.nan) for _ in range(3)]
    for r in sweep:
        j,i=r['meta']['j'],r['meta']['i']
        for grid,col in zip(grids,['max_stress_mpa','max_pch_tilt_deg','horizontal_offset_m']):
            grid[j,i]=r['metrics'][col]
    np.savez(dest/'sweep_results.npz',hs_grid=np.linspace(.5,5,10),vrel_grid=np.linspace(.2,1.4,13),sigma_grid=grids[0],theta_grid=grids[1],offset_grid=grids[2],wave_period_s=9.0,tilt_metric='full_history_maximum',incomplete=False)
    spec=importlib.util.spec_from_file_location('final_operational_window',ROOT/'scripts/visualization/plot_11_operational_window.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module._resolve_data_dir=lambda:dest
    module._resolve_output_dir=lambda:dest
    module.main()
    plt.gcf().savefig(dest/'fig_11_operational_window.png',dpi=180,bbox_inches='tight')
    plt.close('all')
    return frame.region.value_counts().to_dict()


def main():
    records=read_records()
    comparison=paired(records)
    ranks=lhs(records)
    mesh=mesh_summary(records)
    scalar_audits(records)
    window=operational_summary(records)
    pd.DataFrame([
        {k:r.get(k) for k in ('key','group','success','target_reached','runtime_s','error')}
        for r in records
    ]).to_csv(OUT/'run_status.csv',index=False)
    lines=["# R2 重算记录", "", "## Material Passport", "", "- Type: code-experiment results", "- Source: local cloned repository; no manuscript files edited", "- Status: computed outputs; manuscript/OrcaFlex consistency requires separate verification", "", "## 完成情况", ""]
    expected={"paired":6,"mesh":24,"rao":8,"lhs30_aligned":80,"sweep_aligned":130}
    for group in sorted(set(r["group"] for r in records)|set(expected)):
        rr=[r for r in records if r["group"]==group]
        if group in expected:
            lines.append(f"- {group}: {sum(r['success'] for r in rr)}/{expected[group]} 个计划工况成功；已有检查点 {len(rr)} 个。")
        else:
            lines.append(f"- {group}（诊断批次）: {sum(r['success'] for r in rr)}/{len(rr)} 个已保存工况成功。")
    lines += ["", "## 设置与解释", "", "- 主 EOM 增加结构绳材动量通量，插点时保持结构质量和离散总动量；附加质量未被当作进入的绳材。", "- default11 使用原代码 Tw=11 s；paper9 使用正文 Tw=9 s，两组均有同设置原/新算法对照。", "- lhs15_eom_only 沿用原 LHS 的 15 段和历史质量映射，仅改变 EOM。与归档 CSV 的比较不等价于证明归档代码版本一致。", "- lhs30_paper 使用同一组 80 个输入、30 段，并把 m_b 按 3:4 分配至 PCH 和工具串；因此与旧 LHS 的变化包含质量映射和离散变化，不能全归因于 EOM。", "- LHS 保留其原有 winch z=15 m；基准/作业窗口使用原默认 z=3.1 m。若正文要求统一该边界位置，需要先统一试验设计。", "- LHS 的 R_offset 与历史脚本一样使用终点瞬时偏移，另列 R_offset_mean；基准/收敛使用末段时间窗平均偏移。", "- bootstrap 为 1000 次配对行重采样，并非新增 1000 次动力仿真。方向项采用原脚本的 sin/cos 系数合成范数。", "- 作业窗口为 130 个实际动力仿真，输出间隔 0.5 s；插值不增加独立仿真样本，不使用解析 fallback。", "- 网格分析沿用原 growth_initial_length=0.05 m 和 Nref=80；并行运行中的求解墙钟时间受 CPU 争用影响。", "- 静态验证没有增长段或插点，不受这次新增动量通量/重映射影响；未用无关重跑替代动态验证。", "- 未取得 OrcaFlex 原始时程及完整基准输入，不能重画或重新认证 OrcaFlex 侧曲线及误差。", "- 不强制机械能守恒；节点重映射的质量/动量守恒不代表能量跳变为零。", "", "## 原/新 EOM 对照", "", "| 工况 | 指标 | 原算法 | 修正后 | 变化 (%) |", "|---|---|---:|---:|---:|"]
    if len(comparison):
        selected=["deployment_time_s","horizontal_offset_m","max_stress_mpa","stress_95pct_mpa","mean_top_tension_kn"]
        for r in comparison[comparison.metric.isin(selected)].itertuples():
            lines.append(f"| {r.case} | {r.metric} | {r.legacy:.6g} | {r.corrected:.6g} | {r.change_percent:+.4f} |")
    lines += ["", "## 需要替换/核对的稿件结果", "", "- 动态收敛图（稿件 Fig. 7–8）、Table 4 的参考值和 Table 6 的收敛阶。", "- 基准响应图（稿件 Fig. 10–16）及到达时间、偏移、倾角、张力与应力的正文数值。新图位于 figures/baseline_paper9。", "- 敏感性图（稿件 Fig. 17）及排序、回归 R²；先核对 15/30 段、实际载荷质量和 winch z 的设置。", "- 作业窗口图（稿件 Fig. 18）及安全/警戒/禁止区域的文字描述；新计算不保证保留旧阈值。", "- OrcaFlex Fig. 9 与 Table 7 的模型侧需要重新对齐相同输入和统计定义；不得只替换标量并沿用未核验曲线。", "- 摘要和结论中引用以上结果的数字与概括。", "", "## 复现", "", "运行：`python scripts/recompute_r2.py --workers 8`；汇总：`python scripts/summarize_r2.py`。每个检查点记录实际输入、输出间隔、源文件哈希、成功状态和耗时。旧稿件、旧图、旧结果不被覆盖。"]
    critical=["## 必须先处理的核验结果", "", "- 最终敏感性数据是 lhs30_aligned：30 段、绞车固定 z=3.10 m，并将采样 m_b 映射到实际载荷。lhs30_paper 这一历史命名文件夹实际是 z=15 m 的诊断批次，不能作为正文最终数据。", "- 原计划的 15 段整批对照由最终 30 段、z=3.10 m 的 LHS 替代；已获得的旧设置数据仅供诊断。", "- 新 EOM 的 N=30 应力分位值相对 N=80 仍差约 30%–31%，不支持旧稿‘应力误差小于 2%’的结论。原 EOM 的受控诊断也存在约 29%–35% 的差异。两者的共同差异不能归因于本次新增动量项。", "- 因此本轮结果可用于诊断和修订，但不能将旧应力收敛结论、全部旧验证误差及旧作业窗口文字直接保留为已复核结论。", "- 旧 Table 7 的偏移 67.78 m 与 70.44 m 相差 2.66 m，相对 OrcaFlex 值的误差约 3.78%，不是表中的 2.66%。", "- 旧 LHS 前 3 行的原算法抽查也未完全复现归档 CSV；详见 archived_lhs_reproduction_spotcheck.csv。", ""]
    critical += ["- 最终作业窗口是 sweep_aligned：周期 9 s，与 Section 3.4 的基准一致，姿态判据采用 Section 3.6 的全程最大倾角。此前 sweep 组的 11 s、平均倾角数据是未完成的历史设置诊断，不作为最终作业窗口。", ""]
    lines = [line.replace('`python scripts/recompute_r2.py --workers 8`','`python scripts/run_r2_paper.py --workers 8`') for line in lines]
    lines = [line.replace('N=30 相对误差 (%)','N=30 相对差值 (%)') for line in lines]
    lines = [('- 最终 LHS 使用 winch z=3.10 m；z=15 m 的已计算批次仅为设置诊断。' if line.startswith('- LHS 保留其原有 winch') else line) for line in lines]
    lines[lines.index("## 完成情况"):lines.index("## 完成情况")]=critical
    lines += ["", "## 网格与敏感性汇总", "", "| 工况 | 指标 | N=80 参考值 | N=30 相对误差 (%) |", "|---|---|---:|---:|"]
    for r in mesh:
        lines.append(f"| {r['scenario']} | {r['metric']} | {r['reference_value']:.6g} | {r['N30_error_percent']:.4f} |")
    lines += ["", "- 并行求解的墙钟时间受 CPU 争用影响；成本图不能作为独立的串行性能基准。", "- SRCC 列是 Spearman 秩相关，历史脚本将其变量名写为 SRRC；新三联对照图采用正确的 SRCC 标记。方向项仍为 sin/cos 相关或回归系数的合成范数。", "- RAO 诊断使用迎浪、基准工况和 ±20% 幅值扰动；该浪向下横摇响应为零，其零变化不说明其他浪向横摇无影响。", "- 作业窗口仅显示仿真覆盖的 H=0.5–5.0 m、v_rel=0.2–1.4 m/s，保持原工程阈值 220 MPa、20 deg、100 m；不在采样域外复制边界值。", "- dt_output 是结果采样间隔，不是 ODE 求解器的固定积分步长。", ""]
    for r in ranks:
        lines.append(f"- {r['group']} / {r['output']}: R²={r['R2']:.4f}; |SRC| 排序：{r['ranking']}。")
    if window:
        lines.append(f"- 作业窗口 130 个原始网格点的分区计数（不是连续面积比例）：{window}。")
        frame=pd.read_csv(OUT/'operational_window/sweep_metrics_and_regions.csv')
        design=frame[np.isclose(frame.wave_height_m,2.5)&np.isclose(frame.release_speed_mps,.6)].iloc[0]
        lines.append(
            f"- 设计点 H=2.5 m、v_rel=0.6 m/s、Tw=9 s：峰值名义轴向应力 "
            f"{design.sigma_max_mpa:.3f} MPa，σ95={design.sigma95_mpa:.3f} MPa，"
            f"全程最大 PCH 倾角 {design.max_pch_tilt_deg:.3f}°，末段平均偏移 "
            f"{design.offset_m:.3f} m，分区 {design.region}。该分区仍受应力网格依赖性限制。"
        )
    bootstrap=OUT/'lhs30_aligned/bootstrap_rank_stability.csv'
    if bootstrap.exists():
        boot=pd.read_csv(bootstrap)
        lines += ['', '## LHS 排名稳定性', '',
            '- 以下概率来自固定 80 行样本的 1000 次 bootstrap，不证明扩大样本量或独立 LHS 设计已经收敛。']
        for output in sa.OUTPUT_NAMES:
            leading=boot[boot.output==output].sort_values('top1_probability',ascending=False).iloc[0]
            lines.append(
                f"- {output}：最高首位概率参数 {leading.parameter}，"
                f"P(rank=1)={leading.top1_probability:.3f}；SRC 的经验 95% 区间 "
                f"[{leading.bootstrap_low:.3f}, {leading.bootstrap_high:.3f}]。"
            )
    archive_comparison=OUT/'lhs30_aligned/vs_archived_results.csv'
    if archive_comparison.exists():
        changes=pd.read_csv(archive_comparison)
        lines += ['', '## 最终 LHS 与旧归档数据', '',
            '- 该比较同时包含 EOM、15→30 段、实际载荷质量映射及绞车高度对齐；不能解释成 EOM 单项效应。旧归档版本亦未被完全复现。',
            '- 偏移沿用旧 LHS 的终点瞬时定义；窗口/基准的偏移是末段时间窗平均值。', '',
            '| 输出 | 变化中位数 (%) | 最小变化 (%) | 最大变化 (%) |',
            '|---|---:|---:|---:|']
        for output in sa.OUTPUT_NAMES:
            values=changes[output+'_change_pct']
            lines.append(f'| {output} | {values.median():+.3f} | {values.min():+.3f} | {values.max():+.3f} |')
    rao_path=OUT/'rao_amplitude_sensitivity.csv'
    if rao_path.exists():
        rao=pd.read_csv(rao_path)
        lines += ['', '## RAO 幅值扰动', '',
            '- 下列范围仅对应已运行的迎浪基准与 ±20% 幅值扰动，不是经船型数据校准的 RAO 不确定度范围。']
        for metric in ['max_stress_mpa','stress_95pct_mpa','horizontal_offset_m']:
            values=rao[rao.metric==metric].change_percent
            lines.append(f'- {metric}：相对基准变化 {values.min():+.3f}% 至 {values.max():+.3f}%。')
    lines += ['', '## 验证与图像', '',
        '- 变质量验证包含三维定速流入、恒外力的解析动量解，以及插点质量/线动量守恒测试。',
        '- 基准 PNG/SVG 使用同一 NPZ；应力时程保留全部保存采样点，统计值使用未滤波应力。滤波线仅供显示。',
        '- 峰值与最大倾角指保存时程的采样最大值；LHS 输出间隔 2 s，基准和窗口 0.5 s，本批未证明连续时间峰值或输出采样间隔已经收敛。',
        '- 基准张力图移除了无 ATC 对照时重复绘制的同一曲线。',
        '- 全部必需批次的数值与序列化核验结果见 output_audit.json；其 PASS 不等价于外部验证或应力网格无关。']
    lines += ['', '## 网格试验的可比性限制', '',
        '- 历史网格脚本的初始已下放段长为 (1500+(N-1)×0.05)/N，随 N 改变；因此初始载荷位置和已下放绳长也改变。上述差值是该脚本设置下的 N 敏感性，不能单独认定为纯空间截断误差。',
        '- N=80 仅是本批最细离散的比较参考，未证明其已经收敛。',
        '- 网格批次保留历史 growth_initial_length=0.05 m；工程基准、最终 LHS 和窗口使用 1.0 m。两者不能混写成完全相同的插点设置。',
        '- 若要重新给出严格的收敛阶，仍需固定初始物理状态、增长/插点规则和统计区间，重新设计空间及时间收敛试验。']
    lines += ["", "最终批次复现入口：`python scripts/run_r2_paper.py --workers 8`。输出一致性核验：`python scripts/audit_r2_outputs.py`。这不包含 OrcaFlex 软件侧的重建或复算。"]
    lines = [line.replace('N=30 相对误差 (%)','N=30 相对差值 (%)') for line in lines]
    lines = [line.replace('该分区仍受应力网格依赖性限制','该分区仍受离散设置敏感性及未证明应力收敛的限制') for line in lines]
    (OUT/"R2_RECOMPUTATION_REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("Wrote",OUT/"R2_RECOMPUTATION_REPORT.md",flush=True)


if __name__=="__main__":
    main()
