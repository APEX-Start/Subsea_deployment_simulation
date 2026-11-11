# R2 重算记录

## Material Passport

- Type: code-experiment results
- Source: local cloned repository; no manuscript files edited
- Status: computed outputs; manuscript/OrcaFlex consistency requires separate verification

## 必须先处理的核验结果

- 最终敏感性数据是 lhs30_aligned：30 段、绞车固定 z=3.10 m，并将采样 m_b 映射到实际载荷。lhs30_paper 这一历史命名文件夹实际是 z=15 m 的诊断批次，不能作为正文最终数据。
- 原计划的 15 段整批对照由最终 30 段、z=3.10 m 的 LHS 替代；已获得的旧设置数据仅供诊断。
- 新 EOM 的 N=30 应力分位值相对 N=80 仍差约 30%–31%，不支持旧稿‘应力误差小于 2%’的结论。原 EOM 的受控诊断也存在约 29%–35% 的差异。两者的共同差异不能归因于本次新增动量项。
- 因此本轮结果可用于诊断和修订，但不能将旧应力收敛结论、全部旧验证误差及旧作业窗口文字直接保留为已复核结论。
- 旧 Table 7 的偏移 67.78 m 与 70.44 m 相差 2.66 m，相对 OrcaFlex 值的误差约 3.78%，不是表中的 2.66%。
- 旧 LHS 前 3 行的原算法抽查也未完全复现归档 CSV；详见 archived_lhs_reproduction_spotcheck.csv。

- 最终作业窗口是 sweep_aligned：周期 9 s，与 Section 3.4 的基准一致，姿态判据采用 Section 3.6 的全程最大倾角。此前 sweep 组的 11 s、平均倾角数据是未完成的历史设置诊断，不作为最终作业窗口。

## 完成情况

- lhs15_legacy_spot（诊断批次）: 3/3 个已保存工况成功。
- lhs30_aligned: 80/80 个计划工况成功；已有检查点 80 个。
- lhs30_paper（诊断批次）: 80/80 个已保存工况成功。
- mesh: 24/24 个计划工况成功；已有检查点 24 个。
- mesh_legacy（诊断批次）: 6/6 个已保存工况成功。
- paired: 6/6 个计划工况成功；已有检查点 6 个。
- rao: 8/8 个计划工况成功；已有检查点 8 个。
- sweep（诊断批次）: 96/96 个已保存工况成功。
- sweep_aligned: 130/130 个计划工况成功；已有检查点 130 个。

## 设置与解释

- 主 EOM 增加结构绳材动量通量，插点时保持结构质量和离散总动量；附加质量未被当作进入的绳材。
- default11 使用原代码 Tw=11 s；paper9 使用正文 Tw=9 s，两组均有同设置原/新算法对照。
- lhs15_eom_only 沿用原 LHS 的 15 段和历史质量映射，仅改变 EOM。与归档 CSV 的比较不等价于证明归档代码版本一致。
- lhs30_paper 使用同一组 80 个输入、30 段，并把 m_b 按 3:4 分配至 PCH 和工具串；因此与旧 LHS 的变化包含质量映射和离散变化，不能全归因于 EOM。
- 最终 LHS 使用 winch z=3.10 m；z=15 m 的已计算批次仅为设置诊断。
- LHS 的 R_offset 与历史脚本一样使用终点瞬时偏移，另列 R_offset_mean；基准/收敛使用末段时间窗平均偏移。
- bootstrap 为 1000 次配对行重采样，并非新增 1000 次动力仿真。方向项采用原脚本的 sin/cos 系数合成范数。
- 作业窗口为 130 个实际动力仿真，输出间隔 0.5 s；插值不增加独立仿真样本，不使用解析 fallback。
- 网格分析沿用原 growth_initial_length=0.05 m 和 Nref=80；并行运行中的求解墙钟时间受 CPU 争用影响。
- 静态验证没有增长段或插点，不受这次新增动量通量/重映射影响；未用无关重跑替代动态验证。
- 未取得 OrcaFlex 原始时程及完整基准输入，不能重画或重新认证 OrcaFlex 侧曲线及误差。
- 不强制机械能守恒；节点重映射的质量/动量守恒不代表能量跳变为零。

## 原/新 EOM 对照

| 工况 | 指标 | 原算法 | 修正后 | 变化 (%) |
|---|---|---:|---:|---:|
| default11 | deployment_time_s | 2389.55 | 2389.55 | -0.0000 |
| default11 | horizontal_offset_m | 68.1729 | 68.1727 | -0.0002 |
| default11 | max_stress_mpa | 134.14 | 135.995 | +1.3831 |
| default11 | stress_95pct_mpa | 105.722 | 106.769 | +0.9903 |
| default11 | mean_top_tension_kn | 42.4423 | 42.1682 | -0.6458 |
| paper9 | deployment_time_s | 2389.42 | 2389.42 | -0.0000 |
| paper9 | horizontal_offset_m | 68.1564 | 68.1562 | -0.0002 |
| paper9 | max_stress_mpa | 143.441 | 142.286 | -0.8054 |
| paper9 | stress_95pct_mpa | 104.43 | 106.112 | +1.6109 |
| paper9 | mean_top_tension_kn | 42.7815 | 42.9872 | +0.4810 |
| case_b | deployment_time_s | 2389.66 | 2389.66 | -0.0000 |
| case_b | horizontal_offset_m | 68.1799 | 68.1766 | -0.0048 |
| case_b | max_stress_mpa | 168.498 | 159.948 | -5.0738 |
| case_b | stress_95pct_mpa | 122.989 | 108.929 | -11.4320 |
| case_b | mean_top_tension_kn | 43.9387 | 43.6121 | -0.7434 |

## 需要替换/核对的稿件结果

- 动态收敛图（稿件 Fig. 7–8）、Table 4 的参考值和 Table 6 的收敛阶。
- 基准响应图（稿件 Fig. 10–16）及到达时间、偏移、倾角、张力与应力的正文数值。新图位于 figures/baseline_paper9。
- 敏感性图（稿件 Fig. 17）及排序、回归 R²；先核对 15/30 段、实际载荷质量和 winch z 的设置。
- 作业窗口图（稿件 Fig. 18）及安全/警戒/禁止区域的文字描述；新计算不保证保留旧阈值。
- OrcaFlex Fig. 9 与 Table 7 的模型侧需要重新对齐相同输入和统计定义；不得只替换标量并沿用未核验曲线。
- 摘要和结论中引用以上结果的数字与概括。

## 复现

运行：`python scripts/run_r2_paper.py --workers 8`；汇总：`python scripts/summarize_r2.py`。每个检查点记录实际输入、输出间隔、源文件哈希、成功状态和耗时。旧稿件、旧图、旧结果不被覆盖。

## 网格与敏感性汇总

| 工况 | 指标 | N=80 参考值 | N=30 相对差值 (%) |
|---|---|---:|---:|
| case_a_slow_small_wave | deployment_time_s | 4801.65 | 2.3401 |
| case_a_slow_small_wave | horizontal_offset_m | 40.115 | 0.0744 |
| case_a_slow_small_wave | stress_95pct_mpa | 166.138 | 29.9341 |
| case_b_general | deployment_time_s | 2402.69 | 2.3339 |
| case_b_general | horizontal_offset_m | 68.6734 | 0.0094 |
| case_b_general | stress_95pct_mpa | 174.074 | 30.9892 |
| case_c_fast_large_wave | deployment_time_s | 1443.85 | 2.3501 |
| case_c_fast_large_wave | horizontal_offset_m | 103.662 | 0.7985 |
| case_c_fast_large_wave | stress_95pct_mpa | 166.756 | 31.2076 |

- 并行求解的墙钟时间受 CPU 争用影响；成本图不能作为独立的串行性能基准。
- SRCC 列是 Spearman 秩相关，历史脚本将其变量名写为 SRRC；新三联对照图采用正确的 SRCC 标记。方向项仍为 sin/cos 相关或回归系数的合成范数。
- RAO 诊断使用迎浪、基准工况和 ±20% 幅值扰动；该浪向下横摇响应为零，其零变化不说明其他浪向横摇无影响。
- 作业窗口仅显示仿真覆盖的 H=0.5–5.0 m、v_rel=0.2–1.4 m/s，保持原工程阈值 220 MPa、20 deg、100 m；不在采样域外复制边界值。
- dt_output 是结果采样间隔，不是 ODE 求解器的固定积分步长。

- lhs30_paper / T: R²=0.6512; |SRC| 排序：release_speed, wave_period, wave_amplitude, d, m_b, wave_direction, winch_offset_y, winch_offset_x。
- lhs30_paper / R_offset: R²=0.6738; |SRC| 排序：d, m_b, wave_amplitude, wave_direction, winch_offset_x, wave_period, release_speed, winch_offset_y。
- lhs30_paper / sigma_max: R²=0.8980; |SRC| 排序：wave_amplitude, wave_period, wave_direction, winch_offset_x, m_b, winch_offset_y, release_speed, d。
- lhs30_aligned / T: R²=0.6513; |SRC| 排序：release_speed, wave_period, wave_amplitude, d, m_b, wave_direction, winch_offset_y, winch_offset_x。
- lhs30_aligned / R_offset: R²=0.6447; |SRC| 排序：d, m_b, wave_amplitude, wave_direction, wave_period, release_speed, winch_offset_x, winch_offset_y。
- lhs30_aligned / sigma_max: R²=0.9082; |SRC| 排序：wave_amplitude, wave_period, winch_offset_x, wave_direction, m_b, release_speed, winch_offset_y, d。
- 作业窗口 130 个原始网格点的分区计数（不是连续面积比例）：{'prohibited': 69, 'safe': 38, 'caution': 23}。
- 设计点 H=2.5 m、v_rel=0.6 m/s、Tw=9 s：峰值名义轴向应力 195.222 MPa，σ95=135.813 MPa，全程最大 PCH 倾角 13.382°，末段平均偏移 68.162 m，分区 caution。该分区仍受离散设置敏感性及未证明应力收敛的限制。

## LHS 排名稳定性

- 以下概率来自固定 80 行样本的 1000 次 bootstrap，不证明扩大样本量或独立 LHS 设计已经收敛。
- T：最高首位概率参数 release_speed，P(rank=1)=1.000；SRC 的经验 95% 区间 [-0.865, -0.698]。
- R_offset：最高首位概率参数 d，P(rank=1)=0.702；SRC 的经验 95% 区间 [-0.829, -0.359]。
- sigma_max：最高首位概率参数 wave_amplitude，P(rank=1)=1.000；SRC 的经验 95% 区间 [0.800, 1.035]。

## 最终 LHS 与旧归档数据

- 该比较同时包含 EOM、15→30 段、实际载荷质量映射及绞车高度对齐；不能解释成 EOM 单项效应。旧归档版本亦未被完全复现。
- 偏移沿用旧 LHS 的终点瞬时定义；窗口/基准的偏移是末段时间窗平均值。

| 输出 | 变化中位数 (%) | 最小变化 (%) | 最大变化 (%) |
|---|---:|---:|---:|
| T | +3.705 | +3.438 | +10.123 |
| R_offset | -7.941 | -41.838 | +265.650 |
| sigma_max | +58.308 | -1.615 | +104.474 |

## RAO 幅值扰动

- 下列范围仅对应已运行的迎浪基准与 ±20% 幅值扰动，不是经船型数据校准的 RAO 不确定度范围。
- max_stress_mpa：相对基准变化 -6.458% 至 +14.786%。
- stress_95pct_mpa：相对基准变化 -5.025% 至 +8.148%。
- horizontal_offset_m：相对基准变化 -0.000% 至 +0.003%。

## 验证与图像

- 变质量验证包含三维定速流入、恒外力的解析动量解，以及插点质量/线动量守恒测试。
- 基准 PNG/SVG 使用同一 NPZ；应力时程保留全部保存采样点，统计值使用未滤波应力。滤波线仅供显示。
- 峰值与最大倾角指保存时程的采样最大值；LHS 输出间隔 2 s，基准和窗口 0.5 s，本批未证明连续时间峰值或输出采样间隔已经收敛。
- 基准张力图移除了无 ATC 对照时重复绘制的同一曲线。
- 全部必需批次的数值与序列化核验结果见 output_audit.json；其 PASS 不等价于外部验证或应力网格无关。

## 网格试验的可比性限制

- 历史网格脚本的初始已下放段长为 (1500+(N-1)×0.05)/N，随 N 改变；因此初始载荷位置和已下放绳长也改变。上述差值是该脚本设置下的 N 敏感性，不能单独认定为纯空间截断误差。
- N=80 仅是本批最细离散的比较参考，未证明其已经收敛。
- 网格批次保留历史 growth_initial_length=0.05 m；工程基准、最终 LHS 和窗口使用 1.0 m。两者不能混写成完全相同的插点设置。
- 若要重新给出严格的收敛阶，仍需固定初始物理状态、增长/插点规则和统计区间，重新设计空间及时间收敛试验。

最终批次复现入口：`python scripts/run_r2_paper.py --workers 8`。输出一致性核验：`python scripts/audit_r2_outputs.py`。这不包含 OrcaFlex 软件侧的重建或复算。

## 应力曲线补充诊断（2026-11-02）

- 两张曲线截图不能单独归因于 EOM。项目中的旧可视化 payload 为 Tw=11 s、输出间隔 0.2 s；正文基准配对为 Tw=9 s。旧绘图还曾将 12,457 个点稀疏到 400 点，本次图保留全部保存点。前后图的工况、采样和显示处理并不一致。
- 同一 Tw=9 s、N=30、相同输入和 0.5 s 输出间隔下，旧/新 EOM 的原始峰值应力为 143.441/142.286 MPa（−0.81%），σ95 为 104.430/106.112 MPa（+1.61%）；对应滤波曲线最大值为 130.328/139.362 MPa，显示滤波峰值对离散采样更敏感。
- 将同一配对诊断输出间隔改为 0.2 s 后，旧/新 EOM 的原始峰值为 146.551/144.380 MPa（−1.48%），σ95 为 107.442/107.808 MPa（+0.34%）。σ95 的 EOM 差异随输出采样间隔改变，现有结果不足以给出采样间隔无关的变化结论。这里的 dt_output 是保存/后处理间隔，不是自适应 ODE 积分步长。
- 两版同设置曲线都出现与逐段节点增加相对应的周期性尖峰/阶梯；更密输出仍保留此形态。因此该形态不是本次新加 EOM 独有，但它暴露了移动最大值指标对节点插入、段间最大值切换及采样的敏感性。不能据此直接称为真实连续缆绳应力，也不应仅用绘图平滑将其视为已解决。
- 同设置图保存在 `comparisons/paper9_stress_legacy_vs_corrected_same_settings.png`；采样间隔对照图保存在 `comparisons/paper9_stress_output_step_sensitivity.png`。在用作论文定量结论前，应使用固定物理深度/同一材料段的应力作追踪量，并完成输出采样间隔与节点插入瞬态的专门收敛核验。
