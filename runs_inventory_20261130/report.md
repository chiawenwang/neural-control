# runs/ 与 experiments/ 清理建议

本次仅盘点。完整 CSV 逐行覆盖全部 934 个目录，包含普通结果子目录、Git 跟踪数和全部引用边的独立清单。文件系统不提供 birth time 时，表中用目录名中的日期、批次日志或最早现存文件 mtime 标明时间依据。目录大小包含子目录，父子行不可相加。

| 目录 | 实验内容与结果 | 时间（PST） | 磁盘 | Git 跟踪文件 | 外部引用（示例） | 建议及理由 |
|---|---|---|---:|---:|---|---|
| experiments | 目录容器 | 2026-10-28 23:14:30 · 最早现存文件 mtime（创建时间未知） | 2.02 GiB | 0 | configs/task_path_peg_3d.yaml [默认名/动态输出目录]；configs/task_path_pegs2_3d.yaml [默认名/动态输出目录]；configs/task_shape_pegs_3d.yaml [默认名/动态输出目录]；configs/task_shape_weave_3d.yaml [默认名/动态输出目录]；另 1 条 | 按子目录处理。容器内混合用途，按子目录逐项保留。 |
| experiments/global_vs_local | 独立 T0–T5 全局规划/RRT 与局部控制实验，含 workspace 版本，不属于本次标记的 S2 对照。 | 2026-10-28 23:14:30 · 最早现存文件 mtime（创建时间未知） | 33.1 MiB | 0 | 未检出（动态构造另需核对） | 独立实验，保留。与本次 S2 全局规划对照或精确目标不同；P1/P2 实验输出待与论文归并副本核对。 |
| experiments/greedy_helix | 螺旋目标形状的启发式控制、分支和起手位置实验，独立探索。 | 2026-11-24 13:11:27 · 最早现存文件 mtime（创建时间未知） | 33.7 MiB | 0 | 未检出（动态构造另需核对） | 独立实验，保留。与本次 S2 全局规划对照或精确目标不同；P1/P2 实验输出待与论文归并副本核对。 |
| experiments/helix_turns | 螺旋圈数、左右参数和多种子扫描，独立探索。 | 2026-11-24 13:58:04 · 最早现存文件 mtime（创建时间未知） | 8.2 MiB | 0 | 未检出（动态构造另需核对） | 独立实验，保留。与本次 S2 全局规划对照或精确目标不同；P1/P2 实验输出待与论文归并副本核对。 |
| experiments/helix_turns_0.1 | 0.1 设定的螺旋圈数与各尺寸扫参，独立探索。 | 2026-11-24 14:00:44 · 最早现存文件 mtime（创建时间未知） | 153.0 MiB | 0 | 未检出（动态构造另需核对） | 独立实验，保留。与本次 S2 全局规划对照或精确目标不同；P1/P2 实验输出待与论文归并副本核对。 |
| experiments/helix_turns_fix | 螺旋修复版的对比重跑和日志，独立探索。 | 2026-11-24 16:20:52 · 最早现存文件 mtime（创建时间未知） | 24.5 MiB | 0 | 未检出（动态构造另需核对） | 独立实验，保留。与本次 S2 全局规划对照或精确目标不同；P1/P2 实验输出待与论文归并副本核对。 |
| experiments/path_peg_3d | P1 单 peg 路径跟踪的逐运行目录，兼有旧 P1 系列与后续 3D 路径研究的可能，核对后再精简。 | 2026-11-25 04:09:34 · 最早现存文件 mtime（创建时间未知） | 181.1 MiB | 0 | configs/task_path_peg_3d.yaml [默认名/动态输出目录] | 独立实验，保留。与本次 S2 全局规划对照或精确目标不同；P1/P2 实验输出待与论文归并副本核对。 |
| experiments/path_pegs2_3d | P2 双 peg 路径跟踪的逐运行目录，兼有旧 P2 系列与后续 3D 路径研究的可能，核对后再精简。 | 2026-11-25 12:52:25 · 最早现存文件 mtime（创建时间未知） | 151.0 MiB | 0 | configs/task_path_pegs2_3d.yaml [默认名/动态输出目录] | 独立实验，保留。与本次 S2 全局规划对照或精确目标不同；P1/P2 实验输出待与论文归并副本核对。 |
| experiments/path_tracking | 独立连续路径跟踪，包括正弦参考和局部/规划变体。 | 2026-10-31 02:23:30 · 最早现存文件 mtime（创建时间未知） | 66.3 MiB | 0 | 未检出（动态构造另需核对） | 独立实验，保留。与本次 S2 全局规划对照或精确目标不同；P1/P2 实验输出待与论文归并副本核对。 |
| experiments/pipe_90deg_3d | 独立三维 90° 管道路径跟踪和求解试验。 | 2026-11-16 16:07:53 · 最早现存文件 mtime（创建时间未知） | 2.9 MiB | 0 | 未检出（动态构造另需核对） | 独立实验，保留。与本次 S2 全局规划对照或精确目标不同；P1/P2 实验输出待与论文归并副本核对。 |
| experiments/pipe_90deg_3d_deep | 独立三维 90° 深管道跟踪试验。 | 2026-11-17 11:07:52 · 最早现存文件 mtime（创建时间未知） | 8.7 MiB | 0 | 未检出（动态构造另需核对） | 独立实验，保留。与本次 S2 全局规划对照或精确目标不同；P1/P2 实验输出待与论文归并副本核对。 |
| experiments/pipe_90deg_3d_deep_left | 独立三维 90° 左侧深管道跟踪试验。 | 2026-11-16 19:13:32 · 最早现存文件 mtime（创建时间未知） | 7.2 MiB | 0 | 未检出（动态构造另需核对） | 独立实验，保留。与本次 S2 全局规划对照或精确目标不同；P1/P2 实验输出待与论文归并副本核对。 |
| experiments/shape_formation | 早期多形状目标的控制器扫参及 GIF，非精确目标正式输入。；nv=21，目标 S1，任务 shape，终端 RMS 27.521 mm | 2026-11-16 08:23:36 · 最早现存文件 mtime（创建时间未知） | 28.9 MiB | 0 | 未检出（动态构造另需核对） | 核对后外置归档。可能含独有 GIF、运行配置或日志；正式归档不因目录名相同即可证明逐文件重复，不能直接整树删除。 |
| experiments/shape_pegs_3d | 多代 S1/P1 形状训练的逐运行档案，混有旧论文 P1、后续 S1、图和重跑版本。；nv=31，目标 P1，任务 shape | 2026-11-20 19:11:39 · 最早现存文件 mtime（创建时间未知） | 766.5 MiB | 0 | configs/task_shape_pegs_3d.yaml [默认名/动态输出目录] | 核对后外置归档。可能含独有 GIF、运行配置或日志；正式归档不因目录名相同即可证明逐文件重复，不能直接整树删除。 |
| experiments/shape_weave_3d | 多代 S2/W1 形状训练的逐运行档案，包括带 guard 的中间实验、复现信息和 GIF。；L=0.5 m，nv=31，目标 S2，任务 shape，终端 RMS 39.123 mm | 2026-11-25 01:29:23 · 最早现存文件 mtime（创建时间未知） | 542.1 MiB | 0 | configs/task_shape_weave_3d.yaml [默认名/动态输出目录] | 核对后外置归档。可能含独有 GIF、运行配置或日志；正式归档不因目录名相同即可证明逐文件重复，不能直接整树删除。 |
| experiments/target_check | S1 peg 任务初始/终止状态与未舍入参数的可行性抽查。 | 2026-11-20 18:44:16 · 最早现存文件 mtime（创建时间未知） | 5.5 MiB | 0 | scripts/fixtures/task_shape_pegs_3d.yaml [代码/配置/文档（检查是否运行时）] | 核对后外置归档。可能含独有 GIF、运行配置或日志；正式归档不因目录名相同即可证明逐文件重复，不能直接整树删除。 |
| experiments/tracking_peg_3d | 独立 3D 单 peg 跟踪实验和逐运行结果。 | 2026-11-17 11:48:08 · 最早现存文件 mtime（创建时间未知） | 51.9 MiB | 0 | 未检出（动态构造另需核对） | 独立实验，保留。与本次 S2 全局规划对照或精确目标不同；P1/P2 实验输出待与论文归并副本核对。 |
| runs | 目录容器 | 2026-11-24 21:13:38 · 最早现存文件 mtime（创建时间未知） | 3.02 GiB | 1664 | README.md [代码/配置/文档（检查是否运行时）]；configs/task_path_peg_3d.yaml [代码/配置/文档（检查是否运行时）]；configs/task_path_pegs2_3d.yaml [代码/配置/文档（检查是否运行时）]；paper_figures/fig08_accuracy.py [代码/配置/文档（检查是否运行时）]；另 492 条 | 按子目录处理。容器内混合用途，按子目录逐项保留。 |
| runs/exp1_0256_ablation_staging | 3D DER/规则目标开发期。0256 无障碍训练修复的暂停暂存产物，正式结果没有由此替换。 | 2026-11-29 12:39:28 · 最早现存文件 mtime（创建时间未知） | 12.0 MiB | 0 | 未检出（动态构造另需核对） | 外置归档后可删。仅阶段审查、复现材料或已复制到归档的暂存。保留此前未纳入正式批次的证据时优先压缩。 |
| runs/exp1_S2_correct_branch_prepared | 3D DER/规则目标开发期。沿成功设计运动扰动、正确分支、15–25 mm 的 0256 双场景输入暂存。 | 2026-11-29 12:39:28 · 最早现存文件 mtime（创建时间未知） | 960.0 KiB | 0 | runs/exp1_0256_ablation_staging/config/generate_S2_inits.py [目录内复现脚本]；runs/exp1_S2_three_leg_prepared/config/generate_S2_inits.py [目录内复现脚本]；runs/exp1_S2_three_leg_terminal_prepared/config/generate_S2_inits.py [目录内复现脚本]；runs/exp1_S2_two_leg_prepared/config/generate_S2_inits.py [目录内复现脚本]；另 4 条 | 外置归档后可删。仅阶段审查、复现材料或已复制到归档的暂存。保留此前未纳入正式批次的证据时优先压缩。 |
| runs/exp1_S2_elbow_audit | 3D DER/规则目标开发期。S2 水平再竖直的前一版路径诊断，记录基路径失败和归档试探分类。 | 2026-11-30 02:00:20 · 最早现存文件 mtime（创建时间未知） | 208.0 KiB | 0 | 未检出（动态构造另需核对） | 外置归档后可删。仅阶段审查、复现材料或已复制到归档的暂存。保留此前未纳入正式批次的证据时优先压缩。 |
| runs/exp1_S2_gap_prepared | 3D DER/规则目标开发期。S2 直线和设计路线的 α 插值扫描及 2319 初始化暂存。 | 2026-11-29 10:31:29 · 最早现存文件 mtime（创建时间未知） | 488.0 KiB | 0 | 未检出（动态构造另需核对） | 外置归档后可删。仅阶段审查、复现材料或已复制到归档的暂存。保留此前未纳入正式批次的证据时优先压缩。 |
| runs/exp1_S2_keepout_audit | 3D DER/规则目标开发期。S2 四分之一向右、法向偏 15 mm 的折线路径；34 mm 禁入区、起始轨迹和 S1 归档核验。 | 2026-11-29 10:31:29 · 最早现存文件 mtime（创建时间未知） | 660.0 KiB | 0 | 未检出（动态构造另需核对） | 外置归档后可删。仅阶段审查、复现材料或已复制到归档的暂存。保留此前未纳入正式批次的证据时优先压缩。 |
| runs/exp1_S2_midpoint_audit | 3D DER/规则目标开发期。S2 圆心中点直线路径、种子生成和既有方法的分支/线搜索诊断。 | 2026-11-29 10:31:29 · 最早现存文件 mtime（创建时间未知） | 672.0 KiB | 0 | 未检出（动态构造另需核对） | 外置归档后可删。仅阶段审查、复现材料或已复制到归档的暂存。保留此前未纳入正式批次的证据时优先压缩。 |
| runs/exp1_S2_offset15_audit | 3D DER/规则目标开发期。S2 法向偏 15 mm 的早期直线路径及 Newton、能量下降、tunneling 回放样本。 | 2026-11-30 01:49:29 · 最早现存文件 mtime（创建时间未知） | 220.0 KiB | 0 | 未检出（动态构造另需核对） | 外置归档后可删。仅阶段审查、复现材料或已复制到归档的暂存。保留此前未纳入正式批次的证据时优先压缩。 |
| runs/exp1_S2_three_leg_prepared | 3D DER/规则目标开发期。第三段走到中途的 0804 初始化和基础路径暂存。 | 2026-11-29 12:39:28 · 最早现存文件 mtime（创建时间未知） | 716.0 KiB | 0 | 未检出（动态构造另需核对） | 外置归档后可删。仅阶段审查、复现材料或已复制到归档的暂存。保留此前未纳入正式批次的证据时优先压缩。 |
| runs/exp1_S2_three_leg_terminal_prepared | 3D DER/规则目标开发期。第三段到共用终止位姿的 0855 初始化和基路径暂存；精确目标输入已经固化。 | 2026-11-29 12:39:28 · 最早现存文件 mtime（创建时间未知） | 716.0 KiB | 0 | 未检出（动态构造另需核对） | 外置归档后可删。仅阶段审查、复现材料或已复制到归档的暂存。保留此前未纳入正式批次的证据时优先压缩。 |
| runs/exp1_S2_two_leg_prepared | 3D DER/规则目标开发期。匀速两段到 B 的 0746 初始化，以及 0256 夹爪早段统计。 | 2026-11-29 12:39:28 · 最早现存文件 mtime（创建时间未知） | 724.0 KiB | 0 | 未检出（动态构造另需核对） | 外置归档后可删。仅阶段审查、复现材料或已复制到归档的暂存。保留此前未纳入正式批次的证据时优先压缩。 |
| runs/exp1_S2_via60_audit | 3D DER/规则目标开发期。经第 60 步夹爪位姿再到共用终止位姿的 2356 基础路径及种子审查。 | 2026-11-29 10:31:29 · 最早现存文件 mtime（创建时间未知） | 620.0 KiB | 0 | 未检出（动态构造另需核对） | 外置归档后可删。仅阶段审查、复现材料或已复制到归档的暂存。保留此前未纳入正式批次的证据时优先压缩。 |
| runs/exp1_S_20261129-1321_global_planner_baseline | 3D DER n31 规则目标 S1/S2。终点位姿方向的 70% 直线路径加扰动，初始化留在错误侧。S2 成功 0/51，终态目标侧 0/51，最佳 RMS 30.984 mm。 | 2026-11-29 13:21 · 目录名的实验时间 | 324.0 MiB | 1632 | runs/exp1_S2_correct_branch_prepared/config/task_shape_pegs_3d.yaml [归档配置（检查字段是否为输入）]（至少一条原路径失效）；runs/exp1_S2_gap_prepared/config/task_shape_pegs_3d.yaml [归档配置（检查字段是否为输入）]（至少一条原路径失效）；runs/exp1_S2_gap_prepared/config/task_shape_weave_3d.yaml [归档配置（检查字段是否为输入）]（至少一条原路径失效）；runs/exp1_S2_keepout_audit/prepared/config/task_shape_pegs_3d.yaml [归档配置（检查字段是否为输入）]（至少一条原路径失效）；另 456 条 | 正式对照。最直接的错误侧局部优化对照，且是后续 S1 数据出处。 |
| runs/exp1_S_20261129-2319 | 3D DER n31 规则目标 S1/S2。从 70% 直线到成功设计运动的逐步插值，基路径 α=0.30，留在错误侧。S2 成功 0/51，终态目标侧 0/51，最佳 RMS 30.984 mm。 | 2026-11-29 23:19 · 目录名的实验时间 | 296.3 MiB | 0 | runs/exp1_S2_midpoint_audit/prepared/config/task_shape_weave_3d.yaml [归档配置（检查字段是否为输入）]；runs/exp1_S2_via60_audit/prepared/config/task_shape_weave_3d.yaml [归档配置（检查字段是否为输入）]；runs/exp1_S_20261129-2356/copied_s1.json [批次来源/文档]；runs/exp1_S_20261129-2356/summary.md [批次来源/文档] | 外置归档后可删。0 成功且 0 个目标侧终态，与主对照结论相同，保留 α 扫描和结果可追溯。 |
| runs/exp1_S_20261129-2356 | 3D DER n31 规则目标 S1/S2。两段直线经设计第 60 步的夹爪位姿，再到共用终止位姿。S2 成功 29/51，终态目标侧 49/51，最佳 RMS 0.440 mm。 | 2026-11-29 23:56 · 目录名的实验时间 | 314.4 MiB | 0 | runs/exp1_S_20261130-0113/copied_s1.json [批次来源/文档]；runs/exp1_S_20261130-0113/summary.md [批次来源/文档] | 正式对照。有效代表“提供穿隙路线”的对照。它比较局部优化对规划提示的依赖。 |
| runs/exp1_S_20261130-0113 | 3D DER n31 规则目标 S1/S2。直线走到投影后的两 peg 圆心中点，原先的向右偏移被投影抵消。S2 成功 7/51，终态目标侧 10/51，最佳 RMS 0.452 mm。 | 2026-11-30 01:13 · 目录名的实验时间 | 314.8 MiB | 0 | runs/exp1_S2_keepout_audit/prepared/config/task_shape_weave_3d.yaml [归档配置（检查字段是否为输入）]；runs/exp1_S_20261130-0221/copied_s1.json [批次来源/文档]；runs/exp1_S_20261130-0221/summary.md [批次来源/文档] | 外置归档后可删。中点构造偏离当时意图，7 个成功可作为探索记录；0221 的 S1 复制来源仍可追溯。 |
| runs/exp1_S_20261130-0221 | 3D DER n31 规则目标 S1/S2。先水平后竖直，到中点向右四分之一并向目标侧偏 15 mm 的位置。S2 成功 0/51，终态目标侧 4/51，最佳 RMS 17.732 mm。 | 2026-11-30 02:21 · 目录名的实验时间 | 293.0 MiB | 0 | runs/exp1_0256_ablation_staging/config/generate_S2_inits.py [目录内复现脚本]；runs/exp1_S2_correct_branch_prepared/config/task_shape_weave_3d.yaml [归档配置（检查字段是否为输入）]；runs/exp1_S2_three_leg_prepared/config/generate_S2_inits.py [目录内复现脚本]；runs/exp1_S2_three_leg_terminal_prepared/config/generate_S2_inits.py [目录内复现脚本]；另 14 条 | 可选正式对照。最早带 34 mm 禁入区的错误侧/近隙失败对照，建议作为 1321 的规则敏感性补充保留。 |
| runs/exp1_S_20261130-0256 | 3D DER n31 规则目标 S1/S2。在成功设计运动上扰动，初始目标侧，1 mm 穿透上限；多批 S1 的直接来源。S2 成功 32/51，终态目标侧 50/51，最佳 RMS 0.432 mm。 | 2026-11-30 02:56 · 目录名的实验时间 | 269.6 MiB | 0 | runs/exp1_S2_three_leg_prepared/config/task_shape_pegs_3d.yaml [归档配置（检查字段是否为输入）]；runs/exp1_S2_three_leg_terminal_prepared/config/task_shape_pegs_3d.yaml [归档配置（检查字段是否为输入）]；runs/exp1_S2_two_leg_prepared/config/task_shape_pegs_3d.yaml [归档配置（检查字段是否为输入）]；runs/exp1_S2_two_leg_prepared/config/task_shape_weave_3d.yaml [归档配置（检查字段是否为输入）]；另 345 条 | 外置归档后可删。精确目标采用新独立输入。此批是历史结果/复制来源，移动前须保全 provenance，见依赖段。 |
| runs/exp1_S_20261130-0746 | 3D DER n31 规则目标 S1/S2。两段匀速到 B，夹持端已穿隙，杆尚未到右 peg；第一段去除停留。S2 成功 0/51，终态目标侧 4/51，最佳 RMS 16.197 mm。 | 2026-11-30 07:46 · 目录名的实验时间 | 247.1 MiB | 0 | runs/exp1_S2_three_leg_prepared/config/task_shape_weave_3d.yaml [归档配置（检查字段是否为输入）] | 外置归档后可删。精确目标采用新独立输入。此批是历史结果/复制来源，移动前须保全 provenance，见依赖段。 |
| runs/exp1_S_20261130-0804 | 3D DER n31 规则目标 S1/S2。三段匀速，第三段只走向终止位姿的一半；目标侧保留率提高。S2 成功 5/51，终态目标侧 45/51，最佳 RMS 0.423 mm。 | 2026-11-30 08:04 · 目录名的实验时间 | 272.3 MiB | 0 | runs/exp1_S2_three_leg_terminal_prepared/config/task_shape_weave_3d.yaml [归档配置（检查字段是否为输入）] | 外置归档后可删。精确目标采用新独立输入。此批是历史结果/复制来源，移动前须保全 provenance，见依赖段。 |
| runs/exp1_S_20261130-0855 | 3D DER n31 规则目标 S1/S2。三段匀速直达共用终止位姿；精确目标新输入继承本批路线、扰动和场景配置。S2 成功 20/51，终态目标侧 50/51，最佳 RMS 0.461 mm。 | 2026-11-30 08:55 · 目录名的实验时间 | 295.2 MiB | 0 | 未检出（动态构造另需核对） | 外置归档后可删。精确目标采用新独立输入。此批是历史结果/复制来源，移动前须保全 provenance，见依赖段。 |
| runs/exp1_S_exact_prepared | 3D DER n31 精确终形共用目标，S1 沿用、S2 三段加扰动及形态校验，正式输入。 | 2026-11-29 13:15:23 · 最早现存文件 mtime（创建时间未知） | 3.0 MiB | 0 | scripts/run_exp1.sh [代码/配置/文档（检查是否运行时）] | 保留。启动脚本默认输入。 |
| runs/exp1_v1_comparison | 旧 2008 约化模型与 3D DER 规则目标 v1 的收敛、拟合地板及 H1 对比和复现脚本。 | 2026-11-29 12:55:27 · 最早现存文件 mtime（创建时间未知） | 3.0 MiB | 0 | 未检出（动态构造另需核对） | 外置归档后可删。仅阶段审查、复现材料或已复制到归档的暂存。保留此前未纳入正式批次的证据时优先压缩。 |
| runs/n31 | 目录容器 | 2026-11-28 16:08:36 · 最早现存文件 mtime（创建时间未知） | 286.7 MiB | 32 | README.md [代码/配置/文档（检查是否运行时）]；configs/task_path_peg_3d.yaml [代码/配置/文档（检查是否运行时）]；configs/task_path_pegs2_3d.yaml [代码/配置/文档（检查是否运行时）]；scripts/exp1_batch.py [默认名/动态输出目录]；另 307 条 | 按子目录处理。容器内混合用途，按子目录逐项保留。 |
| runs/n31/P1 | 3D DER nv=31 的 P1 单 peg 路径跟踪，逐步参考路径目标，包含独立 P 任务结果和已跟踪目标。 | 2026-11-28 16:08:36 · 最早现存文件 mtime（创建时间未知） | 276.0 KiB | 3 | configs/task_path_peg_3d.yaml [代码/配置/文档（检查是否运行时）]；scripts/run_path_batch.sh [代码/配置/文档（检查是否运行时）]；scripts/train_path.py [代码/配置/文档（检查是否运行时）] | 保留。已跟踪 P 目标及独立跟踪数据。 |
| runs/n31/P2 | 3D DER nv=31 的 P2 双 peg 路径跟踪，逐步参考路径目标，包含独立 P 任务结果和已跟踪目标。 | 2026-11-28 16:12:48 · 最早现存文件 mtime（创建时间未知） | 296.0 KiB | 3 | configs/task_path_pegs2_3d.yaml [代码/配置/文档（检查是否运行时）]；scripts/run_path_batch.sh [代码/配置/文档（检查是否运行时）]；scripts/train_path.py [代码/配置/文档（检查是否运行时）] | 保留。已跟踪 P 目标及独立跟踪数据。 |
| runs/n31/S1 | 3D DER nv=31 的早期 S1 规则目标和扰动初始化，包含部分旧批结果和已跟踪输入。；L=0.5 m，nv=31，目标 S1，任务 shape，终端 RMS 0.873 mm | 2026-11-28 16:08:36 · 最早现存文件 mtime（创建时间未知） | 40.6 MiB | 13 | README.md [代码/配置/文档（检查是否运行时）]；scripts/run_shape_batch.sh [代码/配置/文档（检查是否运行时）]；scripts/train_shape.py [代码/配置/文档（检查是否运行时）]；experiments/shape_pegs_3d/runs/20261129-094954-S1_net_proxy_adam_smoke_proxy_adam_s0/S1_net_proxy_adam_smoke_proxy_adam_s0.json [归档元数据/日志]；另 233 条 | 仅清 untracked。保留 Git 已跟踪 targets/inits；其他旧训练输出可外置。默认旧绘图入口仍指这里。 |
| runs/n31/S2 | 3D DER nv=31 的早期 S2 规则目标和扰动初始化，包含部分旧批结果和已跟踪输入。；L=0.5 m，nv=31，目标 S2，任务 shape，终端 RMS 0.855 mm | 2026-11-28 16:09:41 · 最早现存文件 mtime（创建时间未知） | 41.9 MiB | 13 | scripts/run_shape_batch.sh [代码/配置/文档（检查是否运行时）]；scripts/train_shape.py [代码/配置/文档（检查是否运行时）]；experiments/shape_pegs_3d/runs/20261129-094954-S1_net_proxy_adam_smoke_proxy_adam_s0/S1_net_proxy_adam_smoke_proxy_adam_s0.json [归档元数据/日志]；experiments/shape_pegs_3d/runs/20261129-094954-S1_net_proxy_lbfgs_smoke_proxy_lbfgs_s0/S1_net_proxy_lbfgs_smoke_proxy_lbfgs_s0.json [归档元数据/日志]；另 232 条 | 仅清 untracked。保留 Git 已跟踪 targets/inits；其他旧训练输出可外置。默认旧绘图入口仍指这里。 |
| runs/n31/exp1_batch | 早期 n31 S1/S2 规则目标批次的任务账本、日志和汇总。 | 2026-11-29 10:50:11 · 最早现存文件 mtime（创建时间未知） | 556.0 KiB | 0 | 未检出（动态构造另需核对） | 外置归档后可删。设计、提速、烟测或派生材料；如仍需复现旧结果，先压缩并更新旧工具默认值。 |
| runs/n31/exp1_comparison | 早期 n31 S1/S2 规则目标批次的派生对比文件。 | 2026-11-29 12:13:30 · 最早现存文件 mtime（创建时间未知） | 64.0 KiB | 0 | 未检出（动态构造另需核对） | 外置归档后可删。设计、提速、烟测或派生材料；如仍需复现旧结果，先压缩并更新旧工具默认值。 |
| runs/n31/exp1_gifs | 早期 n31 S1/S2 规则目标批次的 GIF 导出，原状态在运行 NPZ 中。 | 2026-11-29 12:08:51 · 最早现存文件 mtime（创建时间未知） | 145.4 MiB | 0 | scripts/render_exp1_gifs.py [代码/配置/文档（检查是否运行时）] | 外置归档后可删。设计、提速、烟测或派生材料；如仍需复现旧结果，先压缩并更新旧工具默认值。 |
| runs/n31/exp1_perf | n31 S1/S2 的组装/continuation 提速与 Adam 学习率扫描，保留过往选参依据。 | 2026-11-29 09:17:34 · 最早现存文件 mtime（创建时间未知） | 5.0 MiB | 0 | experiments/shape_pegs_3d/runs/20261129-103329-S1_net_proxy_adam_lr0.0001_s0/S1_net_proxy_adam_lr0.0001_s0.json [归档元数据/日志]；experiments/shape_pegs_3d/runs/20261129-103329-S1_net_proxy_adam_lr0.0001_s0/meta.json [归档元数据/日志]；experiments/shape_pegs_3d/runs/20261129-103329-S1_net_proxy_adam_lr0.0003_s0/S1_net_proxy_adam_lr0.0003_s0.json [归档元数据/日志]；experiments/shape_pegs_3d/runs/20261129-103329-S1_net_proxy_adam_lr0.0003_s0/meta.json [归档元数据/日志]；另 6 条 | 外置归档后可删。设计、提速、烟测或派生材料；如仍需复现旧结果，先压缩并更新旧工具默认值。 |
| runs/n31/shape_deeper_review | 3D DER n31 S1/S2 加深 peg 接触的设计扫描、051-06 等候选与烟测。 | 2026-11-29 12:09:42 · 最早现存文件 mtime（创建时间未知） | 24.4 MiB | 0 | experiments/shape_weave_3d/S2_endpose20_state_lbfgs_guard_s0.json [归档元数据/日志]；experiments/shape_weave_3d/S2_endpose20_state_lbfgs_s0.json [归档元数据/日志]；experiments/shape_weave_3d/S2_endpose20aimed_state_none_guard_s0.json [归档元数据/日志]；experiments/shape_weave_3d/S2_endpose20aimed_state_none_s0.json [归档元数据/日志]；另 19 条 | 外置归档后可删。设计、提速、烟测或派生材料；如仍需复现旧结果，先压缩并更新旧工具默认值。 |
| runs/n31/shape_design_3d_terminal | 3D DER n31 S1/S2 的 3D 大幅 S 形终止几何和规则曲线拟合扫描，包括候选 47。 | 2026-11-29 08:55:06 · 最早现存文件 mtime（创建时间未知） | 932.0 KiB | 0 | 未检出（动态构造另需核对） | 外置归档后可删。设计、提速、烟测或派生材料；如仍需复现旧结果，先压缩并更新旧工具默认值。 |
| runs/n31/shape_design_review | 3D DER n31 S1/S2 规则目标早期候选、运动和判据审查。 | 2026-11-29 08:27:29 · 最早现存文件 mtime（创建时间未知） | 1.3 MiB | 0 | 未检出（动态构造另需核对） | 外置归档后可删。设计、提速、烟测或派生材料；如仍需复现旧结果，先压缩并更新旧工具默认值。 |
| runs/n31/shape_exp1_gate1 | 3D DER n31 S1/S2 运动设计第一阶段验证数据。 | 2026-11-29 09:12:42 · 最早现存文件 mtime（创建时间未知） | 1.2 MiB | 0 | 未检出（动态构造另需核对） | 外置归档后可删。设计、提速、烟测或派生材料；如仍需复现旧结果，先压缩并更新旧工具默认值。 |
| runs/n31/shape_exp1_gate2 | 3D DER n31 S1/S2 的规则目标、种子初始化及网络拟合验证暂存。 | 2026-11-29 09:21:00 · 最早现存文件 mtime（创建时间未知） | 48.0 KiB | 0 | 未检出（动态构造另需核对） | 外置归档后可删。设计、提速、烟测或派生材料；如仍需复现旧结果，先压缩并更新旧工具默认值。 |
| runs/n31/shape_exp1_smoke | 3D DER n31 规则目标初期各方法小预算烟测。 | 2026-11-29 09:17:34 · 最早现存文件 mtime（创建时间未知） | 9.4 MiB | 0 | experiments/shape_pegs_3d/runs/20261129-094954-S1_net_proxy_adam_smoke_proxy_adam_s0/S1_net_proxy_adam_smoke_proxy_adam_s0.json [归档元数据/日志]；experiments/shape_pegs_3d/runs/20261129-094954-S1_net_proxy_adam_smoke_proxy_adam_s0/meta.json [归档元数据/日志]；experiments/shape_pegs_3d/runs/20261129-094954-S1_net_proxy_lbfgs_smoke_proxy_lbfgs_s0/S1_net_proxy_lbfgs_smoke_proxy_lbfgs_s0.json [归档元数据/日志]；experiments/shape_pegs_3d/runs/20261129-094954-S1_net_proxy_lbfgs_smoke_proxy_lbfgs_s0/meta.json [归档元数据/日志]；另 25 条 | 外置归档后可删。设计、提速、烟测或派生材料；如仍需复现旧结果，先压缩并更新旧工具默认值。 |
| runs/n31/shape_exp1_smoke_no_w | 3D DER n31 规则目标、W record 的小预算烟测。 | 2026-11-29 09:17:34 · 最早现存文件 mtime（创建时间未知） | 15.5 MiB | 0 | experiments/shape_pegs_3d/runs/20261129-095428-S1_net_proxy_adam_smoke_proxy_adam_s0/S1_net_proxy_adam_smoke_proxy_adam_s0.json [归档元数据/日志]；experiments/shape_pegs_3d/runs/20261129-095428-S1_net_proxy_adam_smoke_proxy_adam_s0/meta.json [归档元数据/日志]；experiments/shape_pegs_3d/runs/20261129-095428-S1_net_proxy_lbfgs_smoke_proxy_lbfgs_s0/S1_net_proxy_lbfgs_smoke_proxy_lbfgs_s0.json [归档元数据/日志]；experiments/shape_pegs_3d/runs/20261129-095428-S1_net_proxy_lbfgs_smoke_proxy_lbfgs_s0/meta.json [归档元数据/日志]；另 36 条 | 外置归档后可删。设计、提速、烟测或派生材料；如仍需复现旧结果，先压缩并更新旧工具默认值。 |
| runs/path_p1 | 2008 约化杆，1 m，旧 P1 单 peg 路径跟踪，设计 rollout 逐步参考，论文跟踪基线。；nv=51，目标 P1，任务 path，终端 RMS 16.892 mm | 2026-11-25 04:04:45 · 最早现存文件 mtime（创建时间未知） | 42.9 MiB | 0 | paper_figures/fig08_accuracy.py [代码/配置/文档（检查是否运行时）]；paper_figures/fig09_sim_results.py [代码/配置/文档（检查是否运行时）]；path-p1-p2.patch [代码/配置/文档（检查是否运行时）]；scripts/fixtures/task_path_peg_3d.yaml [代码/配置/文档（检查是否运行时）]；另 35 条 | 保留并合并。论文 Fig. 8/9 输入，需要同步改路径。 |
| runs/path_p2 | 2008 约化杆，1 m，旧 P2 双 peg 路径跟踪，设计 rollout 逐步参考，论文跟踪基线。；nv=51，目标 P2，任务 path，终端 RMS 14.195 mm | 2026-11-25 12:48:02 · 最早现存文件 mtime（创建时间未知） | 43.2 MiB | 0 | paper_figures/fig08_accuracy.py [代码/配置/文档（检查是否运行时）]；paper_figures/fig09_sim_results.py [代码/配置/文档（检查是否运行时）]；path-p1-p2.patch [代码/配置/文档（检查是否运行时）]；experiments/path_pegs2_3d/runs/20261125-125225-P2_net_state_adam_s2/meta.json [归档元数据/日志]；另 34 条 | 保留并合并。论文 Fig. 8/9 输入，需要同步改路径。 |
| runs/shape_p1 | 2008 约化杆，1 m，旧 S1/P1，设计 rollout 终形，沿设计扰动初始化，论文形状形成基线。；nv=31，目标 P1，任务 shape，终端 RMS 0.064 mm | 2026-11-24 21:18:55 · 最早现存文件 mtime（创建时间未知） | 31.1 MiB | 0 | paper_figures/fig08_accuracy.py [代码/配置/文档（检查是否运行时）]；paper_figures/fig09_sim_results.py [代码/配置/文档（检查是否运行时）]；runs/exp1_v1_comparison/reproduce_analysis.py [目录内复现脚本]；experiments/shape_pegs_3d/runs/20261124-212100-P1_net_state_adam_s0/meta.json [归档元数据/日志]；另 49 条 | 保留并合并。论文 Fig. 8/9 输入，需要同步改路径。 |
| runs/shape_w1 | 2008 约化杆，1 m，旧 S2/W1，设计 rollout 终形，沿设计扰动初始化，论文穿绕基线。；nv=31，目标 W1，任务 shape，终端 RMS 0.088 mm | 2026-11-25 01:23:00 · 最早现存文件 mtime（创建时间未知） | 28.1 MiB | 0 | paper_figures/fig08_accuracy.py [代码/配置/文档（检查是否运行时）]；paper_figures/fig09_sim_results.py [代码/配置/文档（检查是否运行时）]；runs/exp1_v1_comparison/reproduce_analysis.py [目录内复现脚本]；experiments/shape_weave_3d/runs/20261125-012923-W1_net_state_adam_s0/meta.json [归档元数据/日志]；另 49 条 | 保留并合并。论文 Fig. 8/9 输入，需要同步改路径。 |
| runs/smoke | 3D DER/规则目标开发期。早期形状任务的小预算训练、目标、初始化和梯度烟测。具体模型以运行元数据为准。；nv=31，目标 P1，任务 shape，终端 RMS 27.026 mm | 2026-11-24 21:13:38 · 最早现存文件 mtime（创建时间未知） | 5.8 MiB | 0 | path-p1-p2.patch [代码/配置/文档（检查是否运行时）]；experiments/shape_pegs_3d/runs/20261124-211538-P1_rates_state_lbfgs_s0/meta.json [归档元数据/日志]；experiments/shape_pegs_3d/runs/20261124-211605-P1_net_proxy_adam_s0/meta.json [归档元数据/日志]；experiments/shape_pegs_3d/runs/20261124-211605-P1_net_proxy_lbfgs_s0/meta.json [归档元数据/日志]；另 7 条 | 外置归档后可删。仅阶段审查、复现材料或已复制到归档的暂存。保留此前未纳入正式批次的证据时优先压缩。 |

## 空间估算

| 范围 | 文件数 | 预计释放磁盘 | 预计 gzip -3 归档 |
|---|---:|---:|---:|
| 拟清理 runs/（保留三个正式或可选对照、排除已跟踪项） | 12471 | 1.96 GiB | 1.70 GiB |
| 核对后可外置的四个 experiments/ 树 | 4842 | 1.31 GiB | 1.25 GiB |

估算对文件硬链接去重，排除 Git 已跟踪文件和已保留树共享的文件块。不含目录元数据的少量额外开销，不会缩小 Git 对象库。压缩体积按扩展名和体积分层抽样，基于文件级 gzip -3 比率；tar 实际压缩率可能略不同。

## 归并、依赖和选择

### 旧论文实验

建议保留原四个目录名作为子目录，合并为 `runs/exp0_original_2008/{shape_p1,shape_w1,path_p1,path_p2}/`。四棵树合计约 145.3 MiB，归并本身基本不释放空间。批准移动后同步处理：

| 引用 | 更新内容 |
|---|---|
| `paper_figures/fig08_accuracy.py` | 四个 H1 检查 JSON 的路径，以及模块说明中的同名路径。 |
| `paper_figures/fig09_sim_results.py` | 四个 `run=` 输入目录。 |
| `scripts/fixtures/task_path_peg_3d.yaml` | 旧 P1 的示例调用。 |
| `path-p1-p2.patch` | 历史补丁包含旧示例调用。保留历史原文时，给补丁加一条路径迁移说明即可；它不是运行时读取方。 |
| `runs/exp1_v1_comparison/reproduce_analysis.py` | 保留此复现脚本时，把旧论文目录映射指向归并路径。该脚本另有已缺失的早期 v1 归档路径。 |

`runs/` 根部的 `shape_p1_batch.log`、`shape_w1_batch.log`、`path_p2_batch.log` 是独立文件，建议随各自旧实验归并。它们未计入删除体积。

### 全局规划对照

建议把 1321 作为必留的错误侧对照，把 2356 作为路线提示对照。0221 可作 34 mm 禁入区下从近隙初始化出发的补充对照，统计空间时按保留计算。2319 和 0113 建议只保留仓库外的归档。0221 当时穿透只记录，不能与后续设 1 mm 穿透上限的批次直接归为同一协议。

### 删除前需处理的引用

- **1321 的旧目录名。** 主对照以及若干继承其 S1 的归档配置仍写着 `runs/exp1_S_20261129-1321/config/…`，实际文件目前位于后缀为 `_global_planner_baseline` 的目录。直接使用旧配置重放前，应重定位其冻结目标和 `S1_initial_approach.npz`，或提供兼容路径。历史 `repro` 记录可留原样。
- **2319 和 0113 的复制链。** 2356 的 `copied_s1.json` / `summary.md` 指向 2319，0221 的对应记录指向 0113。两批的 S1 运行结果、目标和 H1 已实体复制。移走来源不会丢失这些副本，但原出处链接会失效，建议用外置归档清单记录来源及提交号。
- **0256、0746、0804 和 0855。** 0256 是后三个批次中的 S1 复制来源。当前精确目标输入有独立的 `S1_initial_approach.npz`、冻结目标、目标 NPZ 和初始化 NPZ。新批启动配置指向准备目录自身。精确目标元数据仍可见历史路径，属于来源记录。若要从头重新生成这批 S2 初始化，保留 0855 的基础路径、原始扰动和重跑记录，或从外置归档取回。
- **n31 中追踪的文件与工具默认路径。** 保留 `n31/P1`、`n31/P2` 的独立跟踪实验，以及 `n31/S1`、`n31/S2` 中 Git 已跟踪的 targets/inits。对 S1、S2 只计入未跟踪的旧输出。`scripts/render_exp1_gifs.py` 仍默认读取 `runs/n31`，输出到 `runs/n31/exp1_gifs`。清理后改用显式参数指向所需归档，可以保留脚本原有默认值。
- **experiments。** 清理估算只把 `shape_formation`、`shape_pegs_3d`、`shape_weave_3d` 和 `target_check` 纳入条件范围，四棵树可能保存独有 GIF、resolved config 和日志，应先归档或逐文件核验后再删。`scripts/fixtures/task_shape_pegs_3d.yaml` 对 `target_check` 有历史说明。S1/S2 配置引用的同名 experiments 路径是输出目录，新运行可重建。独立的 `global_vs_local`、螺旋扫描、管道和路径跟踪实验均排除在清理预算外。两个 `experiments/path_peg*_3d` 树含 P1/P2 逐运行副本或后续变体，论文归并完成前建议保留。
- **Git。** 1321 目录中有 **1,632** 个已跟踪文件，`runs/n31` 中有 **32** 个。清理估算排除了所有跟踪文件。目录本身并非 Git 跟踪单位，表中显示其下已跟踪文件数。

### 两种处理方式

| 方式 | 删除前动作 | 预计空间变化 |
|---|---|---|
| A · 直接删除 | 先解除或标记上述依赖。仅删清单内明确可清的 runs/ 未跟踪产物；experiments 的条件范围需先确认无独有资料。 | runs/ 约 **1.96 GiB**；连同四个确认可清的 experiments 树约 **3.27 GiB**。 |
| B · 外置压缩后删除（推荐） | 建议归档为 `/home/sciarm20/experiment-archives/neural-control-intermediate-20261130.tar.gz`。用 gzip -3，归档中保留原相对路径，验证清单和校验后再删原文件。 | 预计仅 runs/ 的压缩包 **1.70 GiB**，含四个条件树 **2.95 GiB**。包在另一块盘时可释放上述全部仓库磁盘块；同盘保留压缩包时，合计净释放约 **0.32 GiB**。 |

本次未移动、删除或打包任何实验数据。引用清单基于本地代码、配置、文档和可读的归档元数据，任何通过变量动态构造的未检出路径仍需按清理范围核对。
