# neural-control 仓库整理方案（第一阶段盘点与方案；已按 2026-12-02 的决定更新）

- 依据：`git ls-files`、`du`，以及对 `.py .sh .yaml .json .md` 的全文 grep（包括 runs/ 下的配置和文档）。
- 第 1–5 节是第一阶段的盘点，按 `main` ce05a8b 写成。**凡与第 0 节冲突的地方，以第 0 节为准。**

---

## 0. 已确认的决定（2026-12-02）

**执行方式：** 直接在 `main` 上整理，不用 `reorg-2026-12` 分支（该分支没有提交，已删除）。

- 先替用户提交 paper_figures 的改动，提交 `1051a3a`："paper figures: fig02/08/09 updates, fig10_refinement, new rod model"。
- 在这个提交上打标签 `pre-reorg-2026-12` 作为回退点。出问题时执行 `git reset --hard pre-reorg-2026-12`。
- 分 4 个提交：数据移动 / 代码移动与路径修正 / 删除 / 文档。
- 不推送。

**删除：**

- runs/exp0_original_2008、runs/pilot_keepout_S2、runs/pilot_reject_S2、scripts/pilot/。论文（TRO 第 VII 节）只用 exp1/exp2 的 v2、两个 paper_v1（禁入区规则消融）和 exp3_M v1。
- scripts/train_point_to_point.py，以及 README 中对应的说明。
- outputs/：make_demo_* 的默认输出改到 media/ 下对应的子目录。
- 旧版杆模型图：
  - 删除 paper_figures/fig_der_model/（fig06.py 和 3 个导出）；
  - 删除 fig_der_model_new/ 里的 fig06_rod_model.svg 和 `fig06_rod_model (1).pdf`；
  - **保留** fig_der_model_new/fig_rod_model.*（新版）。
- 3 张无引用的 img：neural_control_animation.gif、neural_control_result.png、p2p_3d_twist.gif。
- 原 3(b) 全部：
  - exp2_P_smoke、archive/、path-p1-p2.patch；
  - run_shape_batch.sh、run_path_batch.sh；
  - paper_figures/tro_style.py；
  - `fig2_credit_assignment (1).pdf`。
  - 删除后检查并修改 README 和其他文件里对这些文件的引用。

**保留并移动：**

- runs/exp1_S_20261129-1321_global_planner_baseline → runs/exp1_S/global_planner_baseline_20261129-1321/（RSS 草稿的数据来源），同步改 .gitignore。
- render_helix_gif.py → media/scripts/。

**fig7 自带的样式文件：** 与 src/tro_style.py 不同（sha256 1b66838c… vs d18e829a…），按决定原样保留。

**结构上与原建议不同的三处，全部同意：**

- train_shape.py、train_path.py、load_run.py、plot_shape_initialization.py 留在 scripts/ 根目录；
- 保留 src/tro_style.py 和 paper_figures/common/style.py 两份样式文件；
- src/ 完全不动。

**盘点中发现的问题，处理方式：**

- exp2_report.py 的 `base.parent.parent`：改为从仓库根目录（`__file__`）定位 scripts/。
- exp1 各 targets JSON 里指向已不存在的 `runs/exp1_S_prepared` 的 `frozen_target`（以及同样失效的 `config`）：改为新的 prepared 路径（相对仓库根目录）。
  - 例外是 global_planner_baseline。它的目标是另一个冻结目标（regular = `endpoint_smooth_y_arch`，与 prepared 的 `design_terminal_equilibrium` 形状不同），所以指向它自己的 `config/task_shape_*_frozen.json` 和 `config/task_shape_*_3d.yaml`。这两个文件的形状与该批次 targets npz 逐元素相同。
- README 里的 `scripts/demo_der_rotation.py`：改为 `media/scripts/make_demo_der_rotation.py`。

**额外验证已批准：** exp3 的 `C --smoke`（约 35 秒）。按新路径复现 v2 的梯度检查，结果应与 v2 原检查一致。

---

## 1. 目标结构

```
README.md  requirement.yml  .gitignore
src/                    不动（理由见 5.5）
configs/                不动（文件名被所有批次复制和引用；内部无需要改的路径）
scripts/
  train_shape.py        留在根目录：被 exp1/exp2/exp3、checks、paper_figures 共同 import
  train_path.py         同上
  plot_shape_initialization.py   被 train_shape.py import，留在根目录
  load_run.py           被 render_exp1_gifs.py、render_best_gifs.py import，留在根目录
  exp1_S/               run_exp1.sh run_exp1_v2.sh exp1_batch.py exp1_report.py exp1_finish.py exp1_status.sh
                        prepare_exp1_inits.py prepare_exp1_s2_gap.py render_exp1_gifs.py
  exp2_P/               run_exp2.sh run_exp2_v2.sh exp2_batch.py exp2_report.py exp2_status.sh
                        prepare_exp2.py plot_path_initialization.py
  exp3_M/               run_exp3_v1.sh exp3_refinement.py
  checks/               check_twist.py check_continuation.py check_adjoint.py check_peg_contact.py check_targets.py
    fixtures/           task_shape_pegs_3d.yaml task_path_peg_3d.yaml（check_adjoint 用）
  legacy/               （只放 3(c) 决定保留的旧脚本；若都删除则不建）
runs/
  README.md             新建：总索引（目录 → 实验/版本/论文是否使用/提交号/状态）
  exp1_S/  prepared/  v1_20261130-1119/  v2_20261201-0434/  [global_planner_baseline_20261129-1321/ 待定]
  exp2_P/  design/  prepared/  v1_20261130-1744/  v2_20261201-0528/
  exp3_M/  v1_20261202-0124/
  archive/ n31/  [exp0_original_2008/  pilot_keepout_S2/  pilot_reject_S2/ 待定]
paper_figures/          论文图：每张图一个子目录（脚本 + 导出文件）
  common/               paths.py draw.py export.py checks.py rollout_io.py sim_adapters.py + style.py（从包根目录移入）
  fig_teaser/           Fig. 1（python -m paper_figures.fig_teaser.*，名称不变）
  fig02_method_overview/  fig08_accuracy/  fig09_sim_results/   新建子目录，脚本和导出文件移入
  fig10_refinement/  fig_der_model_new/  fig_credit_assignment/  fig_contact/  fig_energy_curve/  [fig_der_model/ 待定]
media/                  幻灯片动画和图片
  scripts/              make_energy_modes_gifs.py make_time_parallel_gif.py make_gripper_bc_gif.py
                        make_demo_der_rotation.py make_demo_single_newton.py render_best_gifs.py
  energy_modes/  time_parallel/  gripper_bc/（新，原来写到当前目录）  demo_der/（新默认输出，原 outputs/demo_der，继续被 .gitignore 忽略）
img/                    README 用图，不动
reference/              参考文献 PDF，不动
docs/
  reorg_plan.md  reorg_report.md  reorg_path_map.csv  reorg_sha256_before.txt  reorg_sha256_after.txt
  runs_inventory_20261130/   原 runs_inventory_20261130/ 全部 7 个文件 + 原 runs/ARCHIVE_INDEX.md
```

目录名保留原时间戳，只把版本前置（`exp1_S_20261201-0434_v2` → `exp1_S/v2_20261201-0434`）。新目录名都不叫 `experiments`，`.gitignore` 的 `experiments/` 规则不受影响。

### 1.1 与你建议的结构不同的地方

| 你的建议 | 本方案 | 理由 |
|---|---|---|
| `scripts/train/` | `train_shape.py`、`train_path.py` 留在 `scripts/` 根目录 | 它们被 13 个脚本 import。它们的路径还出现在约 40 处文档、配置注释、`configs/default.yaml` 的 10 份批次副本，以及所有运行记录的 `argv`/`repro` 里。留在原处，这些都仍然有效，日志里的命令也能原样重跑。 |
| `scripts/tools/`（load_run 等） | `load_run.py`、`plot_shape_initialization.py` 留在 `scripts/` 根目录 | 它们是被 import 的共享模块。规则统一为：`scripts/` 根目录只放被别的脚本 import 的模块，子目录里的脚本只需把 `src/` 和 `scripts/` 加入 `sys.path`。 |
| `media/scripts/` 或 `scripts/media/` | `media/scripts/` | 和 `paper_figures/`（脚本与产物同在一处）对称，幻灯片相关的东西都在 `media/` 下。 |
| paper_figures 统一只保留一份样式文件 | 保留两份，用途不同：`src/tro_style.py` 和 `paper_figures/common/style.py`；删除与前者逐字节相同的 `paper_figures/tro_style.py`；`fig_energy_curve/tro_style.py` 待定 | `src/tro_style.py` 被 `src/utils.py`、`train_shape.py`、`train_path.py` 使用，不能挪进 paper_figures。`style.py` 是 Fig. 1 组件专用的另一套样式（透明背景、组件尺寸）。合并两者会改变图的外观。 |
| configs 可按实验分子目录 | configs 不动 | 文件名被所有批次、check_reuse 和注释引用，分子目录收益小、风险大。 |

---

## 2. 盘点表

"引用"列中，"记录"指 runs/ 里的日志、jsonl、run JSON、diff 等历史文件。这些文件只在映射表中登记，内容不改。

### 2.1 顶层

| 路径 | git | 大小 | 用途 | 被谁引用 | 建议 |
|---|---|---:|---|---|---|
| README.md | ✓ | 9 KB | 项目说明 | — | 保留。需更新：check 命令、DER demo 命令、runs/n31 示例、目录树 |
| requirement.yml | ✓ | <1 KB | conda 环境 | README.md:38 | 保留 |
| .gitignore | ✓ | 1 KB | | | 更新 :36-37（global_planner_baseline）、:38-40（outputs → media/demo_der）、:27-33 的注释 |
| src/ | ✓ 20 个文件 | 1.9 MB | 仿真器/梯度/优化库 | 所有脚本 | 不动 |
| configs/ | ✓ 8 | 80 KB | 场景配置 | 很多 | 不动；只改 4 处注释（`run_path_batch.sh`、`check_twist.py`、`check_targets.py`、`train_point_to_point.py` 的位置） |
| scripts/ | ✓ 42 | 2.8 MB | | | 见 2.3 |
| paper_figures/ | ✓ 46 + 未跟踪 | 15 MB（其中 out/ 6 MB、cache/ 3.8 MB、data/ 0.2 MB 被 .gitignore 忽略） | 论文图 | | 见 2.4 |
| media/ | ✓ 4 | 1.4 MB | 幻灯片 GIF | make_energy_modes_gifs.py、make_time_parallel_gif.py | 见 2.5 |
| img/ | ✓ 6 | 2.2 MB | README 图 | README.md:56-70（只引用 img/demo_der/*） | 保留；3 个无引用的文件待定 |
| outputs/ | ✓ 仅 .gitkeep；本地有被忽略的 demo_der/ 8.2 MB | | DER demo 默认输出目录 | .gitignore:38-43；README.md:42,51；make_demo_der_rotation.py:44；make_demo_single_newton.py:57；`src/utils.py:323,564` 中 save_trajectory_gif 的默认 `save_path='outputs'` | 待定（见 3c） |
| archive/ | ✓ 2 | 21 KB | 2D 时期的 render_neurips.py 备份，README 写明"不维护、不被 import" | 无代码引用 | 删除 |
| reference/ | ✓ 6 | 27 MB | 参考文献 PDF（含 11-16 版手稿） | train_point_to_point.py:42、src/dlo_rrt.py:6（注释） | 保留 |
| path-p1-p2.patch | ✓ | 105 KB | 11-25 的 P 任务补丁，主题与提交 d87038a 相同，已并入 | 只出现在 runs_inventory 报告里 | 删除 |
| runs/ | ✓ 12,735 | 2.1 GB | 实验数据 | | 见 2.2 |
| runs_inventory_20261130/ | ✓ 7 | 6.8 MB | 11-30 清理的清单和报告 | runs/ARCHIVE_INDEX.md:5 | 移到 docs/runs_inventory_20261130/，内容不改 |
| experiments/ | 被忽略 | 726 MB | 本地旧实验（2008 模型等） | render_helix_gif.py:29；train_shape.py:1779、train_path.py:1295（`figure` 命令里的 glob） | 不碰（未跟踪） |
| Documents/、submissionCode/、.claude/ | 被忽略 | 2 MB | 本地笔记/旧提交代码 | — | 不碰 |
| 各处 `__pycache__/` | 被忽略 | 4.4 MB | 字节码缓存 | — | 本地 `rm -r`（不涉及 git） |

### 2.2 runs/

| 目录 | git 文件 | 磁盘 | 内容 | 被谁读取（代码/文档） | 新位置 |
|---|---:|---:|---|---|---|
| exp1_S_exact_prepared | 46 | 3.1 MB | 实验一正式输入（config、S1/S2 targets+inits、figures） | run_exp1.sh:6、run_exp1_v2.sh:14（默认 prepared）；prepare_exp2.py:34；exp2 各批次 `P?_frozen.json` 的 exp1_config/exp1_target；P targets JSON 的 exp1_target | `runs/exp1_S/prepared/` |
| exp1_S_20261130-1119_paper_v1 | 1,742 | 312 MB | 实验一 v1（禁入区作为拒绝规则） | pilot 三个脚本；pilot_keepout_S2/config | `runs/exp1_S/v1_20261130-1119/` |
| exp1_S_20261201-0434_v2 | 1,752 | 337 MB | 实验一 v2，论文使用 | fig08_accuracy.py:71、fig09_sim_results.py:83、exp3_refinement.py:100、render_best_gifs.py:20 | `runs/exp1_S/v2_20261201-0434/` |
| exp1_S_20261129-1321_global_planner_baseline | 1,632 | 324 MB | RSS 全局规划草稿的对照 | .gitignore:36-37；ARCHIVE_INDEX；无代码读取。global-planner 分支（69f2d6e）是 main 的祖先，没有自己的提交，所以移动不会和该分支冲突 | 待定 |
| exp2_P_design | 242 | 20 MB | 实验二场景设计过程 | prepare_exp2.py:35；各 `P?_frozen.json` 的 design/design_record；P targets JSON 的 design_record | `runs/exp2_P/design/` |
| exp2_P_prepared | 41 | 1.4 MB | 实验二正式输入 | run_exp2*.sh、exp2_batch.py:409、prepare_exp2.py:150、plot_path_initialization.py:119；scenes.json；exp3 的 P1 targets | `runs/exp2_P/prepared/` |
| exp2_P_smoke | 251 | 26 MB | 实验二冒烟测试 | 无 | 删除 |
| exp2_P_20261130-1744_paper_v1 | 1,165 | 178 MB | 实验二 v1 | 无代码读取 | `runs/exp2_P/v1_20261130-1744/` |
| exp2_P_20261201-0528_v2 | 1,166 | 195 MB | 实验二 v2，论文使用 | fig08:72、fig09:84、exp3_refinement.py:101、render_best_gifs.py:21 | `runs/exp2_P/v2_20261201-0528/` |
| exp3_M_20261202-0124_v1 | 264 | 61 MB | 实验三 M 细化 | fig10_refinement.py:66 | `runs/exp3_M/v1_20261202-0124/` |
| exp0_original_2008 | 4,122 | 578 MB | 旧 2008 约化模型、1 m 杆的 S/P 实验 | fixtures/task_path_peg_3d.yaml:11（注释）；ARCHIVE_INDEX | 待定 |
| n31 | 34 | 1.3 MB | 早期 n31 目标和初始化 | README.md:95（训练示例 `--out runs/n31/S1`）；exp1_batch.py:26（占位默认值，总被 --directory 覆盖）；train_*.py、run_*_batch.sh、configs 注释 | `runs/archive/n31/` |
| pilot_keepout_S2 | 139 | 14 MB | 禁入区边界损失试验 | scripts/pilot/* | 待定 |
| pilot_reject_S2 | 138 | 11 MB | 对照（reject 模式） | 无 | 待定 |
| ARCHIVE_INDEX.md | 1 | 15 KB | 11-30 清理索引 | — | `docs/runs_inventory_20261130/ARCHIVE_INDEX.md`。放在这里时，文中的 `../runs_inventory_20261130/*.csv` 链接无需修改就仍然有效 |

**论文使用哪些批次（代码层面的确认）：** paper_figures 中只有 fig08、fig09 读 exp1/exp2 的 **v2**，fig10 读 exp3 v1。没有任何图读 paper_v1、pilot 或 smoke。论文正文是否引用 pilot 的数字，仓库里查不到：`reference/` 里的手稿是 11-16 版，早于 pilot。所以 pilot 放入待定。

### 2.3 scripts/

| 文件 | 大小 | 用途 | 被谁引用（不含历史记录） | 新位置 |
|---|---:|---|---|---|
| train_shape.py | 102 KB | 任务 S 主程序 | 13 个脚本 import；文档/配置注释约 40 处 | 不动 |
| train_path.py | 79 KB | 任务 P 主程序 | 同上 | 不动 |
| plot_shape_initialization.py | 8 KB | S 初始化图 | train_shape.py:525,750,767（import） | 不动 |
| load_run.py | 8 KB | 读取单次运行、诊断图 | render_exp1_gifs.py:6、render_best_gifs.py:43（import）；README:129 | 不动 |
| run_exp1.sh | 2.5 KB | 实验一 v1 启动器 | run_exp1_v2.sh:2 | scripts/exp1_S/ |
| run_exp1_v2.sh | 4.2 KB | 实验一 v2 启动器 | — | scripts/exp1_S/ |
| exp1_batch.py | 26 KB | 实验一计划/监督/汇总 | run_exp1*.sh、exp1_status.sh、run_exp3_v1.sh:51（进程匹配） | scripts/exp1_S/ |
| exp1_report.py | 12 KB | 实验一汇总表/图 | exp1_batch.py:22、exp2_report.py:15（import） | scripts/exp1_S/ |
| exp1_finish.py | 7.5 KB | 实验一明细导出 | exp1_batch.py:364、exp2_report.py:14（import） | scripts/exp1_S/ |
| exp1_status.sh | 0.3 KB | 进度 | run_exp1*.sh 的提示 | scripts/exp1_S/ |
| prepare_exp1_inits.py | 5 KB | 生成 S1/S2 初始化 | prepare_exp1_s2_gap.py:9（import） | scripts/exp1_S/ |
| prepare_exp1_s2_gap.py | 7 KB | S2 间隙扫描 | — | scripts/exp1_S/ |
| render_exp1_gifs.py | 6 KB | 实验一 GIF | exp1_batch.py:356（子进程路径） | scripts/exp1_S/ |
| run_exp2.sh、run_exp2_v2.sh | 3+4 KB | 实验二启动器 | 互相引用 | scripts/exp2_P/ |
| exp2_batch.py | 20 KB | 实验二计划/监督/汇总 | run_exp2*.sh、exp2_status.sh | scripts/exp2_P/ |
| exp2_report.py | 20 KB | 实验二汇总 | exp2_batch.py:233（import） | scripts/exp2_P/ |
| exp2_status.sh | 0.4 KB | 进度 | run_exp2*.sh | scripts/exp2_P/ |
| prepare_exp2.py | 9 KB | 冻结实验二输入 | — | scripts/exp2_P/ |
| plot_path_initialization.py | 7 KB | P 初始化图 | — | scripts/exp2_P/ |
| run_exp3_v1.sh、exp3_refinement.py | 8+55 KB | 实验三 | 互相引用；exp3 README | scripts/exp3_M/ |
| check_twist.py | 34 KB | 扭转模型 vs MAE 263F | README:89,131；configs/default.yaml:153；example_3d.yaml:9；src/energy.py:517 | scripts/checks/ |
| check_continuation.py | 8 KB | 准静态步进回归 | README:90,132 | scripts/checks/ |
| check_adjoint.py | 44 KB | 梯度 vs 有限差分 | README:91,133 | scripts/checks/ |
| check_peg_contact.py | 4 KB | peg 接触有限差分检查 | — | scripts/checks/ |
| check_targets.py | 54 KB | 目标可达性检查（import train_shape） | configs 注释 4 处；src/env_factory.py:178,320 | scripts/checks/ |
| fixtures/ | 2 个 yaml，24 KB | check_adjoint 的冻结配置 | check_adjoint.py:189 | scripts/checks/fixtures/ |
| make_*.py（5 个） | 9–32 KB | 幻灯片/README 动画 | README（demo）；src/utils.py:184,356（注释） | media/scripts/ |
| render_best_gifs.py | 3 KB | v2 最佳运行 GIF（写到 runs/v2 里） | — | media/scripts/ |
| render_helix_gif.py | 5 KB | 旧 2008 螺旋 GIF，输入只在本地被忽略的 experiments/ | — | 待定 |
| run_shape_batch.sh、run_path_batch.sh | 4.5+4.1 KB | n31 时期整批流程 | train_*.py 和 configs 的注释；README:130 | 删除 |
| train_point_to_point.py | 72 KB | 点到点 / RRT+NC（2D→3D 未移植完） | configs/example_3d.yaml:6,32、default.yaml:197、src/blas_threads.py:30（注释） | 待定 |
| pilot/（3 个文件） | 8 KB | pilot 准备/运行/汇总 | 只互相引用 | 跟随 pilot 数据决定：保留则移到 scripts/legacy/pilot/，删除则一起删 |

### 2.4 paper_figures/

| 路径 | git | 大小 | 用途 | 被谁引用 | 新位置 |
|---|---|---:|---|---|---|
| README.md | ✓ | 11 KB | 包说明（Fig. 1 命令） | | 保留；补充每张图的运行命令 |
| `__init__.py`、common/*.py | ✓ | 37 KB | 包与公共代码 | fig_teaser 的模块 | 不动 |
| style.py | ✓ | 5 KB | Fig. 1 组件样式 | `from paper_figures import style`：common/draw.py:14、common/export.py:25、fig_teaser/landscape.py:57、preview.py:33、tiles.py:38 | `common/style.py`，以上 5 处 import 改为 `from paper_figures.common import style` |
| tro_style.py | ✓ | 36 KB | 与 src/tro_style.py **逐字节相同**（sha256 d18e829a…） | 所有图脚本都先把 `src/` 插到 sys.path[0]，实际用的是 src 版 | 删除 |
| fig02_method_overview.{py,pdf,png,svg} + `_gray.png`（未跟踪） | ✓ 已修改 | 0.5 MB | Fig. 2 | 用户未提交改动 | `fig02_method_overview/` |
| fig08_accuracy.{py,pdf,png,svg,_gray.png} | ✓ 已修改 | 0.4 MB | Fig. 8，读 v2 checks | | `fig08_accuracy/`；改 RUN_S/RUN_P 和文档字符串 |
| fig09_sim_results.{py,pdf,png,svg,_gray.png} | ✓ 已修改 | 1.0 MB | Fig. 9，读 v2 runs | | `fig09_sim_results/`；改 RUN_S/RUN_P |
| fig10_refinement/ | 未跟踪 | 0.5 MB | Fig. 10，读 exp3 v1 | | 原地；改 RUN 常量（需先按第 0 节第 1 项决定如何纳入 git） |
| fig_der_model_new/fig_rod_model.* | 未跟踪 | 0.6 MB | 新版杆模型图（12-02） | | 原地 |
| fig_der_model_new/fig06_rod_model.svg、`fig06_rod_model (1).pdf` | ✓ | 100 KB | 11-19 的旧版导出，没有对应脚本 | 无 | 待定 |
| fig_der_model/（fig06.py + 3 个导出） | ✓ | 0.3 MB | 旧版杆模型图（11-16） | 无 | 待定 |
| fig_credit_assignment/ | ✓ | 0.1 MB | fig2 credit assignment | | 原地；删除 `fig2_credit_assignment (1).pdf`（比脚本写出的同名 PDF 早 1 分钟的下载副本） |
| fig_contact/ | ✓ | 0.3 MB | 接触能量图 | | 原地；`fig_contact_energy (1).pdf` 用 git mv 改名为 `fig_contact_energy.pdf`（脚本本来就写这个名字，这是唯一一份导出，所以改名不删除） |
| fig_energy_curve/（fig7 + 自带 tro_style.py） | ✓ | 0.1 MB | Fig. 7 接触能量 | 自带的 tro_style 是另一套 API（调色板 `C`、`panel_title`），不能换成 src 版 | 原地；它的 tro_style.py 待定 |
| fig_teaser/ | ✓ | 0.1 MB | Fig. 1 | README | 不动 |
| out/、cache/、data/ | 被忽略 | 10 MB | Fig. 1 产物和缓存 | | 不碰 |

### 2.5 media/、img/

| 路径 | git | 大小 | 用途 | 被谁引用 | 新位置 |
|---|---|---:|---|---|---|
| media/energy_modes/anim_{bending,stretching,twisting}.gif | ✓ | 646 KB | 幻灯片 10 | make_energy_modes_gifs.py:20（cwd 相对） | 不动 |
| media/time_parallel/anim_time_parallel.gif | ✓ | 746 KB | 幻灯片 8 | make_time_parallel_gif.py:19（cwd 相对） | 不动 |
| media/gripper_bc/ | 新建 | | make_gripper_bc_gif.py 的输出；现在写到 cwd，文件名 anim_gripper_bc_horizontal.gif | | 新默认 |
| media/demo_der/ | 新建（.gitignore） | | make_demo_der_rotation.py、make_demo_single_newton.py 的默认输出（原 outputs/demo_der） | | 新默认 |
| img/demo_der/*（3 个） | ✓ | 0.6 MB | README 图 | README.md:56-70 | 不动 |
| img/neural_control_animation.gif、neural_control_result.png、p2p_3d_twist.gif | ✓ | 1.6 MB | 2D/早期图 | 无 | 待定 |

---

## 3. 三个列表

### (a) 保留并移动（或原地保留）

- **runs：**
  - exp1_S_exact_prepared、exp1 paper_v1、exp1 v2；
  - exp2_P_design、exp2_P_prepared、exp2 paper_v1、exp2 v2；
  - exp3 v1；
  - n31 → runs/archive/n31。
- **docs：** runs_inventory_20261130/、runs/ARCHIVE_INDEX.md → docs/runs_inventory_20261130/。
- **scripts：** 按 2.3 移到 exp1_S/、exp2_P/、exp3_M/、checks/（含 fixtures/）；train_shape.py、train_path.py、plot_shape_initialization.py、load_run.py 留在根目录。
- **media/scripts/：** make_demo_der_rotation.py、make_demo_single_newton.py、make_energy_modes_gifs.py、make_gripper_bc_gif.py、make_time_parallel_gif.py、render_best_gifs.py。
- **paper_figures：**
  - fig02/fig08/fig09 各自移入子目录；
  - style.py → common/style.py；
  - `fig_contact_energy (1).pdf` 改名为 `fig_contact_energy.pdf`；
  - 其余原地保留。
- **原地不动：** src/、configs/、img/、reference/、README.md、requirement.yml。

### (b) 建议删除

| 项目 | 大小 | 理由 |
|---|---:|---|
| runs/exp2_P_smoke | 26 MB（251 个文件） | 冒烟测试，无任何代码/文档引用；正式结果在 v1/v2 |
| paper_figures/tro_style.py | 36 KB | 与 src/tro_style.py 逐字节相同，实际不被加载 |
| `paper_figures/fig_credit_assignment/fig2_credit_assignment (1).pdf` | 26 KB | 下载副本，比同目录脚本输出的 PDF 旧 |
| archive/（render_neurips.py + README） | 21 KB | 2D 时期代码，README 自述不维护；2D 代码在 tag `before-remove-2d` 里 |
| path-p1-p2.patch | 105 KB | 已作为提交 d87038a 并入 |
| scripts/run_shape_batch.sh、run_path_batch.sh | 9 KB | n31 时期整批流程，已被 run_exp1*/run_exp2* 取代，没有任何东西调用。删除后同步改 train_*.py 文档字符串、configs 注释和 README 里的示例 |
| 各处 `__pycache__/` | 4.4 MB | 未跟踪的缓存，本地 rm |

合计（git 中）：约 26.8 MB、258 个文件。

### (c) 待定，请你决定

| 项目 | 大小 | 情况 | 我的建议 |
|---|---:|---|---|
| runs/exp0_original_2008 | 578 MB，4,122 个文件 | 旧 2008 模型、1 m 杆实验，11-30 清理时从 experiments/ 归并而来，无代码读取 | 若论文不再引用 2008 结果：删除。否则移到 runs/archive/exp0_original_2008 |
| runs/exp1_S_20261129-1321_global_planner_baseline | 324 MB，1,632 个文件 | RSS 草稿对照；global-planner 分支没有独立提交 | 保留则移到 runs/exp1_S/global_planner_baseline_20261129-1321（同步改 .gitignore）。若 RSS 草稿已放弃，可删除 |
| runs/pilot_keepout_S2、pilot_reject_S2 + scripts/pilot/ | 25 MB，277 个文件 | 没有任何论文图读取；论文正文是否引用 pilot 数字无法从仓库确认 | 若论文的禁入区消融只用 v1 vs v2：一起删除。否则移到 runs/archive/ 和 scripts/legacy/pilot/ |
| scripts/train_point_to_point.py | 72 KB | 点到点 + RRT（global_vs_local 实验），configs/example_3d.yaml 的用法注释指向它；default.yaml 注释说它"waits to be ported" | 移到 scripts/legacy/ 并修 ROOT；或删除 |
| scripts/render_helix_gif.py | 5 KB | 输入只在本地被忽略的 experiments/helix_turns_fix（2008 模型） | 移到 media/scripts/，或删除 |
| outputs/（.gitkeep） | 0 B（本地被忽略的 demo_der/ 有 8.2 MB） | src/utils.py 的 save_trajectory_gif 默认 `save_path='outputs'`（src 不改） | 保留空目录；本地 outputs/demo_der/ 里的两个幻灯片 GIF（slide_comparison.gif 5.2 MB、slide_single_newton.gif 2.6 MB）是否移到 media/demo_der/ 并纳入 git？ |
| paper_figures/fig_der_model/、fig_der_model_new/fig06_rod_model.{svg,(1).pdf} | 0.4 MB | 旧版杆模型图，新版是 fig_der_model_new/fig_rod_model.py | 若论文只用新版：删除 |
| paper_figures/fig_energy_curve/tro_style.py | 4 KB | fig7 自带的旧样式（与 src 版 API 不同） | 保留（换掉会改变 fig7 外观）；可改名为 fig7_style.py，避免与 src/tro_style.py 同名遮蔽，这只改 import 一行 |
| img/neural_control_animation.gif、neural_control_result.png、p2p_3d_twist.gif | 1.6 MB | 无引用 | 删除 |
| configs/task_shape_hook_3d.yaml | 7 KB | 无引用，用法注释指向 run_shape_batch.sh | 本次 configs 不动，仅列出 |

---

## 4. 路径映射表（草稿）

第二阶段会生成逐文件的 `docs/reorg_path_map.csv`，由 `git diff --name-status -M` 产生。目录级映射如下：

| 旧路径 | 新路径 |
|---|---|
| runs/exp1_S_exact_prepared/ | runs/exp1_S/prepared/ |
| runs/exp1_S_20261130-1119_paper_v1/ | runs/exp1_S/v1_20261130-1119/ |
| runs/exp1_S_20261201-0434_v2/ | runs/exp1_S/v2_20261201-0434/ |
| runs/exp1_S_20261129-1321_global_planner_baseline/ | 待定：runs/exp1_S/global_planner_baseline_20261129-1321/ |
| runs/exp2_P_design/ | runs/exp2_P/design/ |
| runs/exp2_P_prepared/ | runs/exp2_P/prepared/ |
| runs/exp2_P_20261130-1744_paper_v1/ | runs/exp2_P/v1_20261130-1744/ |
| runs/exp2_P_20261201-0528_v2/ | runs/exp2_P/v2_20261201-0528/ |
| runs/exp2_P_smoke/ | （删除） |
| runs/exp3_M_20261202-0124_v1/ | runs/exp3_M/v1_20261202-0124/ |
| runs/n31/ | runs/archive/n31/ |
| runs/exp0_original_2008/、runs/pilot_*/ | 待定：runs/archive/… 或删除 |
| runs/ARCHIVE_INDEX.md | docs/runs_inventory_20261130/ARCHIVE_INDEX.md |
| runs_inventory_20261130/ | docs/runs_inventory_20261130/ |
| scripts/{run_exp1.sh,run_exp1_v2.sh,exp1_batch.py,exp1_report.py,exp1_finish.py,exp1_status.sh,prepare_exp1_inits.py,prepare_exp1_s2_gap.py,render_exp1_gifs.py} | scripts/exp1_S/… |
| scripts/{run_exp2.sh,run_exp2_v2.sh,exp2_batch.py,exp2_report.py,exp2_status.sh,prepare_exp2.py,plot_path_initialization.py} | scripts/exp2_P/… |
| scripts/{run_exp3_v1.sh,exp3_refinement.py} | scripts/exp3_M/… |
| scripts/check_*.py、scripts/fixtures/ | scripts/checks/…、scripts/checks/fixtures/ |
| scripts/{make_*.py,render_best_gifs.py} | media/scripts/… |
| paper_figures/fig02_method_overview.* | paper_figures/fig02_method_overview/fig02_method_overview.* |
| paper_figures/fig08_accuracy.* | paper_figures/fig08_accuracy/fig08_accuracy.* |
| paper_figures/fig09_sim_results.* | paper_figures/fig09_sim_results/fig09_sim_results.* |
| paper_figures/style.py | paper_figures/common/style.py |
| `paper_figures/fig_contact/fig_contact_energy (1).pdf` | paper_figures/fig_contact/fig_contact_energy.pdf |
| outputs/demo_der/（默认输出） | media/demo_der/ |
| （cwd）anim_gripper_bc_horizontal.gif | media/gripper_bc/anim_gripper_bc_horizontal.gif |

新批次的目录名：

| 启动器 | 旧 | 新 |
|---|---|---|
| run_exp1.sh | runs/exp1_S_<stamp> | runs/exp1_S/v1_<stamp> |
| run_exp1_v2.sh | runs/exp1_S_<stamp>_v2 | runs/exp1_S/v2_<stamp> |
| run_exp2.sh | runs/exp2_P_<stamp>；`--plan` 默认 runs/exp2_P_new | runs/exp2_P/v1_<stamp>；runs/exp2_P/new |
| run_exp2_v2.sh | runs/exp2_P_<stamp>_v2 | runs/exp2_P/v2_<stamp> |
| run_exp3_v1.sh | runs/exp3_M_<stamp>_v1 | runs/exp3_M/v1_<stamp> |

---

## 5. 需要修改的引用位置

行号指 `main` ce05a8b 的版本。

### 5.1 代码中的功能性路径（影响运行）

**工作目录、ROOT、import：**

- `ROOT = …parent.parent` / `parents[1]` → `parents[2]`：
  - exp1_batch.py:25、exp2_batch.py:33、exp3_refinement.py:71、prepare_exp2.py:30、plot_path_initialization.py:26；
  - check_adjoint.py:79、check_continuation.py:30、check_twist.py:49、check_targets.py:72、check_peg_contact.py:20；
  - make_demo_der_rotation.py:7、make_demo_single_newton.py:9、render_best_gifs.py:15；
  - （若保留）train_point_to_point.py:84、render_helix_gif.py:21、pilot/summarize_keepout_s2.py:22（`parents[2]` → `parents[3]`）。
- `sys.path` 补上 `ROOT/"scripts"`（原来靠"脚本所在目录即 scripts/"隐式获得）：
  - prepare_exp1_inits.py:8、prepare_exp1_s2_gap.py:10（`import train_shape`）；
  - render_exp1_gifs.py:6（`from load_run import`）；
  - check_targets.py:618（`from train_shape import`）。
- exp2_report.py:13-15：exp1_report/exp1_finish 改为从 `ROOT/"scripts/exp1_S"` 导入。
- exp2_report.py:240：`base.parent.parent / "scripts"` → `ROOT / "scripts"`。这一处在新的目录深度下会直接失效。
- shell 的 `cd "$(dirname "$0")/.."` → `/../..`：
  - run_exp1.sh:3、run_exp1_v2.sh:11、exp1_status.sh:3；
  - run_exp2.sh:10、run_exp2_v2.sh:13、exp2_status.sh:4；
  - run_exp3_v1.sh:20；
  - （若保留）pilot/*.sh:9 → `/../../..`。
- shell 里对脚本的调用：
  - `scripts/exp1_batch.py` → `scripts/exp1_S/exp1_batch.py`（run_exp1.sh:37,67,69；run_exp1_v2.sh:58,65,66,99,102；exp1_status.sh:8）；
  - exp2 同理（run_exp2.sh:25,58,60；run_exp2_v2.sh:44,48,49,85,88；exp2_status.sh:9）；
  - exp3（run_exp3_v1.sh:83,123,139,178）。
- 子进程路径：exp1_batch.py:356 `ROOT/"scripts"/"render_exp1_gifs.py"` → `scripts/exp1_S/`。
- check_adjoint.py:189 `FIXTURES = _ROOT/"scripts"/"fixtures"` → `scripts/checks/fixtures`。

**默认输入/输出：**

- prepared 默认值：run_exp1.sh:6、run_exp1_v2.sh:14、run_exp2.sh:13、run_exp2_v2.sh:16、exp2_batch.py:409、plot_path_initialization.py:119、prepare_exp2.py:150 (`--out`)、prepare_exp2.py:34-35（EXP1、DESIGN）。
- 新批次名：run_exp1.sh:40、run_exp1_v2.sh:72、run_exp2.sh:25,29、run_exp2_v2.sh:56、run_exp3_v1.sh:115,116。
- 读取 v2 / exp3 的常量：exp3_refinement.py:100-101、render_best_gifs.py:20-21、fig08_accuracy.py:71-72、fig09_sim_results.py:83-84、fig10_refinement.py:66。
- exp1_batch.py:26 `BASE = ROOT/"runs"/"n31"`（占位）→ `runs/archive/n31`。
- 媒体输出：
  - make_energy_modes_gifs.py:20、make_time_parallel_gif.py:19：cwd 相对路径 → 以仓库根解析；
  - make_gripper_bc_gif.py:15：cwd → media/gripper_bc/；
  - make_demo_der_rotation.py:44、make_demo_single_newton.py:57：outputs/demo_der → media/demo_der。
  - 前三个脚本没有命令行参数。为了把验证输出写到临时目录，给它们加一个 `--out`，默认值不变。
- （若保留）pilot 三个脚本里的 runs/ 路径。

**读取数据里路径字段的代码**（数据改为仓库相对路径后，按仓库根解析，不依赖 cwd）：

- exp2_report.py:101 `np.load(self.rec["exp1_target"])` → `np.load(ROOT / …)`；
- plot_path_initialization.py:54 同理；
- prepare_exp2.py:70 `Path(spec_s["initial_approach"])` → `ROOT / …`；
- exp3_refinement.py:268-270 `Path(t[key])` → `ROOT / t[key]`。

`ROOT / 绝对路径` 仍等于该绝对路径，所以旧格式数据也能读。train_shape.py:187,387 和 exp1_batch.py:407 本来就用 `ROOT / …`，不用改。

**新批次写出的路径改为仓库相对路径**（仓库外的路径仍写绝对路径，例如 `--plan` 的临时目录）：

- exp1_batch.py:412,434（initial_approach、frozen_target）；
- exp2_batch.py:367（同）、:375（scenes.json 的 source）；
- prepare_exp2.py:68,73,124,136-137（frozen_target、initial_approach、exp1_target、design、design_record、exp1_config）。

这只改写进 YAML/JSON 的字符串，不改变读取的文件，也不影响数值。

**paper_figures 的 import：** common/draw.py:14、common/export.py:25、fig_teaser/landscape.py:57、preview.py:33、tiles.py:38 → `from paper_figures.common import style`。

### 5.2 文档、用法说明和注释（不影响运行）

- README.md:
  - :40-42 的 DER demo 命令（原文写成 `scripts/demo_der_rotation.py`，实际文件名是 `make_demo_der_rotation.py`，原本就不对）→ `media/scripts/make_demo_der_rotation.py`，输出 media/demo_der；
  - :51 outputs/demo_der；
  - :89-91 check 命令；
  - :95 `--out runs/n31/S1` → `runs/archive/n31/S1`；
  - :123-137 目录树重写；
  - 新增"实验数据见 runs/README.md"。
- paper_figures/README.md：加上 fig02/fig08/fig09/fig10 的运行命令；style.py 位置。
- 各脚本文档字符串里的用法示例：
  - exp2_batch.py:3-4,11、exp3_refinement.py:6-7,55-60、exp3_refinement.py:298-302（写入 exp3 README 的模板）；
  - check_*.py 首部用法、load_run.py:26、plot_path_initialization.py:3、prepare_exp2.py:3,7；
  - render_best_gifs.py:7、make_energy_modes_gifs.py:8、make_time_parallel_gif.py:8；
  - fig02:42、fig08:26-27,42、fig09:39-40,55、fig10:26,39；
  - fig_energy_curve/fig7_contact_energy.py:25 的注释；
  - run_exp*.sh 的头注释和 usage/printf 文本（行号见 5.1）。
- 删除 run_*_batch.sh 后：train_shape.py:33-34、train_path.py:43-44、configs/task_path_peg_3d.yaml:9、task_path_pegs2_3d.yaml:9、task_shape_hook_3d.yaml:5、fixtures/task_path_peg_3d.yaml:11 的示例改为 run_exp*.sh 或直接的 train 命令。
- configs/default.yaml:153,201,206、example_3d.yaml:9：check 脚本的新位置。
- .gitignore:36-37（若移动 baseline）、:38-40（outputs → media/demo_der）、:27-33 注释里的 runs/n31。
- runs/exp3_M/v1_20261202-0124/README.md:5,11：使用说明命令（生成的说明文件，按你的要求改）。
- docs/runs_inventory_20261130/ARCHIVE_INDEX.md "当前核验"一节中 exp0 的现位置（只改这一句；表格是历史记录，不改）。
- 新建 runs/README.md。

### 5.3 数据目录中会被代码读取、按规则 5 改写的文件

改写方式：逐字符串替换（`/home/sciarm20/neural-control/` 前缀去掉，旧目录名换成新目录名），不重新序列化，所以格式和其它字段逐字节不变。

| 文件（旧路径） | 字段 |
|---|---|
| exp1_S_exact_prepared、paper_v1、v2（以及保留时的 global_planner_baseline）：`config/task_shape_pegs_3d.yaml` | frozen_target、initial_approach |
| 同上：`config/task_shape_weave_3d.yaml` | frozen_target |
| 同上：`S1/targets/S1.json`、`S2/targets/S2.json` | frozen_target（见注 1）、config（本来就是相对路径，见注 1） |
| exp2_P_prepared、exp2 paper_v1、exp2 v2：`config/task_path_pegs_3d.yaml` | frozen_target、initial_approach |
| 同上：`config/task_path_weave_3d.yaml` | frozen_target |
| 同上：`config/P1_frozen.json`、`config/P2_frozen.json` | design、design_record、exp1_config、exp1_target |
| 同上：`P1/targets/P1.json`、`P2/targets/P2.json` | config、frozen_target、initial_approach、exp1_target、design_record |
| exp2 paper_v1、v2：`scenes.json` | source |
| exp3 v1：`config/S1/task_shape_pegs_3d.yaml`、`config/P1/task_path_pegs_3d.yaml`、`config/P1/P1_frozen.json`、`config/S1/targets/S1.json`、`config/P1/targets/P1.json` | 同上（输入快照，一并改写，保持配置可用） |
| （若保留）pilot_keepout_S2/config/task_shape_weave_3d.yaml、pilot_*/S2/targets/S2.json | frozen_target、config |

合计 37 个文件（不含 smoke 的 6 个、pilot 的 3 个；baseline 若保留另加 4 个）。

- **注 1：** exp1 的 targets JSON 里，`frozen_target` 指向 `/home/…/runs/exp1_S_prepared/config/shared_target_051_06.json`，`config` 指向 `runs/exp1_S_prepared/…`。`runs/exp1_S_prepared` 在整理前就已不存在。代码只把这两个字段当布尔值用（train_shape.py:717,729,756,833），所以这里只去掉 `/home/…` 前缀，不映射到新位置，并在报告中标注为"原本已失效"。
- **哈希检查：** `P?_frozen.json` 中的 `sha256` 是数组哈希（exp2_batch.py:349），与路径无关；exp1 的检查比较 npz 数组。改写不会影响这两项检查，第二阶段会实际验证。

### 5.4 不改内容的历史记录（只登记在映射表）

- runs 下所有 `logs/**`（含 `logs/jobs/*.json` 的 log 字段）；
- 运行结果 `*.json/*.jsonl/*.npz/*.diff`（含 repro、argv、config 字段）；
- `checks/**`、exp3 的 `raw/**`、`config/environment.json`、`config/git.diff`、`config/*/v2_checks/*`；
- paper_v1 的 `paper_v1_rename.json`；
- 各批次 `config/default.yaml`（其中只有注释提到脚本名）；
- exp2_P_prepared/design/ 下的来源脚本副本；
- docs/runs_inventory_20261130/ 的全部 CSV 和 report.md；
- ARCHIVE_INDEX 的表格。

上面这些文件里的 `/home/sciarm20` 和旧路径会保留，最终 grep 时作为白名单列出。

### 5.5 src/ 不改

src/ 中出现旧路径的只有注释：energy.py:517、env_factory.py:178,320、utils.py:184,356、blas_threads.py:30。没有任何功能性路径需要改：config.py:20 的 `_ROOT` 指向仓库根，深度不变。

建议**不改 src/**。原因是 exp1_batch.py `check_reuse`（:474-480）会用 `git diff <旧批次提交> -- src/` 检查 src/ 是否改动，任何改动（即使只是注释）都会让 `--reuse-s1` 拒绝运行。这 6 处注释会列入 grep 白名单，并在报告中说明。

---

## 6. 第二阶段步骤与验证（不训练、不开 tmux）

0. **准备：**
   - 处理第 0 节第 1 项（paper_figures 的未提交改动）；
   - 生成 `docs/reorg_sha256_before.txt`，覆盖所有要移动的已跟踪数据文件；
   - 在当前布局下先运行三个 check 脚本并保存输出，作为基准；
   - 记录 exp1 v2、exp2 v2、exp3 v1 的原 summary.md。
1. **提交 1：数据移动。** runs/ 和 runs_inventory/ARCHIVE_INDEX 全部用 `git mv`。这一提交里只有改名，Git 识别为 100% 相似。
2. **提交 2：代码移动与路径修正。**
   - `git mv` scripts、media、paper_figures；
   - 修改 5.1 和 5.2 列出的位置；
   - 按 5.3 改写数据文件中的路径字段；
   - 新建 runs/README.md、docs/reorg_path_map.csv。
3. **提交 3：删除。** 对 3(b) 列表和你在 3(c) 决定删除的项目执行 `git rm`；`__pycache__` 只在本地删除。
4. **验证**（使用 neural-control 环境的 python）：
   - **三个 check：** check_twist、check_continuation、check_adjoint，输出与第 0 步的基准逐行比较。
   - **语法和启动：** 对所有 `.py` 运行 `py_compile`；每个脚本用 `--help` 启动一次。没有命令行参数的 make_* 脚本，在加了 `--out` 之后用 `--help` 启动。
   - **`--plan`：**
     - 对 run_exp1.sh、run_exp1_v2.sh、run_exp2.sh、run_exp2_v2.sh 运行 `--plan`（v2 的 `--plan` 会在 /tmp 里临时 prepare，并检查 prepared 输入和 frozen 哈希）；
     - run_exp3_v1.sh：仓库里没有干跑模式，用 `exp3_refinement.py` 的 `check_versions`、读取 v2 配置和 `report` 代替。
   - **frozen/输入检查（只读）：**
     - 对 exp2 v2 调用 `exp2_batch.reviewed_inputs`（包含 sha256 检查）；
     - 对 exp1 v2 调用 `exp1_batch.reviewed_inputs`；
     - 对每个改写过的 YAML，确认 frozen_target、initial_approach 指向的文件存在，且内容与改写前指向的文件 sha256 相同。
   - **重新生成 summary：** 把 exp1 v2、exp2 v2、exp3 v1 复制到临时目录后重新汇总，跳过 GIF：
     - exp2：`exp2_batch.py summary --no-gif`；
     - exp3：`exp3_refinement.py report`；
     - exp1：没有独立的 summary 命令，在 scratchpad 里写一个小脚本，按 run() 结尾的顺序调用 `summarize`、`convergence_figures`、`markdown`、`export_run_details`，不渲染 GIF。
     - 与原 summary.md 逐字比较。预计差异只有路径，以及 exp1 summary 中的"结束时间"（`markdown()` 里用的是 `now()`）。
   - **图和动画：** 重新生成 fig08（或 fig10）和 media 的 energy_modes 到临时目录，确认能读到数据。
   - **grep：** 全仓库 grep 旧路径和 `/home/sciarm20`。除映射表、5.4 的历史记录和 5.5 的 src 注释外，不得再出现。
   - **sha256 比对：** 只有 5.3 列出的文件可以不同，并逐个列出。
5. **提交 4：** docs/reorg_report.md、sha256 清单、路径映射表。不推送。

需要你另外批准才做的验证：exp3 `C --smoke`（约 35 s）。它会按新路径完整复现一次 v2 的梯度检查，能最直接地证明配置路径正确，但不在你允许的验证清单里。

---

## 7. 关于仓库大小

删除已提交的文件只会让工作区变整洁，**不会让 `.git`（现在 1.6 GB）变小**，因为这些文件仍在历史里。移动用 `git mv`，Git 按内容存储，几乎不增加仓库大小。要真正缩小仓库，需要另外改写历史（例如 git filter-repo），本次不做。

## 8. 盘点中顺带发现的已有问题（本次只记录，不另行修复）

- README.md:40-41 写的是 `scripts/demo_der_rotation.py`，实际文件是 `make_demo_der_rotation.py`（随移动一起改正）。
- exp1 各批次的 targets JSON 中，`frozen_target`、`config` 指向的 `runs/exp1_S_prepared` 已不存在（见 5.3 注 1）。
- load_run.py:26 的示例 `runs/n31_smoke/S1` 不存在。
- prepare_exp2.py:52-53 的 PROVENANCE 指向 /tmp 下早已不存在的脚本。这些是来源记录，不改。
