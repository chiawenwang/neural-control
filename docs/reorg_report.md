# neural-control 仓库整理报告（2026-12-02）

整理直接在 `main` 上完成，方案和决定见 `docs/reorg_plan.md`（以第 0 节为准）。没有推送。

## 0. 提交

| 提交 | 内容 |
|---|---|
| `1051a3a` | paper figures: fig02/08/09 updates, fig10_refinement, new rod model。替用户提交的已有改动，只含这 25 个文件。**标签 `pre-reorg-2026-12` 打在这里，作为回退点** |
| `b2d6dec` | reorg 1/4：移动 runs/ 数据和 runs_inventory，全部是纯改名（8,092 个，git 判定为 R100），内容不变 |
| `4b53b49` | reorg 2/4：移动 scripts、paper_figures、media；修正路径；按规则 5 改写 41 个数据文件中的路径字段；更新文档 |
| `01bf877` | reorg 3/4：删除（4,671 个文件，648.5 MB） |
| （本提交） | reorg 4/4：本报告、方案、`docs/reorg/` 下的路径映射表和 sha256 清单 |

回退方法：`git reset --hard pre-reorg-2026-12`。

## 1. 最终目录树（已跟踪文件，到第二级）

```
README.md  requirement.yml  .gitignore
configs/           default.yaml example_3d.yaml shape_exp1_target.json task_*.yaml（不动，只改注释）
docs/              reorg_plan.md  reorg_report.md  reorg/  runs_inventory_20261130/
img/               demo_der/（README 用图）
media/             scripts/  energy_modes/  time_parallel/
                   （默认输出目录 demo_der/ 和 gripper_bc/ 不在 git 里，见第 6 节）
paper_figures/     common/  fig02_method_overview/  fig08_accuracy/  fig09_sim_results/  fig10_refinement/
                   fig_contact/  fig_credit_assignment/  fig_der_model_new/  fig_energy_curve/  fig_teaser/
                   __init__.py  README.md
reference/         6 篇参考文献 PDF
runs/              README.md（新总索引）  exp1_S/  exp2_P/  exp3_M/  archive/
  exp1_S/          prepared/  v1_20261130-1119/  v2_20261201-0434/  global_planner_baseline_20261129-1321/
  exp2_P/          design/  prepared/  v1_20261130-1744/  v2_20261201-0528/
  exp3_M/          v1_20261202-0124/
  archive/         n31/
scripts/           train_shape.py  train_path.py  load_run.py  plot_shape_initialization.py
                   exp1_S/  exp2_P/  exp3_M/  checks/（含 fixtures/）
src/               不动
```

## 2. 删除清单（git rm；仍在历史中，`pre-reorg-2026-12` 可取回）

| 项目 | 文件数 | 大小 |
|---|---:|---:|
| runs/exp0_original_2008 | 4,122 | 594.9 MB |
| runs/exp2_P_smoke | 251 | 26.6 MB |
| runs/pilot_keepout_S2 | 139 | 14.3 MB |
| runs/pilot_reject_S2 | 138 | 10.4 MB |
| scripts/pilot/（3 个文件） | 3 | 8 KB |
| scripts/train_point_to_point.py | 1 | 74 KB |
| scripts/run_shape_batch.sh、run_path_batch.sh | 2 | 9 KB |
| archive/（render_neurips.py、README.md） | 2 | 17 KB |
| path-p1-p2.patch | 1 | 107 KB |
| outputs/.gitkeep | 1 | 0 |
| paper_figures/tro_style.py（与 src/tro_style.py 逐字节相同） | 1 | 37 KB |
| paper_figures/fig_der_model/（fig06.py + 3 个导出） | 4 | 277 KB |
| fig_der_model_new/fig06_rod_model.svg、`fig06_rod_model (1).pdf` | 2 | 102 KB |
| `fig_credit_assignment/fig2_credit_assignment (1).pdf` | 1 | 26 KB |
| img/neural_control_animation.gif、neural_control_result.png、p2p_3d_twist.gif | 3 | 1.7 MB |
| **合计** | **4,671** | **648.5 MB** |

另外删除了本地未跟踪的各处 `__pycache__/`（5.6 MB）。

- 工作区因此少了 648.5 MB。
- `.git` 没有变小（仍约 1.6 GB），删除的文件仍在历史中。要缩小仓库需要另外改写历史，本次没有做。
- 本地被忽略的 `outputs/demo_der/`（8.2 MB，含 slide_comparison.gif、slide_single_newton.gif）用普通 `mv` 移到了 `media/demo_der/`，没有丢失。该目录仍被 .gitignore 忽略。

## 3. 路径映射

- 逐文件映射：`docs/reorg/path_map.csv`，列为 `old_path,new_path,action,sha256_before,sha256_after`，共 12,893 行。
  - action 分布：moved 8,064、moved+edited 77、kept 62、kept+edited 18、deleted 4,671、added 1（runs/README.md）。
  - 这张表按明确的移动规则生成，并核对过：每个现存文件都有来源，每个旧文件都有去向。
  - 不能用 `git diff -M` 做映射：几个批次的 config 和 targets 文件几乎相同，git 的相似度检测会把它们互相配错。每个提交内部的改名是正确的，提交 1 全部是 R100，所以 `git log --follow` 能追溯每个文件的历史。
- 目录级映射：

| 旧 | 新 |
|---|---|
| runs/exp1_S_exact_prepared | runs/exp1_S/prepared |
| runs/exp1_S_20261130-1119_paper_v1 | runs/exp1_S/v1_20261130-1119 |
| runs/exp1_S_20261201-0434_v2 | runs/exp1_S/v2_20261201-0434 |
| runs/exp1_S_20261129-1321_global_planner_baseline | runs/exp1_S/global_planner_baseline_20261129-1321 |
| runs/exp2_P_design | runs/exp2_P/design |
| runs/exp2_P_prepared | runs/exp2_P/prepared |
| runs/exp2_P_20261130-1744_paper_v1 | runs/exp2_P/v1_20261130-1744 |
| runs/exp2_P_20261201-0528_v2 | runs/exp2_P/v2_20261201-0528 |
| runs/exp3_M_20261202-0124_v1 | runs/exp3_M/v1_20261202-0124 |
| runs/n31 | runs/archive/n31 |
| runs_inventory_20261130/、runs/ARCHIVE_INDEX.md | docs/runs_inventory_20261130/（含 ARCHIVE_INDEX.md） |
| scripts/{run_exp1*,exp1_*,prepare_exp1_*,render_exp1_gifs} | scripts/exp1_S/ |
| scripts/{run_exp2*,exp2_*,prepare_exp2,plot_path_initialization} | scripts/exp2_P/ |
| scripts/{run_exp3_v1.sh,exp3_refinement.py} | scripts/exp3_M/ |
| scripts/check_*.py、scripts/fixtures/ | scripts/checks/、scripts/checks/fixtures/ |
| scripts/{make_*,render_best_gifs,render_helix_gif}.py | media/scripts/ |
| paper_figures/fig02_*、fig08_*、fig09_*（脚本和导出） | paper_figures/<图名>/ |
| paper_figures/style.py | paper_figures/common/style.py |
| `fig_contact/fig_contact_energy (1).pdf` | fig_contact/fig_contact_energy.pdf（脚本本来就写这个名字） |
| 默认输出 outputs/demo_der | media/demo_der |
| make_gripper_bc_gif 的输出（原为当前目录） | media/gripper_bc/anim_gripper_bc_horizontal.gif |

新批次的目录名：`runs/exp1_S/v1_<stamp>`、`runs/exp1_S/v2_<stamp>`、`runs/exp2_P/v1_<stamp>`、`runs/exp2_P/v2_<stamp>`、`runs/exp3_M/v1_<stamp>`；`run_exp2.sh --plan` 的默认目录是 `runs/exp2_P/new`。

## 4. 修改过的文件

### 4.1 数据目录中内容改变的文件（43 个）

**规则 5 改写的 41 个文件**（只做字符串替换，不重新序列化）：

- **exp1_S**：prepared、v1、v2、global_planner_baseline 四个目录，每个改 4 个文件，共 16 个：
  - `config/task_shape_pegs_3d.yaml`：frozen_target、initial_approach；
  - `config/task_shape_weave_3d.yaml`：frozen_target；
  - `S1/targets/S1.json`、`S2/targets/S2.json`：frozen_target、config。
- **exp2_P**：prepared 6 个、v1 7 个、v2 7 个，共 20 个：
  - `config/task_path_{pegs,weave}_3d.yaml`：frozen_target、initial_approach；
  - `config/P{1,2}_frozen.json`：design、design_record、exp1_config、exp1_target；
  - `P{1,2}/targets/P?.json`：config、frozen_target、initial_approach、exp1_target、design_record；
  - v1、v2 另有 `scenes.json`：source。
- **exp3_M/v1**（5 个）：`config/S1/task_shape_pegs_3d.yaml`、`config/S1/targets/S1.json`、`config/P1/task_path_pegs_3d.yaml`、`config/P1/P1_frozen.json`、`config/P1/targets/P1.json`。

**另 2 个说明文档：**

- `runs/exp3_M/v1_20261202-0124/README.md`：使用说明命令和 v2 批次的路径；
- `docs/runs_inventory_20261130/ARCHIVE_INDEX.md`：只在 exp0 那一句补充"已删除"。

**改写后的核对**（共 105 个被改写的值，0 个问题）：

- 85 个指向的文件与改写前指向的文件 sha256 相同；
- 2 个是目录；
- 其余 18 个是 exp1 targets JSON 中原本已失效的 `runs/exp1_S_prepared/...`，按你的决定改为新的 prepared 路径：
  - prepared、v1、v2、exp3 的副本指向 `runs/exp1_S/prepared/config/task_shape_{pegs,weave}_3d{_frozen.json,.yaml}`；
  - **例外是 global_planner_baseline**：它的冻结目标是另一个目标（regular `endpoint_smooth_y_arch`，形状与 prepared 的 `design_terminal_equilibrium` 不同），所以指向它自己的 `config/task_shape_*` 文件。
  - 所有改写后的 frozen 文件，其 shape 与各自批次的 targets npz 逐元素相等。

### 4.2 代码与文档（不含纯移动）

- **scripts/exp1_S/**：
  - exp1_batch.py：ROOT、占位 BASE、render 子进程路径；新批次写仓库相对路径（`repo_path`）；
  - prepare_exp1_inits.py、prepare_exp1_s2_gap.py、render_exp1_gifs.py：sys.path；
  - run_exp1.sh、run_exp1_v2.sh、exp1_status.sh：`cd ../..`、默认 prepared、新批次名、调用路径、说明文字。
- **scripts/exp2_P/**：
  - exp2_batch.py：ROOT、默认 source、`repo_path`；
  - exp2_report.py：从仓库根定位 scripts/ 和 scripts/exp1_S/，替换原来的 `base.parent.parent`；exp1_target 按仓库根解析；
  - prepare_exp2.py：ROOT、EXP1/DESIGN 常量、按仓库根读取、写仓库相对路径；
  - plot_path_initialization.py：同上；
  - run_exp2.sh、run_exp2_v2.sh、exp2_status.sh：同 exp1 的启动器。
- **scripts/exp3_M/**：
  - exp3_refinement.py：ROOT、V2_S/V2_P、按仓库根复制 frozen/approach、README 模板；
  - run_exp3_v1.sh：`cd ../..`、新批次名、调用路径。
- **scripts/checks/**：5 个 check 脚本的 ROOT 和用法说明；check_adjoint 的 FIXTURES；check_targets 加入 scripts/ 到 sys.path；fixtures 中两处注释。
- **scripts/ 根目录**：train_shape.py、train_path.py 的用法说明（删除的 run_*_batch.sh 改为 run_exp*_v2.sh）；load_run.py 的示例路径。
- **media/scripts/**：
  - 7 个脚本的 ROOT 和说明；
  - make_demo_* 的默认输出改到 media/demo_der；
  - make_energy_modes_gifs、make_time_parallel_gif、make_gripper_bc_gif 增加 `--out`。默认输出位置不变（以仓库根解析）；make_gripper_bc_gif 原来写到当前目录，现在默认写到 media/gripper_bc/。
- **paper_figures/**：
  - common/draw.py、common/export.py、fig_teaser 的 3 个模块：`from paper_figures.common import style`；
  - common/style.py：文档字符串；
  - fig08、fig09、fig10：数据路径常量和说明；fig02：说明；fig7：注释；
  - README.md：新增布局和各图的运行命令。
- **configs/**（只改注释）：default.yaml、example_3d.yaml、task_path_peg_3d.yaml、task_path_pegs2_3d.yaml、task_shape_hook_3d.yaml。
- **根目录**：
  - README.md：DER demo 命令（原文的 `scripts/demo_der_rotation.py` 改为 `media/scripts/make_demo_der_rotation.py`）、check 命令、训练示例的 runs/archive/n31、实验启动器、目录树；
  - .gitignore：baseline 锁文件规则改到新路径；outputs 规则改为 `media/demo_der/`；删除过时的注释块。
- **新文件**：runs/README.md、docs/reorg/*、本报告。
- **src/**：未改动。

## 5. 验证结果

全部使用 neural-control 环境（Python 3.14.7 / NumPy 2.5.2），没有运行完整训练或批次，没有启动 tmux。

| 项目 | 结果 |
|---|---|
| check_twist / check_continuation / check_adjoint（在 scripts/checks/ 运行） | 78/78、27/27、129/129，与整理前相同。去掉计时行后，check_twist 和 check_continuation 的输出逐行相同。check_adjoint 只在 "Experiment D (report only): tracemalloc peak" 表里有 6 行差 0.1–0.5 KiB（量级 300–6,400 KiB），这是内存测量的分配噪声，不是检查项 |
| py_compile 所有 .py | 通过 |
| 每个脚本启动一次（`--help`） | 代码目录下 39 个脚本全部 rc=0，没有导入或路径错误。另外 runs/exp2_P/prepared/design/ 下的两个来源记录脚本按原样在第一行 import 就失败了，它们本来就不可运行，属于历史副本 |
| run_exp1.sh、run_exp1_v2.sh、run_exp2.sh、run_exp2_v2.sh 的 `--plan`（从 /tmp 启动） | 全部 rc=0，分别是 112、112、82、82 个作业。v2 的 `--plan` 在临时目录 prepare，其中 exp2 的 prepare 包含 frozen sha256 检查 |
| frozen / 输入检查（只读） | exp2 的 `reviewed_inputs`（含 frozen sha256）在 v2、v1、prepared 上通过；exp1 的 `reviewed_inputs` 在 v2、v1、prepared、baseline 上通过 |
| 新批次写仓库相对路径 | 在 runs/ 下临时 prepare 了 exp1 和 exp2 各一次（检查后已删除）：frozen_target、initial_approach 和 scenes.json 的 source 都是仓库相对路径 |
| run_exp3_v1.sh | 没有干跑模式，用 `report` 模式在副本上验证（见下一行） |
| summary 重新生成（在临时副本上，跳过 GIF） | **exp1 v2：与原 summary.md 完全相同**（自写的小脚本按 run() 结尾的顺序调用，传入原始的开始/结束时间）。**exp2 v2**（`exp2_batch.py summary --no-gif`）：只有 "End" 行不同，CLI 用的是当前时间。**exp3 v1**（`run_exp3_v1.sh report`）：只有标题里的目录名不同（标题打印批次目录名，副本名为 exp3_v1）。其余重新生成的文件（CSV、JSON）只有路径不同，PNG 图逐字节相同 |
| exp3 `C --smoke`（已批准，从 /tmp 启动，36 s） | S1 M100 和 P1 M200 的 v2 复现检查都是 **PASS，max rel diff 0.00e+00**。4 个 raw npz 与整理前（exp3 会话中的）smoke 逐数组位相同，json 中非计时字段全部相同 |
| 论文图和 media 重新生成到临时目录 | fig08、fig09、fig10 的 pdf/svg/png/_gray.png，以及 energy_modes 的 3 个 GIF 和 time_parallel GIF，都与仓库中的文件**逐字节相同** |
| 全仓库 grep 旧路径和 `/home/sciarm20` | 剩余命中全部是历史记录（见下方说明） |
| sha256 比对 | 保留的 8,092 个数据文件中，8,049 个与整理前逐字节相同；43 个不同，**正好是 4.1 列出的 41 个规则 5 文件和 2 个说明文档**。`docs/reorg/sha256_after.txt` 用 `sha256sum -c` 核对当前工作区，全部通过 |

grep 剩余命中的分布：

- runs 的 logs（1,016 个文件）；
- 运行记录 json/jsonl/diff（726 个）；
- checks/raw（90 个）；
- exp3 的 environment.json、git.diff、v2_checks 副本（12 个）；
- 批次里 configs/default.yaml 的副本，只在注释里提到（9 个）；
- paper_v1_rename.json（2 个）；
- docs/runs_inventory_20261130（6 个）；
- exp2_P/prepared/design 里的来源脚本副本（2 个）；
- 两类按决定保留的非记录项：
  - src/ 的 6 处注释（src 按决定不动）；
  - `scripts/checks/fixtures/task_path_peg_3d.yaml` 中说明 exp0 已删除的那句注释。

**验证过程中的一个失误（已恢复）：** 用 `--help` 启动脚本时，几个没有命令行参数的论文图脚本直接运行了。

- fig_contact、fig2_credit_assignment、fig7 在原位重写了导出文件，并新生成了一个 fig_contact_energy.svg。
- fig08、fig09、fig10 把 `--help` 当作输出目录，在仓库根写出了 `./--help/`。
- 已用 `git checkout` 恢复这些已跟踪的导出文件，删除了新生成的文件，`./--help/` 里的文件移到了 scratch（正好用作上表的论文图对比）。
- 恢复后 `git status` 为干净，没有任何提交受影响。fig02、fig_rod_model 也被重新生成了，但与提交版本逐字节相同。

## 6. 仍需你手动处理的事项

1. **推送。** main 比 origin/main 领先 5 个提交（含替你做的 figures 提交）。是否同时推送标签 `pre-reorg-2026-12`，由你决定。
2. **其他分支仍是旧布局：** global-planner、der、backup-global-planner-20261130，以及远端的 colab-p2、ylshen 等。以后把它们合并进 main 时，会遇到移动后的路径。global-planner 没有超出 main 的提交，不受影响。
3. **src/ 里 6 处过时注释：**
   - energy.py:517、env_factory.py:178,320 写的是 `scripts/check_*.py`；
   - utils.py:184,356 写的是 `scripts/make_demo_der_rotation.py`；
   - blas_threads.py:30 写的是已删除的 train_point_to_point.py。
   - 改它们会让 `exp1_batch --reuse-s1` 的 src 一致性检查拒绝旧批次。是否改由你决定。
4. **exp3 summary 的标题。** 在原位重新生成 exp3 v1 的 summary 时，标题会从 `exp3_M_20261202-0124_v1` 变为 `v1_20261202-0124`，因为标题打印的是目录名。现存的 summary.md 没有改。
5. **render_helix_gif.py 的输入和默认输出**都在本地被忽略的 `experiments/helix_turns_fix`，只在这台机器上能运行。
6. **本地未跟踪内容**，本次没有动：experiments/（726 MB）、Documents/、submissionCode/、media/demo_der/（原 outputs/demo_der），以及 paper_figures 的 out/、cache/、data/。
7. **tmux 会话名没有改**（exp1_v2、exp2_v2、exp3 等），run_exp3_v1.sh 检查其他实验的匹配规则对新路径仍然有效。
