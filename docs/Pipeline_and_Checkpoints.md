# 全源计算链路与检查点

一次 `quotient-run` 任务可以跨多个进程会话完成。程序每提交一块，就保存已经处理到哪里、这些源组累计贡献了多少。**恢复进度看 `manifest.json`，查看最终介数还要确认原图恢复已经完成。**

[查看交付数据](../使用说明.md) · [演示暂停与续算](#resume-demo) · [选择检查点格式](#compatibility) · [审计现有结果](#audit)

## 1. 从原始边表到原图分数

| 阶段 | 入口 | 作用 |
| --- | --- | --- |
| 构建图 | `data prepare-csr` | 清洗无向边表，保存紧凑的 CSR 和原始节点 ID |
| 分解外围树 | `data prepare-quotient` | 构建核心图，保存锚点、父子关系、子树大小和分量信息 |
| 遍历核心源组 | `quotient-run` | 加载商图，按固定顺序分块。各线程用 Numba 编译的带权 Brandes 独立计算，默认在 BFS 时记录最短路径后继 |
| 提交进度 | 同一任务内自动执行 | 归并线程结果，更新核心累计贡献并提交检查点 |
| 恢复与发布 | 全部源组完成后自动执行 | 补入外围树和锚点贡献，进行无向修正及归一化，发布原图节点分数 |

前两步只需为同一份输入准备一次。交付包已经包含缓存。算法细节见 [Brandes](Algorithm.md)、[CSR 与线程并行](CSR_and_Numba.md)、[树商图与边记录](Graph_Optimization.md)。

## 2. 数据缓存与运行目录

- **查看交付结果**。解压后从 `DATASET/results/` 读取运行目录，从 `DATASET/processed/` 读取配套商图。四张图的目录配对见[使用说明第 3 节](../使用说明.md#3-核验四张图的全源结果)。
- **使用交付缓存重新计算**。指定 `--data-dir DATASET --dataset <CSR目录名>`，程序从 `DATASET/processed/<CSR目录名>_treeq/` 加载商图。`--run-dir` 指定独立输出目录，建议放在 `results/` 下。
- **开发环境**。省略 `--data-dir` 时默认从 `data/processed/` 读取缓存。可用 `--quotient` 指定该数据根目录的 `processed/` 下另一个商图目录名。

新建任务要求输出目录不存在。续算使用同一个目录并加 `--resume`，目录中须有已提交的清单。进程通过 `run.lock` 取得操作系统文件锁，防止两个进程同时更新同一检查点。进程退出后系统释放锁，目录中可继续保留锁文件。

## 3. 源组、批次与分块

核心中每个有邻边的锚点对应一个**源组**。程序用 `--seed` 打乱这些锚点的顺序，保存为 `source_plan.npy`，每个锚点恰好出现一次。一次核心遍历代表该锚点及所属外围树的全部原始源点。没有核心边的锚点所代表的纯树分量由最终恢复步骤解析处理。

| CLI 参数 | 默认值 | 控制范围 |
| --- | ---: | --- |
| `--threads` | 4 | 同时处理不同源组的工作线程数上限 |
| `--batch-size` | 4 | 一个线程每批领取的源组数 |
| `--chunk-size` | 1,024 | 每次提交检查点前处理的源组数，末块可以更小 |
| `--max-chunks` | 不限 | 本次会话最多新增多少块，原计划和权重不变 |
| `--seed` | 45 | 生成核心源组计划的随机种子 |

四张图交付结果均使用 `batch-size=4`、`chunk-size=2048`、`seed=45`。例如一个完整分块包含 512 个调度批次，所有线程完成分工后才提交这一块。

| 网络 | 线程数 | 遍历源组数 | 这些组代表的原始源点 | 解析处理的原始源点 | 提交次数 / 末块组数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Facebook | 4 | 3,964 | 4,039 | 0 | 2 / 1,916 |
| ca-GrQc | 4 | 3,920 | 4,733 | 509 | 2 / 1,872 |
| YouTube | 8 | 470,164 | 1,134,890 | 0 | 230 / 1,172 |
| as-skitter | 12 | 1,464,020 | 1,694,717 | 1,698 | 715 / 1,748 |

以 as-skitter 为例，1,464,757 个核心节点中有 737 个纯树分量锚点。清单中的 `completed_core_groups` 最终为 1,464,020，源点覆盖则按 `completed_source_mass + analytic_source_mass` 核算，即 1,694,717 + 1,698 = 1,696,415。

<a id="checkpoint"></a>

## 4. 双累计快照如何保存进度

默认内核 `dag` 使用双快照。每块的核心贡献可以相加，因为各块覆盖互不相交的源组，且每次遍历都使用完整的目标权重。设第 $j$ 块包含源组集合 $R_j$，锚点 $r$ 代表 $M_r$ 个源点，$D_r(v)$ 是带权依赖，则核心累计量为

$$
K(v)=\sum_j\sum_{\substack{r\in R_j\\r\ne v}}M_r D_r(v).
$$

快照保存截至该块的 $K$，其长度为核心节点数。外围节点和锚点的全源修正统一在最后做一次，逐块重复加入会多算。分块与线程分工可能改变 `float64` 的加法次序，因此对照分数时使用数值容差。

### 提交与中断

1. 将当前块的归并结果加到内存中的累计向量。
2. 将新向量写入清单当前未引用的槽位，按 A、B、A 的顺序交替使用 `snapshot_A.npy` 和 `snapshot_B.npy`。程序先写临时文件、刷新并 `fsync`，再原子替换目标文件，读回核对并计算 SHA-256。
3. 更新 `active_snapshot`、`generation` 和源组计数，**原子替换 `manifest.json` 才算提交成功**。

若清单替换前进程退出，重启时读取上一次提交，重算未提交块。替换后退出，则从下一块继续。即使两个槽位都存在，也只读取清单指定的槽位。有效快照损坏时程序报错，避免自行退回旧进度。突然断电时的持久性仍取决于文件系统和存储设备。

### 磁盘开销

每个快照是长度为核心节点数的 `float64` 数组。下表按交付文件的实际大小统计，包含 `.npy` 文件头。

| 网络 | 单个快照 | 两个快照合计 | 计算前磁盘预检所需可用空间 |
| --- | ---: | ---: | ---: |
| YouTube | 3,761,440 字节 | 7.17 MiB | 约 111.19 MiB |
| as-skitter | 11,718,184 字节 | 22.35 MiB | 约 154.88 MiB |

[快照实现](../src/parallel_bc/quotient_snapshot.py)预检时还计入临时文件、三个最终数组、源组计划和 64 MiB 余量。两个槽位限制了保留的快照容量。每次提交仍需写入整个核心向量，分块越小，写入越频繁，中断后需要重算的源组也越少。

## 5. 进程监督、内存与计时

[监督进程](../src/parallel_bc/large_benchmark.py)通过 `spawn` 启动一个计算子进程，每次会话加载并校验一次商图。线程共享只读图，各自持有工作区、DAG 边记录数组和局部累加向量。

- `--timeout` 默认 1,800 秒，限制一次会话的墙钟时间，覆盖启动、加载、计算和读写。超时后监督进程可终止子进程，回收过程也需要时间。
- `--reserve-gib` 默认 1 GiB，约每 50 毫秒检查一次**整个系统的可用内存**。低于预留线时，启动前返回 `resource_not_run`，运行中可触发 `resource_limit`。这项参数不限定单个进程的内存用量。
- `--cpu-affinity` 可选，指定子进程允许使用的逻辑 CPU。编号须升序、无重复、在当前可用范围内，数量至少达到请求线程数。续算需保持实际 CPU 亲和性不变。

每个线程的 DAG 数组额外占用 `4 × 核心有向邻接项数 + 8 × (核心节点数 + 1)` 字节。YouTube 的 8 线程合计约 170.48 MiB，as-skitter 的 12 线程约 1,128.70 MiB。`last_checkpoint` 中的 `base_workspace_bytes`、`dag_workspace_bytes` 和 `local_total_bytes` 分别记录三类数组容量，进程实际峰值另见会话记录。

成功提交后终端输出 `checkpoint 0: committed 2048/3964 core groups; work=...s`。编号从 0 开始，`work` 仅计本块线程执行与归并。清单只保留最后一块的摘要，无法从中重建全部分块的耗时分布。

会话记录 `session_*.json` 中的 `t_supervised_total` 是监督墙钟。超时或资源中止也可能留下会话记录，手动强制中断可能来不及写入。汇总时只合计实际留存的记录，不含会话之间的停顿。

<a id="resume-demo"></a>

## 6. 在 Facebook 上演示暂停与续算

先按[使用说明第 2 节](../使用说明.md#2-准备数据与运行环境)准备数据和虚拟环境，在项目根目录的同一个 PowerShell 窗口依次运行以下命令。示例使用交付缓存，把结果写到全新目录。

**第一次只提交一块。** 保存终端打印的目录名，后续恢复要用到它。

```powershell
$run = "results/demo_resume_facebook_$(Get-Date -Format yyyyMMdd_HHmmss_fff)"
Write-Host $run
.\.venv\Scripts\python.exe -m parallel_bc quotient-run `
  --data-dir DATASET --dataset facebook_opt4t_20261115_csr `
  --run-dir $run --kernel dag --checkpoint-mode snapshot `
  --threads 4 --batch-size 4 --chunk-size 2048 --seed 45 `
  --timeout 300 --reserve-gib 1 --max-chunks 1
```

**读取进度。** 正常暂停时命令返回 `status=ok`，运行清单显示 `paused`、2,048 组、1 次提交。长任务也可从另一个窗口定期读取清单，先将 `$run` 设为相同目录。进度按块更新，`paused` 在运行期间也可能出现。

```powershell
Get-Content -LiteralPath "$run/manifest.json" -Raw -Encoding UTF8 |
  ConvertFrom-Json |
  Select-Object status, completed_core_groups, generation, exact_all_sources
```

**继续完成剩余 1,916 组。** 重新打开终端时，将 `$run` 赋为上一步保存的实际目录名，跳过生成时间戳的命令。

```powershell
.\.venv\Scripts\python.exe -m parallel_bc quotient-run `
  --data-dir DATASET --dataset facebook_opt4t_20261115_csr `
  --run-dir $run --resume --kernel dag --checkpoint-mode snapshot `
  --threads 4 --batch-size 4 --chunk-size 2048 --seed 45 `
  --timeout 300 --reserve-gib 1
```

本次应新增 1 块，完成 3,964 组，覆盖全部 4,039 个源点。可继续执行[第 9 节的只读审计](#audit)。两张小图的正式实验记录见[小图全源结果](RESULTS.md#small-graph-dag)，两张大图的启动命令见[数据处理命令](../README.md#数据处理命令)。

<a id="compatibility"></a>

## 7. 检查点兼容性与代码指纹

[命令分发](../src/parallel_bc/cli.py)将计算内核和检查点格式分开选择。`--checkpoint-mode auto` 在新建时为 `dag` 选择双快照，为 `legacy` 选择逐块文件。续算时 `auto` 按清单判断保存方式，内核仍要按原任务选择。

| `manifest.json` 的 `format` | `--kernel` | `--checkpoint-mode` | Python 模块 |
| --- | --- | --- | --- |
| `LinkRadar-quotient-dag-snapshot-v1` | `dag` | `snapshot` | [quotient_snapshot](../src/parallel_bc/quotient_snapshot.py) |
| `LinkRadar-quotient-dag-checkpoint-v1` | `dag` | `chunks` | [quotient_checkpoint_dag](../src/parallel_bc/quotient_checkpoint_dag.py) |
| `LinkRadar-quotient-checkpoint-v1` | `legacy` | `chunks` | [quotient_checkpoint](../src/parallel_bc/quotient_checkpoint.py) |

例如，历史 YouTube 进度约 8.06% 的任务使用 `legacy`，恢复时必须显式指定该内核。后来用 DAG 逐块试跑的任务仍需 `dag`。四张图交付的全源结果都属于第一行。

恢复时比对原图和核心图指纹、树映射、源组计划、代码、Python 及 NumPy、Numba、llvmlite 版本、实际 CPU 亲和性、线程数、批次、分块和种子等身份字段。每次会话可调整 `--timeout`、`--reserve-gib` 和 `--max-chunks`。如果想换内核、线程数或分块大小，请另建任务。

[检查点指纹实现](../src/parallel_bc/checkpoint_fingerprint.py)按固定顺序读取各格式指定的 Python 文件，只将 CRLF 转为 LF，再把文件名和内容送入 SHA-256。数据文件、缓存、快照及最终数组继续按原始字节核验。旧版也将检查点模块自身计入指纹，本次修复分别登记三种格式的新旧指纹对应关系，覆盖原实验、全 LF 和全 CRLF 三种旧源码布局。

| `code_match_kind` | 含义 |
| --- | --- |
| `exact` | 清单中的代码指纹与当前指纹相同 |
| `compatible_v1` | 历史指纹和当前指纹同时命中已核对的 v1.0.0 对应关系。续算保留清单中的原指纹 |
| `mismatch` | 未知指纹或其他源码差异。即使文件完整，续算和大图网页导出仍会拒绝复用 |

源码兼容规则只适用于明确核对过的组合，后续更改计算代码须重新评估。哈希用于校验完整性，不能认证文件来源。

## 8. 最终结果与文件含义

| 检查点清单的 `status` | `result_kind` | 可用内容 |
| --- | --- | --- |
| `paused` | `incomplete_core_accumulator` | 已提交的核心累计贡献，可用于恢复，尚未得到原图分数 |
| `complete` | `exact_centrality` | `exact_all_sources=true`，已完成原图恢复和全源分数发布 |

若所有源组已提交，程序还需校验原始源点覆盖数、恢复原图并写出下列文件。只有清单更新为 `complete` 且输出哈希核对通过，才能使用最终结果。若恰好在写最终文件时中断，`--resume` 可从已提交的核心总量重新恢复和发布。

| 文件 | 内容 |
| --- | --- |
| `contributions.npy` | 原图所有源点的有序贡献总和 |
| `bc_raw.npy` | 有序贡献除以 2 得到的无向原始介数 |
| `bc_normalized.npy` | 按原图总节点数归一化的介数 |

取值时通过配套商图的 `original_ids.npy` 将数组下标映射到节点 ID。示例见 [YouTube](Youtube全量处理报告.md#result-files) 和 [as-skitter](as-skitter全量处理报告.md#result-files)。

其他实验入口另有 `result_kind`。`source_subset_contribution` 记录选定原始源的未缩放贡献，`ordered_all_source_contribution` 记录全部原始源的有序贡献，`core_structure_diagnostic` 记录核心图结构诊断。它们与上表的两种检查点状态分开解释。

<a id="audit"></a>

## 9. 只读审计双快照

对第 6 节刚完成的任务运行以下命令。核验交付的原始 Facebook 结果时，将 `$run` 换成 `DATASET/results/small_graph_dag_4t_20261115/facebook`。

```powershell
.\.venv\Scripts\python.exe -B scripts/audit_snapshot.py $run `
  --quotient DATASET/processed/facebook_opt4t_20261115_csr_treeq
```

[审计脚本](../scripts/audit_snapshot.py)只读取运行目录与商图，检查图和映射、计划、计数、有效快照及已发布的最终文件哈希。解读输出时分三步。

1. `status=verified` 表示文件和覆盖信息通过审计。中途暂停的任务也可以通过这项检查。
2. `run_status=complete` 且 `exact_all_sources=true` 表示结果已完整发布。
3. `code_matches_current=true` 表示源码兼容。新建示例应显示 `exact`，核验 v1.0.0 与 v1.0.1 共用的四份历史结果时应显示 `compatible_v1`。若为 `mismatch`，快照审计会单独报告 `code_matches_current=false`。

只读审计不比对本机依赖版本和 CPU 亲和性，也不重新计算介数。两张大图的数值核验范围见 [YouTube 报告](Youtube全量处理报告.md#verification) 与 [as-skitter 报告](as-skitter全量处理报告.md#verification)。

## 10. 历史逐块文件模式

`chunks` 模式的每个 `chunk_000000.npy`、`chunk_000001.npy` 等文件只包含对应块的贡献。程序先写入文件、刷新并原子替换，计算哈希后再提交清单。重启时逐块检查顺序、范围、源数量、哈希及向量形状和类型，再按顺序求和。未被清单引用的文件由下一次计算重新生成。

这种格式便于追查单块，但要为剩余计划预留磁盘。以 YouTube 每块 1,024 组为例，全程共 460 块，单块约 3.59 MiB，保留所有贡献文件约需 1.61 GiB。

- [audit_checkpoint.py](../scripts/audit_checkpoint.py) 适用于两类逐块任务。命令行调用会在运行目录写入 `audit.json`。
- [verify_youtube_checkpoint.py](../scripts/verify_youtube_checkpoint.py) 用原始 CSR 重新计算首块对应的原图源子集。该历史脚本固定读取 `data/processed/`，在 `results/` 下写出新验证目录，并指定逻辑 CPU 0、2、4、6。

历史实验见[持续负载与恢复](RESULTS.md#checkpoint-evidence)和 [DAG 边记录对照](RESULTS.md#dag-recording-results)。
