# LinkRadar

面向无权无向网络的精确介数中心性计算、并行实验与交互式探索工具。

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Numba optional 0.68.x](https://img.shields.io/badge/Numba-optional%200.68.x-00A3E0)](pyproject.toml)

[项目概览](#项目概览) · [功能特性](#功能特性) · [项目架构](#项目架构) · [实际性能](#实际性能) · [使用指南](#使用指南) · [详细文档](#详细文档)

## 项目概览

LinkRadar 分析**无权无向图**中节点在最短路径上的中转作用。项目实现了精确的 Brandes 介数中心性算法，并提供可复现的串行与并行对比实验。本地静态报告可用于探索已有的 Facebook、ca-GrQc、YouTube 和 as-skitter 计算结果。

项目还提供优化计算链路，包括 CSR 存储、Numba 编译内核、源组级线程并行、无损树商图、边记录和断点续算。四张图均已使用该链路完成全源计算及原图节点结果恢复；两张小图也保留原 Python 多进程实验。

## 功能特性

- **精确中心性计算**：使用全源 Brandes 算法计算原始值和归一化值，并在支持的验证案例中与 NetworkX 对照。
- **并行实验**：比较串行、静态分批和动态分批多进程执行，分别记录执行、启动和归并耗时。
- **大图处理**：构建 CSR 和带权树商图缓存，使用编译版源点并行内核与最短路径边记录优化。
- **断点续算**：交替保存累计快照，中断后可恢复已完成的工作；全部源组处理完成后才发布原图节点的最终分数。
- **网络探索**：在静态报告中查看节点排名、搜索 ID、下载 CSV，并探索局部邻域与固定排名节点移除结果。
- **实验记录**：在运行目录中保存配置、环境、图指纹、耗时、验证结果和报告。

## 项目架构

```mermaid
flowchart LR
    G["无权无向图"] --> P["Python Brandes<br/>串行 / 多进程"]
    P --> V["验证与实验报告<br/>Facebook / ca-GrQc"]
    G --> C["CSR 缓存"]
    C --> Q["带权树商图<br/>与原图节点映射"]
    Q --> N["Numba 加权 Brandes<br/>源组级线程 / 最短路径边记录"]
    N --> S["交替累计快照"]
    S --> R["全量完成后恢复原图贡献<br/>无向修正与归一化"]
    R -.->W["完成全源处理:<br/>四张真实图"]
```

两条计算分支都基于 Brandes 算法：一条直接在原图上使用 Python 串行或多进程计算，另一条在商图上使用加权 Brandes，并以 Numba 编译、线程并行和边记录加速。商图保留外围树及其映射，通过源点权重和结果恢复计入原图节点。未完成的检查点保存的是核心累计贡献，并非最终中心性结果。

## 实际性能

以下四张无权无向图均已完成全源介数计算，节点数与边数按项目实际处理后的图统计。

| 图名 | 节点数 / 边数 | 采用链路方式 | 实际处理时间 | 原链路处理时间 | 加速比 |
| --- | ---: | --- | ---: | ---: | ---: |
| Facebook | 4,039 / 88,234 | CSR + 树商图 + Numba，4 线程、边记录和双快照 | 2.172 秒 | 77.31 秒 | 约 35.59×（历史比值） |
| ca-GrQc | 5,242 / 14,484 | CSR + 树商图 + Numba，4 线程、边记录和双快照 | 1.528 秒 | 20.95 秒 | 约 13.71×（历史比值） |
| YouTube | 1,134,890 / 2,987,624 | CSR + 树商图 + Numba 编译加权 Brandes，8 线程、边记录和双快照 | 2 小时 30 分 37 秒 | 约 165 天（外推） | 约 1,577×（估算比） |
| as-skitter | 1,696,415 / 11,095,298 | CSR + 树商图 + Numba 编译加权 Brandes，12 线程、边记录和双快照 | 约 13 小时 36 分 31 秒| — | — |

## 使用指南

### 下载实验数据

[下载 DATASET.zip（v1.0.1，220.56 MiB）](https://github.com/lyx0902/LinkRadar/releases/download/v1.0.1/DATASET.zip) · [查看版本说明与源码](https://github.com/lyx0902/LinkRadar/releases/tag/v1.0.1)

v1.0.1 修复了不同换行格式导致的检查点代码指纹不匹配问题。已下载 v1.0.0 数据包的用户只需更新源码。

数据包包含四张图的原始边表、CSR 与树商图缓存、全源介数结果及实验记录。将压缩包中的 `DATASET/` 文件夹解压到项目根目录，与 `src/` 同级。按[使用说明](使用说明.md)即可核验结果或查询节点，无需重算大图。浏览在线报告或运行下方的 smoke 示例无需下载数据包。

### 快速开始

需要 **Python 3.11 或更高版本**。在本地项目根目录的 Windows PowerShell 中执行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,compiled]"
python -m parallel_bc demo --profile smoke
```

离线 smoke 配置会使用种子 42 生成一张 80 节点的图，运行串行和并行案例，并与 NetworkX 比较。完成后终端会输出 `实验状态：complete；报告：results/.../report.md`。运行目录还包含解析后的配置、环境信息和验证记录。`compiled` 可选依赖用于安装大图处理所需的 Numba；smoke 示例本身不依赖 Numba。已记录的依赖快照见 [requirements-lock.txt](requirements-lock.txt)。本地示例不需要 API 密钥或用户自行配置的环境变量。

### 数据处理命令

将 `DATASET/` 解压到项目根目录，在 `.venv` 中安装 `compiled` 可选依赖后，即可从项目根目录运行以下 PowerShell 命令。两条命令均已指定 `--data-dir DATASET`，直接读取 `DATASET/processed/` 中的树商图缓存，无需重命名或复制数据。若使用本地开发目录 `data/`，可省略该参数。

示例沿用两次全量实验的内核、线程数、批次、分块、种子和 CPU 亲和性。在其他机器上运行时，请按可用逻辑 CPU 调整编号，或删除 `--cpu-affinity` 所在的整行。

#### YouTube 全量计算

```powershell
.\.venv\Scripts\python.exe -m parallel_bc quotient-run `
  --data-dir DATASET `
  --dataset youtube_csr `
  --run-dir results/youtube_full_8t_2048_new `
  --kernel dag --checkpoint-mode snapshot `
  --threads 8 --batch-size 4 --chunk-size 2048 --seed 45 `
  --cpu-affinity 0 2 4 6 8 9 10 11 `
  --timeout 28800 --reserve-gib 1
```

#### as-skitter 全量计算

```powershell
.\.venv\Scripts\python.exe -m parallel_bc quotient-run `
  --data-dir DATASET `
  --dataset as-skitter_csr `
  --run-dir results/as_skitter_full_12t_2048_new `
  --kernel dag --checkpoint-mode snapshot `
  --threads 12 --batch-size 4 --chunk-size 2048 --seed 45 `
  --cpu-affinity 0 2 4 6 8 9 10 11 12 13 14 15 `
  --timeout 28800 --reserve-gib 1
```

首次运行时，`--run-dir` 须指向尚不存在的目录。新结果写入项目根目录下的 `results/`，不会覆盖 `DATASET/results/` 中的历史记录。`--timeout 28800` 将单次会话限制为 8 小时，全量任务可能需要多次会话。

中断或会话超时后，将原命令中的同一运行目录保留，并添加 `--resume` 继续；数据集、内核、线程数、批次、分块、种子及 CPU 亲和性须与原任务一致。终端每提交一块会显示已完成源组数，完整结果在全部源组及原图恢复完成后生成。续算和结果文件说明见[检查点与恢复说明](docs/Pipeline_and_Checkpoints.md)。

### 查看现有报告

访问 [LinkRadar 在线报告](https://lyx0902.github.io/LinkRadar/)可探索四个图网络示例的实验结果。YouTube 与 as-skitter 的资源分别由导出脚本生成。详见 [Web 使用说明](web/linkradar/README.md)。

## 详细文档

| 文档 | 内容 |
| --- | --- |
| [文档入口](docs/README.md) | 项目介绍与阅读路径 |
| [算法](docs/Algorithm.md) | Brandes 推导与中心性定义 |
| [CSR 与 Numba](docs/CSR_and_Numba.md) | 数据表示、编译与并行处理 |
| [图结构优化](docs/Graph_Optimization.md) | 树商图、结果恢复与边记录 |
| [处理链路与检查点](docs/Pipeline_and_Checkpoints.md) | 运行、输出、恢复与兼容性 |
| [实验结果](docs/RESULTS.md) | 实验、验证与限制 |
| [YouTube 全量汇总报告](docs/Youtube全量处理报告.md) | 全源结果、两次会话、正确性核验与限制 |
| [as-skitter 全量处理报告](docs/as-skitter全量处理报告.md) | 全源结果、会话记录、正确性核验与优化实验 |
| [全量耗时估算](docs/Youtube提速历程.md) | 提速历程与有限条件下的外推 |
