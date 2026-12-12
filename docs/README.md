# LinkRadar 技术文档

Facebook 样本中，58 号节点只有 12 个邻居，按度数排第 2,918，按介数却排第 9。为什么有些位置连接不多，却经常出现在其他节点之间的最短路径上？如果移除这些位置，网络会怎样变化？

LinkRadar 用四张真实网络研究这两个问题，同时考察如何在一台多核笔记本上完成百万节点、千万条边的全源介数计算。

[在线查看结果](https://lyx0902.github.io/LinkRadar/) · [下载实验数据](https://github.com/lyx0902/LinkRadar/releases/download/v1.0.1/DATASET.zip) · [使用说明](../使用说明.md) · [实验报告](RESULTS.md)

<a id="project-guide"></a>
<a id="project-guide-content"></a>

## 1. 研究目标

**网络分析**关注哪些节点连接了原本相隔较远的区域。项目先计算每个节点的介数，再用固定排名移除实验，对比按介数、按度数和按随机顺序移除同样多节点时，剩余最大连通分量有多大。

**高性能计算**关注完成同一项统计需要多少次遍历、多少次内存访问和多少时间。LinkRadar 保留原始 Python 实现用于对照，在优化链路中分别考察图的存储方式、计算内核、任务分工和中断恢复。

## 2. 怎样理解关键节点

| 指标 | 回答的问题 | 示例 |
| --- | --- | --- |
| 度数 | 直接相邻的节点有多少？ | Facebook 的 107 号与 1,045 个节点相连。 |
| 介数中心性 | 其他节点对之间的最短路径，有多少份额经过这个节点？ | ca-GrQc 的 13801 号度排名第 42，介数第一。 |
| 割点 | 单独移除它，连通分量的数量会增加吗？ | Facebook 的 1085 号介数排第 5，移除它后原图仍连通。 |

如果一对端点之间有两条同样短的路径，节点只出现在其中一条上，就从这对端点得到 1/2 份中转贡献。程序对所有可达端点对累计这类份额，排除节点自身作为端点的情况。[五节点手算](Algorithm.md#hand-example)给出了从一次搜索到全图排名的完整过程。

本项目中的**全源精确**指每个原始起点都参与计分，没有抽样外推分数。数值计算使用 `float64`，不同线程归并顺序可能带来舍入差异。

## 3. 两条计算路径

![两条 Brandes 路径先分别计算有序贡献，再对原图统一缩放，经过分层核验后开展节点移除实验和网页展示](figures/pipeline.svg)

### 原图 Python 路径

按原始 ID 建立连续索引，在完整邻接表上运行 Brandes。串行和多进程共用一个单源内核。多个进程各自处理一批起点，主进程汇总贡献。这条路径提供了 Facebook、ca-GrQc 的基准结果和多进程实验记录。

### 优化路径

1. **准备图。** 用 CSR 的两组连续数组记录邻接关系，另存原始 ID。逐层分离外围树，保留核心图、树边、锚点映射和每个锚点代表的节点数。
2. **计算核心贡献。** Numba 编译的带权 Brandes 以核心源组为任务单位。各线程共享图，在自己的工作区内完成 BFS，记录最短路径后继并反向累积。
3. **提交和恢复。** 每块完成后归并贡献，交替写入两个快照。全部源组完成后，程序一次性补回外围树和锚点贡献，恢复原始节点顺序。

两条路径都对原图有序贡献做一次无向修正，再按原图节点总数归一化。分数按原始 ID 使用。例如 ca-GrQc 的 13801 号在数组中的下标是 2714。网页展示已经导出的结果，切换网络不会触发全图计算。

## 4. 四张网络的处理规模

输入统一为无权无向简单图。清洗保留已知节点，移除自环，合并重复无向边，保留全部连通分量。下表同时列出原图规模和优化后实际需要执行的核心遍历数。

| 网络 | 节点和边的含义 | 节点 / 无向边 | 分量数 / 最大分量节点 | 核心源组 |
| --- | --- | ---: | ---: | ---: |
| Facebook | 匿名用户与好友关系 | 4,039 / 88,234 | 1 / 4,039 | 3,964 |
| ca-GrQc | 广义相对论与量子宇宙学论文作者及合著关系 | 5,242 / 14,484 | 355 / 4,158 | 3,920 |
| YouTube | 用户与好友关系 | 1,134,890 / 2,987,624 | 1 / 1,134,890 | 470,164 |
| as-skitter | traceroute 测量得到的互联网拓扑节点和连接 | 1,696,415 / 11,095,298 | 756 / 1,694,616 | 1,464,020 |

三处数据细节会影响复现结果。

- **ca-GrQc** 的非自环无向边在文件中正反各出现一次。14,484 条普通边和 12 个不同自环合计 14,496 条。移除自环后仍保留 5,242 个节点。[原文件审计](node_insights/real_data_audit.json)
- **YouTube** 使用手工下载的 KONECT 格式文件，原始 ID 从 1 开始。使用交付包查询节点时，务必配对相同编号的缓存和结果。
- **as-skitter** 的文件头提到 22,622 个零度节点。实际边表出现 1,696,415 个不同 ID，缓存中孤立点为 0。解析器没有依据注释额外构造节点。

## 5. 实验成果

- **全源计算。** 从已有商图缓存出发，Facebook 和 ca-GrQc 的单次监督墙钟分别为 2.172 秒和 1.528 秒。YouTube 两次会话合计约 2 小时 30 分 37 秒，as-skitter 四份现存会话合计约 13 小时 36 分 31 秒。合计不含会话间停顿，人工中断可能未留下记录。[计时范围与原始证据](RESULTS.md#full-results)
- **数值核验。** 两张小图的 Python 结果经 NetworkX 全节点对照，优化结果再与 Python 分数逐点比较。两张大图核验了源覆盖、文件完整性、分数关系和全部外围节点。as-skitter 另有 755 个小分量通过 NetworkX 核验。两张大图的最大分量均未做独立全源逐点重算。[验证范围](RESULTS.md#validation)
- **结构发现。** 在请求移除 20% 节点时，Facebook 按介数移除后的最大分量约占原图 17.83%，按度数移除则为 65.81%。其他三张图在该比例下，按度数移除留下的最大分量更小。实际应用中可先用排名筛选位置，再结合合作关系、实际路由或业务负载进一步调查。[四图失效实验](RESULTS.md#removal)

## 6. 从问题定位到实现

| 想了解的环节 | 代码入口 | 关键工作 |
| --- | --- | --- |
| 命令与输入 | [cli.py](../src/parallel_bc/cli.py)、[data.py](../src/parallel_bc/data.py)、[generators.py](../src/parallel_bc/generators.py) | 导入真实边表，生成 ER、BA、SBM 合成图，分发计算命令 |
| 基线与参照 | [brandes.py](../src/parallel_bc/brandes.py)、[parallel.py](../src/parallel_bc/parallel.py)、[validation.py](../src/parallel_bc/validation.py) | 单源计算、多进程调度、无向修正和 NetworkX 对照 |
| 数组与并行 | [csr.py](../src/parallel_bc/csr.py)、[compiled.py](../src/parallel_bc/compiled.py)、[compiled_threads.py](../src/parallel_bc/compiled_threads.py) | CSR 缓存、Numba 工作区和线程归并 |
| 结构优化 | [tree_quotient.py](../src/parallel_bc/tree_quotient.py)、[quotient_brandes.py](../src/parallel_bc/quotient_brandes.py)、[quotient_dag_experiment.py](../src/parallel_bc/quotient_dag_experiment.py) | 树分解、带权依赖、有效边记录和原图恢复 |
| 任务管理 | [large_benchmark.py](../src/parallel_bc/large_benchmark.py)、[quotient_snapshot.py](../src/parallel_bc/quotient_snapshot.py)、[指纹规则](../src/parallel_bc/checkpoint_fingerprint.py) | 监督预算、双快照、续算兼容性 |
| 结果核验 | [audit_snapshot.py](../scripts/audit_snapshot.py)、[benchmark.py](../src/parallel_bc/benchmark.py) | 双快照只读审计、基线实验与计时 |
| 结构实验 | [小图](../src/parallel_bc/robustness.py)、[YouTube](../scripts/export_youtube_web.py)、[as-skitter](../scripts/analyze_as_skitter_robustness.py) | 固定排名移除与连通性统计 |

## 7. 文档阅读导航

| 阅读目标 | 建议顺序 |
| --- | --- |
| 下载、查看或现场复算 | [使用说明](../使用说明.md) → [暂停与恢复示例](Pipeline_and_Checkpoints.md#resume-demo) |
| 理解为什么算得对、算得快 | [Brandes 算法](Algorithm.md) → [CSR、Numba 与 CPU 并行](CSR_and_Numba.md) → [树商图与边记录](Graph_Optimization.md) |
| 了解运行机制和优化决策 | [计算链路与检查点](Pipeline_and_Checkpoints.md) → [YouTube 提速历程](Youtube提速历程.md) → [实验跟踪表](RESULTS.md#experiment-plan) |
| 核对排名、性能和数据 | [实验与结果](RESULTS.md) → [YouTube 全量报告](Youtube全量处理报告.md) · [as-skitter 全量报告](as-skitter全量处理报告.md) |
| 查看图表和网页 | [两张小图的自动生成附件](node_insights/report.md) · [网页各分栏与导出方式](../web/linkradar/README.md) |

## 8. 参考与来源

- 算法：Ulrik Brandes, *A Faster Algorithm for Betweenness Centrality*, 2001，[DOI](https://doi.org/10.1080/0022250X.2001.9990249)。
- 对照语义：[NetworkX betweenness_centrality 公共API](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.centrality.betweenness_centrality.html)。
- Facebook：[官方说明](https://snap.stanford.edu/data/ego-Facebook.html)、[合并边列表](https://snap.stanford.edu/data/facebook_combined.txt.gz)。引用 McAuley & Leskovec, *Learning to Discover Social Circles in Ego Networks*, NIPS 2012。
- ca-GrQc：[官方说明](https://snap.stanford.edu/data/ca-GrQc.html)、[边列表](https://snap.stanford.edu/data/ca-GrQc.txt.gz)。引用 Leskovec, Kleinberg & Faloutsos, *Graphs over Time: Densification Laws, Shrinking Diameters and Possible Explanations*, KDD 2005。
- YouTube：本项目实际使用手工下载的 [youtube.zip](https://github.com/dange-academic/real_network_datasets/blob/main/PRE2020/youtube.zip)，解压得到 KONECT 格式边列表；数据集含义与统计可参考 [KONECT YouTube friendships](https://konect.cc/networks/com-youtube/)。本次结果及节点编号以实际导入文件和[全量处理报告](Youtube全量处理报告.md)为准。
- as-skitter：数据集描述和下载地址见 [SNAP as-skitter](https://snap.stanford.edu/data/as-skitter.html)，其页面引用 Leskovec、Kleinberg 和 Faloutsos 的 *Graphs over Time*，KDD 2005。本地文件为手工导入，缓存元数据未保留下载网址，不能仅凭名称和规模确认与官方文件字节一致；实际审计与结果见 [as-skitter 全量处理报告](as-skitter全量处理报告.md)。

官方统计、来源描述与本地实际清洗统计分别保留。原文件SHA用于本地一致性核对，没有声称已独立核验官方发布哈希；公开下载也不等于任意再分发许可，使用时保留来源与引用并查看官方说明。
