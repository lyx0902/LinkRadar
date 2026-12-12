# CSR、Numba 编译与 CPU 并行

[Brandes](Algorithm.md) 每换一个源点都要访问邻接关系、统计路径数量、反向累积依赖。LinkRadar 通过三项工程优化降低重复执行这些步骤的成本。

| 要解决的问题 | 做法 | 起作用的环节 |
| --- | --- | --- |
| 每次遍历需要读取大量邻居 | CSR 用定长整数数组保存邻接关系 | 存储与访存 |
| 逐边计算反复执行 Python 循环 | Numba 把数值循环编译成本机代码 | 单源计算 |
| 各起点的贡献可以独立计算 | 多线程共享只读图，分别累加，最后归并 | 不同起点或源组之间 |

四张图的优化链路还在 CSR 上做了[外围树分解](Graph_Optimization.md#tree-quotient)，将一个或多个原始源点合并为一个核心源组。下文区分原图 CSR 试验和当前 `quotient-run`，尤其注意两者的任务单位与数组大小。

## 1. 原始 Python 实现的主要开销

[`single_source_accumulate`](../src/parallel_bc/brandes.py) 为每个源点创建距离、路径数、依赖数组和按节点划分的前驱列表。BFS 遍历邻居，反向阶段遍历前驱列表。每条边上的索引、条件判断、整数运算和列表操作都可能涉及解释器和 Python 对象。

图越大，重复执行这些操作的代价越明显。先把图存成连续数组，编译器就能根据固定的类型和内存布局生成数值循环。若仍在 Python 中逐项读取 NumPy 数组，解释器的循环和标量访问开销依然存在，因而需要单独测量存储与编译各自的效果。

<a id="youtube-csr"></a>

## 2. CSR 压缩稀疏行存储

### 2.1 两个邻接数组和一份 ID 映射

CSR 全称为 **Compressed Sparse Row**。把邻接矩阵看作每个节点占一行，只存有边的列号。项目中的边均无权，每个已存位置的值都为 1，可以省去数值数组。

设图有 $n$ 个节点、$m$ 条无向边。每条边在两端各出现一次，因此邻接项总数为 $2m$。

| 文件 | 类型与长度 | 含义 |
| --- | --- | --- |
| `indptr.npy` | `int64`，$n+1$ | 每行在邻居数组中的起点，最后一项是总长度 |
| `indices.npy` | `int32`，$2m$ | 依行排列的邻居下标 |
| `original_ids.npy` | `int64`，$n$ | 下标对应的原始节点 ID，按升序排列 |

假设原始边是 `10—20`、`10—30`、`20—40`，其存储方式如下。

```text
original_ids = [10, 20, 30, 40]
indptr       = [ 0,  2,  4,  5,  6]
indices      = [ 1,  2,  0,  3,  0,  1]
```

原始 ID 20 对应数组下标 1。它的邻居位于 `indices[indptr[1]:indptr[2]]`，即 `indices[2:4] = [0, 3]`。用 `original_ids` 映射回去，得到 10 和 40。相邻两个偏移量之差就是度数，起止相同的空行表示孤立节点。

### 2.2 内存布局

两份邻接数组合计占 $8(n+1)+8m$ 字节，再加 $8n$ 字节的原始 ID 映射。数组容量随实际边数增长，无需为所有可能的节点对预留位置。

| 原图 CSR | 节点数 | 无向边数 | `indptr` 与 `indices` 合计 |
| --- | ---: | ---: | ---: |
| YouTube | 1,134,890 | 2,987,624 | 31.45 MiB |
| as-skitter | 1,696,415 | 11,095,298 | 97.59 MiB |

表中容量对应交付包 `processed/*_csr/metadata.json` 的 `adjacency_array_bytes`，不含 ID、缓存文件头、构建临时数组及算法工作区。1 MiB 等于 $2^{20}$ 字节。

一个节点的所有邻居在内存中连续排列，遍历时只需顺序前进。访问邻居的距离、路径数和依赖仍要按邻居下标跳转，所以同样规模的图也可能表现出不同的缓存命中率。

### 2.3 构建和校验

[`csr.py`](../src/parallel_bc/csr.py) 先解析边表，再按原始整数 ID 升序建立连续下标。先收集节点再去掉自环，可保留只在自环中出现的节点。无向边按两端下标从小到大编码并去重，随后生成两个方向的邻接项、排序并构建行偏移。

- `snap` 读取两列整数，跳过空行和以 `#` 开头的注释。as-skitter 使用这个入口，注释中提到的零度节点不会自动补入。
- `konect` 检查 `% sym unweighted` 与规模头，核对实际边行数和 `1..n` 的 ID 范围，保留头部声明的全部节点。YouTube 使用这个入口。

加载缓存时，`load_csr` 默认按只读内存映射访问数组，检查文件 SHA-256、维度、类型、索引范围、行内顺序、无向对称性及图指纹。相同边集合若对应的节点映射不同，图指纹也会变化。

### 2.4 可选操作：从交付边表重新生成缓存

仅查看结果或复算已有图，可直接使用 `DATASET/processed/` 中的缓存。以下 PowerShell 示例演示如何从交付的 YouTube 边表另建一套开发缓存。按[使用说明](../使用说明.md)安装编译依赖，在项目根目录执行。

```powershell
.\.venv\Scripts\python.exe -m parallel_bc data prepare-csr `
  --data-dir data --dataset youtube_example `
  --path DATASET/raw/youtube/youtube.txt --format konect `
  --provenance DATASET/raw/youtube/local_audit.json `
  --timeout 300 --reserve-gib 3

.\.venv\Scripts\python.exe -m parallel_bc data prepare-quotient `
  --data-dir data --dataset youtube_example_csr `
  --timeout 300 --reserve-gib 2
```

第一步生成 `data/processed/youtube_example_csr/`，第二步生成同级的 `youtube_example_csr_treeq/`。两步使用不同的 `--dataset` 参数，第二步接收已生成的 CSR 目录名。请使用不存在的目标目录，避免与既有实验重名。原始输入和处理规模见[数据来源](README.md)及[首次导入实验](RESULTS.md#dataset-first)。

<a id="numba-background"></a>

## 3. Numba JIT 编译

### 3.1 哪些代码被编译

以 [`compiled.py`](../src/parallel_bc/compiled.py) 的普通 CSR 单源内核为例，计算函数使用以下装饰器。

```python
@numba.njit(cache=True, nogil=True, fastmath=False)
```

- `njit` 要求数值函数以 nopython 模式编译。Numba 根据输入数组的类型与布局生成本机代码，无法编译时报告错误。
- `cache=True` 允许保存并复用编译产物。程序在工作线程启动前用两节点小图调用对应内核，预先编译或加载匹配的签名。
- `nogil=True` 允许执行已编译的数值循环时释放 Python 全局解释器锁（GIL），让其他线程也能进入本机计算。
- `fastmath=False` 保持较严格的浮点运算规则。动态分批会改变部分求和顺序，因此仍以数值容差比较结果。

调度、日志、文件读写和错误处理保留在 Python 层。项目把并行性放在外层的任务分配上，单次 BFS 内部没有用 `prange` 拆分邻居循环。

### 3.2 工作数组怎么复用

令 $k$ 为当前内核看到的节点数。原图试验中 $k=n$，商图任务中 $k$ 是核心节点数。每个工作线程有独立的 `CompiledWorkspace`。

| 数组 | 类型 | 容量 | 用途 |
| --- | --- | ---: | --- |
| `dist` | `int32` | $4k$ 字节 | 记录最短距离，未访问为 −1 |
| `sigma` | `int64` | $8k$ 字节 | 记录最短路径条数 |
| `delta` | `float64` | $8k$ 字节 | 记录单源反向依赖 |
| `queue` | `int32` | $4k$ 字节 | BFS 入队顺序，反向读取时充当栈 |

基础工作区合计 $24k$ 字节，此外有 $8k$ 字节的局部累计向量。每个源开始时重新初始化前三个数组，队列只读取本轮写入的有效区间。一轮线程调用中，工作区供该线程领取的所有源复用。双快照运行每处理一个新分块会再次调用线程执行器，工作区的复用范围是当前分块。

普通 CSR 内核由距离判断后继，反向重扫邻接行。商图默认内核 [`DagAccumulator`](../src/parallel_bc/quotient_dag_experiment.py) 另有 `successors` 和 `offsets`，原理和额外容量见[边记录](Graph_Optimization.md#dag-recording)。

### 3.3 最短路径数溢出怎么办

多条等长路线汇合时，最短路径数量可能快速增长。Python 版用任意精度整数，编译版通常使用固定宽度的 `int64`。在把 `sigma[v]` 加入 `sigma[w]` 前，内核先判断

```python
sigma[v] > MAX_INT64 - sigma[w]
```

若条件成立，编译内核停止这个源的计算，外层从头用 Python 大整数重算该源。普通 CSR 调用原始单源函数，商图调用保留端点数量的 `_python_weighted_dependencies`。

之所以可以安全重试，是因为依赖计算与写入局部累计向量分开。发生溢出时，这个源的部分结果尚未计入累计值。依赖和分数始终使用 `float64`，出现非有限值时会报错。回退次数可在对应的 `fallback_sources` 记录中查看，双快照清单只保留最近一块的这项统计。

<a id="compiled-parallel"></a>

## 4. 源点级多线程并行

### 4.1 并行单位

固定一张图，求源点 $s_1$ 的依赖不需要等待 $s_2$ 的结果。可把源点分给不同线程，每个线程读取完整图并单独累加。不同线程即使同时访问同一个节点，也只会改写各自的局部向量。

在 `quotient-run` 中，分配的任务单位变成带有源数量权重的**核心源组**。一个源组内部仍然完成一轮 BFS 和反向累积。全源结果先按核心源组累加，再一次性恢复所有原图节点。

```text
监督进程
└── 计算子进程：加载一次商图、预热编译内核
    ├── 线程 0    共享只读图 + 私有工作区 + 局部向量 0
    ├── 线程 1    共享只读图 + 私有工作区 + 局部向量 1
    └── ……
        ↓ 本块任务全部成功后归并
    本块贡献 → 累计向量 → 提交检查点
```

[监督进程](../src/parallel_bc/large_benchmark.py)负责监测会话墙钟和系统可用内存。各线程在源之间检查超时或取消信号。若长时间停留在本机计算中，外层监督仍可以结束整个计算子进程。

### 4.2 动态分批

[`threaded_contributions`](../src/parallel_bc/compiled_threads.py) 将本次传入的源序列切成微批次，工作线程数取请求值与微批次数中的较小值。实际只用一个工作线程时，直接在计算子进程的主线程中执行。

例如一个分块有 2,048 个源组，`--batch-size 4` 产生 512 个微批次。请求 8 线程时，每个线程先分到一个批次，其余 504 批放入共享队列。线程完成手头工作后再领取下一批。这样的分配可以缓解单个源耗时不均造成的等待。

| 参数 | 影响 | 调小的代价 |
| --- | --- | --- |
| `--batch-size` | 每次从队列领取多少个源组 | 领取次数增加，调度开销上升 |
| `--chunk-size` | 每处理多少个源组提交一次快照 | 线程执行器启动、工作区分配和快照写入更频繁 |

更多分块参数和中断恢复示例见[检查点文档](Pipeline_and_Checkpoints.md#checkpoint)。

### 4.3 覆盖检查与归并

每个线程保留实际处理的源编号和任务记录。全部线程结束后，程序按计划中的序号还原任务次序，核对实际源集合与输入计划完全一致。随后按工作线程编号将各局部向量依次加到第一个向量上，减少额外分配。

如果线程抛出异常，调度器通知其他线程停止、回收已经启动的线程并向上报告，当前未完成的块不会作为有效快照提交。恢复时从此前已提交的状态继续。

### 4.4 增加线程的内存代价

下面的数据来自交付包两份全量任务 `manifest.json` 中的 `last_checkpoint`，均为**该块所有工作线程合计的数组容量**，单位为 MiB。

| 图与线程 | 基础工作区 | DAG 边记录 | 局部累计向量 |
| --- | ---: | ---: | ---: |
| YouTube，8 线程 | 86.09 | 170.48 | 28.70 |
| as-skitter，12 线程 | 402.31 | 1,128.70 | 134.10 |

三列分别对应 `base_workspace_bytes`、`dag_workspace_bytes`、`local_total_bytes`。增加线程会增加私有工作区总量。共享图、全局累计快照、运行库和临时分配另计，数组容量与操作系统采样的驻留内存（RSS）也有不同含义。

<a id="process-parallel"></a>

## 5. 原始 Python 多进程基线

早期 Facebook 与 ca-GrQc 实验使用 Python 串行和 `spawn` 多进程。两者都调用 `single_source_accumulate`。不同进程拥有各自的解释器，能够并行执行 Python 循环，代价是创建进程、传输图和回收结果。

![原图 Python 多进程按起点分批](figures/parallel_sources.svg)

[`parallel.py`](../src/parallel_bc/parallel.py) 为每个进程传入完整邻接表副本，使用两种调度方式。

- `static_batches` 按批次编号对进程数取模，派发到专用队列。
- `dynamic_batches` 使用一个共享队列，空闲进程领取下一个批次。

每个进程只在完成时回传一次局部向量。主进程检查批次覆盖和源数无误后，统一完成无向修正及归一化。

以 Facebook 配对复测的一次动态分批为例，交付文件 `DATASET/results/20261023T061912_984947Z_facebook_paired/workers_0_2.json` 记录了如下分工。

| 工作进程编号 | 历史 PID | 批次数 | 起点数 |
| ---: | ---: | ---: | ---: |
| 0 | 23032 | 8 | 1,024 |
| 1 | 9144 | 8 | 1,024 |
| 2 | 25596 | 8 | 967 |
| 3 | 6788 | 8 | 1,024 |

共 4,039 个起点，按每批 128 个分成 32 批。最后一批有 71 个起点，被进程 2 领取，所以该进程合计处理 $7\times128+71=967$ 个。日志可以核对实际任务归属，逐时 CPU 使用率需要单独测量。

## 6. 怎样评价加速效果

### 6.1 对照实验各自回答什么问题

| 入口 | 改变的因素 | 要比较的结果 |
| --- | --- | --- |
| `large-pilot` | `python_tuple`、`python_csr` 或 `numba_csr` | 完整原图上选定若干起点的运行成本 |
| [`compiled-compare`](../src/parallel_bc/compiled_benchmark.py) | 固定同一批原图源点，交替运行 `python_csr` 与 `numba_csr` | 两套单核实现的时间与全节点贡献差异 |
| [`compiled-scale`](../src/parallel_bc/compiled_scaling.py) | 固定编译内核、图、源点和批次，轮换线程数 | 同一内核的线程扩展效率 |
| `quotient-compare` | 相同原始源集合，比较原图 CSR 与带权商图 | 压缩及恢复后的贡献是否一致，能节约多少时间 |
| `quotient-run` | 按完整源计划分块，可暂停续算 | 全源覆盖、已提交进度和实际会话耗时 |

`compiled-compare` 同时改变了执行方式和前驱管理方式。`compiled-scale` 才固定了同一套内核来研究线程数。两种实验得出的加速比不能直接相乘。

### 6.2 时间字段

| 时间字段 | 统计范围 |
| --- | --- |
| `t_kernel` | 单核试验各源计算时间之和，加载和预热单列 |
| `t_jit_warmup` | 编译或装载缓存、运行微型预热任务 |
| `t_execute_wall` | 线程创建、同步、领取任务、计算、记录及等待线程结束 |
| `t_reduce` | 局部向量归并与有限性检查 |
| `t_execute_reduce` | 从执行开始到归并结束，含中间的源覆盖核对 |
| `t_session_work` | 当前快照会话中新完成的各块 `t_execute_reduce` 之和 |
| `t_supervised_total` | 监督进程记录的整次案例或会话墙钟，包含进程开销、加载、校验、预热、计算、持久化和回收等 |

Python 多进程基线另有 `t_total`，覆盖该次算法调用的启动、执行归并、缩放和清理，`t_steady` 则只包含执行归并和缩放。两个字段均不计数据下载、预处理、NetworkX 验证或绘图。

### 6.3 加速比与并行效率

在同一轮、同一批源点上，按同一计时范围比较 1 线程和 $p$ 线程。

$$
S_p=\frac{T_1}{T_p},\qquad E_p=\frac{S_p}{p}.
$$

线程扩展实验先计算每轮配对比值，再汇总中位数。执行与归并、整例墙钟分别计算。线程之间的任务时间可以重叠，不能把所有任务的墙钟时间相加来代表用户等待时间。

`average_worker_cpu_cores` 等于工作线程 CPU 时间之和除以执行阶段墙钟，描述平均使用了多少份单核 CPU 时间。即使固定逻辑 CPU 允许集合，系统仍可在集合内调度线程。内存带宽竞争、同步和末尾批次不均都可能影响扩展效率，具体原因需结合测量判断。

### 6.4 可选的同源试验

以下命令从 `DATASET/processed/youtube_csr/` 读取既有原图缓存，默认向 `results/` 的新时间戳目录写入试验结果。它们用于比较实现，仅处理选定源点。查看已完成全源结果无需运行。

```powershell
.\.venv\Scripts\python.exe -m parallel_bc compiled-compare `
  --data-dir DATASET --dataset youtube_csr --sources 8 --repeats 3 `
  --seed 42 --timeout 240 --total-timeout 1000 --reserve-gib 2

.\.venv\Scripts\python.exe -m parallel_bc compiled-scale `
  --data-dir DATASET --dataset youtube_csr --sources 64 --threads 1 2 4 `
  --batch-size 4 --repeats 3 --seed 42 --timeout 120 --total-timeout 900 --reserve-gib 2
```

运行目录中的 `manifest.json` 记录参数、状态、原始计时及配对结果，`report.md` 给出汇总。每个成功案例可检查逐源完成日志和贡献向量。以上示例没有指定 CPU 亲和性，历史固定逻辑 CPU 的设置和资源预算见[单核实测](RESULTS.md#compiled-single)和[线程扩展实测](RESULTS.md#compiled-thread)。

## 7. 代码、测试与参考资料

- [CSR 存储测试](../tests/test_csr.py)覆盖格式解析、映射和结构校验。
- [编译内核测试](../tests/test_compiled.py)和[线程调度测试](../tests/test_compiled_threads.py)覆盖数值对照、溢出回退、线程分工和异常处理。
- 相关说明见 [Numba JIT 编译](https://numba.readthedocs.io/en/stable/user/jit.html)、[Numba 与 Python 的语义差异](https://numba.readthedocs.io/en/stable/reference/pysemantics.html)和 [Python 多线程](https://docs.python.org/3/library/threading.html)。
