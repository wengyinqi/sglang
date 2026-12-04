# 当前完整机制的六组正式消融

模型核心固定为 `7d894e9baaacacabe0165d824473a782bf6d25a2`，核心fingerprint为
`424ac2987567aaa5c0cb86c5d4032d6a560443b69073cf926c78a62b77f25fad`（1,982文件）。
真实git archive SHA256为
`bb83695209b71bd8dac339c389330d3baf23b4ffdb344f0ac54c8c555112ede4`。
本轮使用git archive的LF源码字节；上一轮验收snapshot的CRLF fingerprint单独保留。
实验使用已有单H800、BF16 Qwen3-30B-A3B-Thinking-2507、NoPD、冻结16K真实文档。
TopK2048、hot4096、page64、物理KV池98,304 slots、CPU DDR ratio2；正式性能固定
actual B4、CUDA Graph、512输出、3次独立重复。同batch实验保留cohort barrier；
每个请求在自身prefill完成时返回首token，等待其余请求进入首个token间隔。
分别报告客户端TTFT、TPOT/TBT、匹配稳态scheduler间隔、CUDA forward时间。

| 展示名称 | 实际arm | 变化 |
|---|---|---|
| baseline | baseline | 原CPU DDR HiSparse，摘要驻留HBM |
| resident-full | fused-resident-full | 完整resident-priority TMA attention融合 |
| native-on-demand | gpucommand-on-demand | GPU原生命令＋CPU批量发布，摘要按需取回 |
| native-prefetch | gpucommand-prefetch | 加跨层和跨步预取 |
| combined | gpucommand-combined-resident-full | 完整融合＋原生摘要预取 |
| protected-combined | gpucommand-combined-resident-full-protected | 再加CE semaphore阶段保护 |

八项显式对照：baseline→resident-full、baseline→native-on-demand、
native-on-demand→native-prefetch、native-prefetch→combined、resident-full→combined、combined→protected-combined、
baseline→combined、baseline→protected-combined。每项先在同一次重复内计算比例，
然后汇总三重复和df2的95%区间。

native-prefetch→combined保持原生摘要卸载与预取配置一致，直接比较加入完整attention
融合的收益；resident-full→combined保持融合路径一致，比较加入摘要卸载与预取的
收益。combined→protected-combined再单独比较CE semaphore阶段保护。
八项对照共用现有六arm样本，无需增加模型运行。`phase1_review.py`核验配对集合、
三重复及实际batch，并把全部八项写入CSV、HTTP四指标及same-batch图表。

## 运行顺序

先在原生publisher已经构建并加载的现有H800容器中执行。`run_h800.sh`本身不自动
加载原生publisher；使用此前GPU commandbuffer验收的`build_xm_hopper_queue.py --exec`
包装或Root的固定publisher部署入口。

```bash
python benchmark/xm_sparse/phase1_campaign.py --phase correctness \
  --model /models/qwen --workload /data/frozen-xm-qwen-20261127/workload.json \
  --batch-size 4 --output-dir /results/results/phase1-correctness --execute

python benchmark/xm_sparse/phase1_campaign.py --phase performance \
  --model /models/qwen --workload /data/frozen-xm-qwen-20261127/workload.json \
  --batch-size 4 --output-dir /results/results/phase1-performance \
  --correctness-campaign /results/results/phase1-correctness/campaign.json --execute

python benchmark/xm_sparse/phase1_review.py \
  --campaign /results/results/phase1-performance/campaign.json \
  --correctness-campaign /results/results/phase1-correctness/campaign.json \
  --batch-size 4 --output-len 512 --max-total-tokens 98304 \
  --output-dir /results/results/phase1-analysis --plot
```

correctness使用四个16K输入、80输出，完整CPU/HBM eager/Graph、短请求复用和
abort/retract检查；性能使用单个16K长度bucket、C4、4请求、512输出。
`--execute`省略时只生成计划。
Windows规划会校验固定commit的Git blob与工作树仅有CRLF差异，同时保存实际工作树
fingerprint和canonical Git blob fingerprint。Linux执行仍严格要求实际源码字节为
上面的`424ac...`，不以canonical fingerprint替代实际执行源码。

验收保留18个正式样本和原始HTTP/SSE、forward trace、实际Graph、RID/ordinal、
具名memory ledger、原生发布counter。实际decode batch必须每个forward都是B4。
传输样本校验GPU commands、GPFIFO/MMIO backend、COPY/WAIT/dword格式、字节和
批次守恒；protected与unprotected采用同一1MiB分段上限。

## 独立Nsight诊断

正式性能在未profiling的进程执行；然后对六个实际arm分别运行现有
`benchmark/xm_sparse/profile_decode.py`，固定B4、16K、256输出、96捕获步骤、
16稳态触发步骤。例如：

```bash
python benchmark/xm_sparse/profile_decode.py \
  --correctness-campaign /results/results/phase1-correctness/campaign.json \
  --arm gpucommand-combined-resident-full-protected --input-len 16384 \
  --batch-size 4 --output-len 256 --profile-steps 96 --stable-steps 16 \
  --output-dir /results/results/phase1-nsight-protected-combined --execute
```

捕获需挂载实际Nsight工具并保持原生publisher加载。可用以下入口生成六arm顺序脚本，
生成计划时不执行模型：

```bash
python benchmark/xm_sparse/phase1_diagnostics.py --plan \
  --profiles-root /results/results/phase1-profiles \
  --correctness-campaign /results/results/phase1-correctness/campaign.json \
  --output-dir /results/results/phase1-profile-plan
```

完成六组capture后重新核验原始SQLite/profile/trace哈希、实际B4、48层、GPU UUID及
Graph关联，再汇总每层Quest score/TopK、cache plan、packing、TMA retrieval/attention、
Split-K merge，以及全模型Graph的各kernel、Graph envelope、active union和内部空闲。
Nsight另列实际观测的Runtime API、辅助kernel及memcpy活动；原生RM command queue的
COPY/WAIT计数、传输字节和CPU submission平均耗时从正式idle counter回执单独列出。

```bash
python benchmark/xm_sparse/phase1_diagnostics.py \
  --profiles-root /results/results/phase1-profiles \
  --phase1-review /results/results/phase1-analysis/phase1-review.json \
  --output-dir /results/results/phase1-diagnostics
```

`--profiles-root`默认使用表中的六个展示名称作为子目录；已有目录可用
`--profile-map-json`提供展示名称到绝对路径映射。每个目录的`nvml.jsonl`分别汇总GPU
总量；跨整轮采集可通过`--nvml-jsonl`保存总采样统计。输出`phase1-diagnostics.json`、
`layer-stages.csv`、`layer-kernels.csv`、`main-graph-kernels.csv`、`runtime-apis.csv`、
`auxiliary-kernels.csv`和`native-publication-statistics.json`。
另外单列`resident-order-kernels.csv`和`native-gpu-work-kernels.csv`，包含实际
resident ordering、GPU command producer、forward completion publication及dependency/
priority/control kernel。主Graph与Graph外活动分别标scope，保留每次调用和完整capture
的耗时；resident ordering的kernel成本单列，同时其等待区间仍属于cache-plan阶段span。
`phase1-review.json`的性能通过与独立Nsight诊断状态分开保存。

显存记录分别核算KV、Quest持久摘要、hot/LRU/mapping、attention workspace、
外部RM HBM、mapped command ring、allocated/reserved和NVML。
init/Graph warmup/prefill/stable decode的allocated/reserved和NVML采样由外部collector
保存；本入口重放当前idle持久owner账本，逐阶段采样与该账本一起交付，净增量对
baseline计算。

## 独立阶段显存诊断与三路径净增量

`memory_capture.py`用单独server wrapper在spawn后的实际ModelRunner安装hook。
初始化主快照位于`kernel_warmup:enter`；Graph warmup/capture快照位于
`init_device_graphs:exit`；prefill和稳定decode均记录forward的同步enter/exit。
稳定decode要求连续16次真实B4、同request pool集合，然后采四组短probe。
每个prefill/decode entry重置allocator peak，exit保存实际峰值。NVML查询位于同一
同步hook区间，并按GPU UUID匹配。该诊断单独运行，不混入正式性能样本。

具名owner统一跨model、cache、backend和Graph tensor storage去重；RM HBM单列。
Graph private pool直接用实际CUDAGraph pool ID匹配`memory_snapshot.segment_pool_id`。
临时allocator高水保存为`peak - max(entry allocated, exit allocated)`，与持久owner、
Graph pool和allocator总量分开呈现。

```bash
python benchmark/xm_sparse/memory_matrix.py --plan \
  --correctness-campaign /results/results/phase1-correctness/campaign.json \
  --captures-root /results/results/phase1-memory \
  --output-dir /results/results/phase1-memory-plan
```

生成的`run-eight-memory-captures.sh`包含六CPU arm、baseline/HBM Quest、Dense的
8组独立B4/16K/64输出capture、逐组review和最终matrix；需要保持原生publisher加载。
每组review输出`memory-phases.csv`、`memory-owners.csv`和`memory-review.json`。
matrix输出`memory-matrix.csv/json`，按初始化、Graph warmup、prefill、stable decode
的before/after分别列named cache、unique backend、RM、Graph pool、allocated/reserved、
peak和NVML，并按同phase/boundary计算相对Dense净增量。
