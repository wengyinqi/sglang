# GigaChat4 XM 融合与 K-index 卸载

本实验以单张 H800 运行 GigaChat4-37B-A4B。所有对照均用 NoPD、关闭 HiCache，且
主 MLA KV 的完整历史数据位于 CPU DDR，计算卡保留 HiSparse 热缓存。

- `resident`：K/scale 常驻 HBM，HiSparse 先 resolve，再调用 FA3。
- `fused-resident`：K/scale 常驻 HBM，由融合 kernel 取回主 KV 并计算 attention。
- `on-demand` / `lookahead`：K/scale 的完整页放在 CPU pinned memory，GPU 保留两个 stage。
  GPU 生成 DMA 命令，CPU 批量提交 Hopper GPFIFO 并敲 doorbell；lookahead 增加跨层和跨步预取。
- `fused-on-demand` / `fused-lookahead`：同时启用两条路径。

主 KV 融合仍沿用 HiSparse 的热缓存分配和 LRU。Planner 标出所选 KV 的来源和
目标地址。计算按 FA3 的 64 列 tile、原 TopK 列顺序、反向 tile 遍历和确定性单 split
调度执行。每个 tile 先发起 HBM 命中行的读取，再发起 CPU DDR 缺页读取；两类记录都由
TMA 放入 shared memory 的原有列位置。QK、online softmax、PV 和缺页回填在同一 kernel
内完成，归一化后直接写 BF16 输出。Prefill 仍用原实现；完整 K/scale 页、训练型
indexer 评分和 TopK 选择保持不变。

融合路径默认使用两级 TMA 缓冲。计算当前 tile 时发起下一 tile 的主 KV 读取；每条
KV 仍只读取一次，只回填缺页。共享同一组 16 个查询头的两条 warp 复用 QK 和
softmax 结果，各自按原有顺序完成一半 PV。可分别用
`SGLANG_GIGACHAT_MLA_FUSED_TMA_STAGES=1` 和
`SGLANG_GIGACHAT_MLA_FUSED_REUSE_QK=0` 做消融。FA3 基线不经过这条路径。

原生 DMA 路径由 GPU 并行检查物理页和 stage 代际，在 GPU 上按物理页顺序合并范围并
直接写出 COPY、优先级等待和完成命令。CPU 发布同一命令批次并敲 doorbell。

使用 `benchmark/gigachat4/run_xm_experiments.sh`。启动时提供 `GIGACHAT_TASK_ROOT`
与 `GIGACHAT_SOURCE_ROOT`，GPU 对照还须沿用已验收的 stage05 镜像、CUDA 与
595.99.02 驱动用户态。`GIGACHAT_NSYS_DIR` 指向已有 Nsight Systems 的完整版本目录
（包含 `bin/nsys` 符号链接和 `target-linux-x64` 目录）。
实验目录包含 `workload32/workload.json`、`model-snapshot.json`、`provider/nvidia-595.99.02`
和 `environment` 下的编译依赖，模型与数据从既有只读挂载读取。

| 模式 | 对照 | 主要读数 |
| --- | --- | --- |
| `smoke` | 16K、B1、48 输出 token，基线、融合、融合加预取 | 模型路径、实际生成结果、DMA 发布和传输回执 |
| `logprob` | 与 smoke 相同的输入和三条路径，捕获每步 greedy ID 和 Top-5 | 首次分叉位置及同前缀下的竞争 token 分数；复核完全一致与 0.02 logprob 误差门槛 |
| `b4-trial` | 16K、实际 B4，融合开关与常驻/预取交叉，每臂同一服务内重复三次 | 四臂的真实吞吐、延迟、HBM 具名分配和匹配的 decode 区间 |
| `budget-trial` | 32K、R8、固定具名 HBM 不超过 3 GiB，四臂 C24，各一次 | 复核预先选定的物理槽数、实际 owner bytes、NoPD 完整请求吞吐和实际 batch |
| `profile-pair` | 各臂独立通过同实现 eager/Graph 与生命周期校验，再做 16K B1 capture | 从 index 打分到 attention/merge 的依赖跨度，以及页规划、KV resolve、融合和归并耗时 |
| `b1` | 16K、实际 B1、512 输出 token，K/scale 均常驻，三轮 | 同文档和 decode 位置匹配的 TBT、TPOT、分段 kernel 时间 |
| `b4` | 16K、实际 B4，融合开关与三种 K/scale 模式交叉，三轮 | 按需和预取的成本、组合收益、具名 HBM、TTFT、TPOT、TBT、吞吐 |
| `capacity` | 32K、R8、固定具名 HBM 3 GiB，四臂 C24、三轮 | 热缓存槽位、实际稳定 batch、端到端吞吐及扣除纯 prefill 的 NoPD decode 估算 |

固定 batch 的 benchmark 在首 token 后使用 cohort hold 对齐活跃请求，固定预算
实验关闭 hold。TBT 仅取可直接观察的单 token HTTP 帧时间，TPOT 按请求计算。
主 KV、index K/scale、stage、GDN、native RM、融合 workspace 各自单列，
不将 CPU backing 计入 HBM。Nsight 与计时分开执行。
