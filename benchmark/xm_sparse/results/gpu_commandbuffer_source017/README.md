# GPU command buffer 验收结果

GPU 已生成包含 COPY、周期性 semaphore-acquire 和完成 release 的 Hopper 原生命令流，CPU 通过 GPFIFO 整批发布并写 doorbell。跨步预取、按需页面 delta、三个保护阶段均接到该路径。

H800／CUDA 13 实测：641 项 Linux 测试、26 个子测试通过，包括 14 个原生命令缓冲区 CUDA case。双 stage、嵌套保护、跨 stream、下一步需求背压和关闭流程通过。

| 实际 GPU 快照 | 数量 |
|---|---:|
| COPY | 11 |
| semaphore checkpoint | 10 |
| native dwords | 173 |
| 传输字节 | 39,424 |
| CPU batch publication | 1 |
| MMIO doorbell | 1 |

命令发布时 CE 仍被 GPU semaphore 暂停；释放后相同命令流完成，数据逐字节一致。

Qwen3-30B-A3B-Thinking-2507 的 16K 输入、80 token 输出对照通过。CPU DDR 侧分别启用摘要预取、摘要预取与 TMA 融合 attention 组合，并分别与 HBM Quest 对照；两条实验路径均覆盖 eager／Graph，合计八组。主实验 token、logprob 完全一致；生命周期最大 logprob 差为 `9.84576363407541e-5`。1,756 项原始证据检查通过，覆盖 72 个实际 tier 快照。

四个 CPU 组在 round2 结束的同步累计计数一致：11,382 批发布、11,382 次 doorbell、24,208 条 COPY、12,826 条 WAIT、454,176 dwords。CPU 的旧 memcpy batch API 调用为零。GPU 命令 dwords 与实际 provider 发布长度相等，requested／submitted／completed bytes 守恒。

命令 ring 计入 host，自有 GPFIFO／USERD 的显式 2 MiB 计入外部 HBM；Torch 具名 HBM与外部 HBM分开核算。源代码、实际 publisher 库及 102 个证据文件均以 SHA256 校验。

配置和复验命令见 [GPU_NATIVE_COMMANDS.md](../../GPU_NATIVE_COMMANDS.md)，固定结果与证据摘要见 [summary.json](summary.json)。
