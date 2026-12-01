# GPU 原生命令缓冲区与 CPU 批量发布

本分支把 Quest 摘要预取接到以下数据通路：

```text
GPU 页面列表 → GPU 生成 [WAIT, COPY, COPY, …, WAIT, COPY, …, READY, COMPLETE]
            → mapped pinned command buffer → CPU 发布 GPFIFO → GPPut → doorbell → CE
```

GPU 生产者完成页面覆盖检查、跨步复用、增量范围计算、字节分段，以及 Hopper 原生命令编码。CPU worker 读取 ready header 后，用整条命令流的 GPU 地址和有效 dword 数发布一次批次；每批写两条 GPFIFO entry（高地址扩展和命令指针），更新一次 GPPut，写一次 MMIO doorbell。

每段开头的原生 `SEM_EXECUTE` 等待 GPU gate 为零。attention、dispatch、combine 的保护 hook 更新同一 GPU gate；CE 在下一处 checkpoint 等待，已经开始的传输完成后再继续。默认 1 MiB 是相邻 checkpoint 之间累计传输字节的上限，多个 COPY 可以共用一段。GPU 在命令流末尾生成两个带系统 flush 的 release，分别通知模型 stage 可读和命令 slot 可复用。

命令流采用 NVIDIA 595.99.02 的 Hopper method 格式：

| 操作 | dwords | 内容 |
|---|---:|---|
| SET_OBJECT | 2 | 绑定 HOPPER_DMA_COPY_A |
| WAIT | 6 | 32 位 EQ semaphore-acquire |
| COPY | 9 | src/dst、字节数、LAUNCH_DMA |
| READY / COMPLETE | 各 6 | flush 后写完成值 |

总 dwords 满足 `14 × 批次 + 9 × COPY + 6 × WAIT`。command buffer 的容量固定在 Graph capture 前分配，每次重放只发布 GPU 产生的有效前缀。

预取对象是 Qwen Quest 的 BF16 min/max 页面摘要。CPU DDR 保存全量 KV 和卸载摘要，GPU 保存双 stage 摘要；CPU 不生成传输地址或逐条发布 COPY／WAIT。`cpu_ranges` 保留原来的分段 CUDA API 路径，`gpu_commands` 选择原生队列路径。

## 构建和验收

独立 publisher 通过 ioctl observer 捕获 CUDA primary VASpace，并创建自有 CE channel。NVIDIA 源码目录只供应固定版本 headers。先构建 publisher，再由 `--exec` 把它通过 `LD_PRELOAD` 加载到测试或服务进程。

```bash
python test/manual/xm_sparse/build_xm_hopper_queue.py \
  --nvidia-source "$NVIDIA_SOURCE_595" --cuda-root "$CUDA_ROOT" \
  --output "$NATIVE_BUILD" \
  --exec env SGLANG_RUN_XM_NATIVE_COMMAND_GPU_TESTS=1 \
  python -m pytest -q test/manual/xm_sparse/test_xm_gpu_commandbuffer.py
```

保存实际 GPU 命令、暂停时状态、完成时状态和计数：

```bash
python test/manual/xm_sparse/build_xm_hopper_queue.py \
  --nvidia-source "$NVIDIA_SOURCE_595" --cuda-root "$CUDA_ROOT" \
  --output "$NATIVE_BUILD" \
  --exec python benchmark/xm_sparse/gpu_commandbuffer_receipt.py \
  --output "$EVIDENCE/gpu-commandbuffer.json"
```

`batched_dma_campaign.py` 提供 `gpucommand-on-demand`、`gpucommand-prefetch`、`gpucommand-prefetch-protected`、`gpucommand-combined`、`gpucommand-combined-protected` 五组。combined 同时启用 TMA fused retrieval and attention；protected 启用三个阶段的 semaphore 保护。CPU DDR／HBM、eager／Graph 模型对照沿用 campaign 的 correctness 入口。

## 计数与内存

`cpu_publication_batches` 和 `doorbell_writes` 来自原生 publisher；`gpu_generated_copy_commands`、`gpu_generated_checkpoint_commands`、`gpu_generated_command_dwords` 来自 GPU 生成的有效命令。原生模式的 `host_batch_api_calls` 为零。同步快照分别核对批次、字节、dwords 和完成数的守恒。

mapped command ring 计入 host；自有 GPFIFO／USERD 的显式 2 MiB 计入外部 RM HBM，64 KiB MMIO 映射单列。ledger 同时记录 Torch 具名 HBM、外部具名 HBM和总具名 HBM。异常关闭时先停止新发布；只有排空传输并销毁 CE channel 成功后才释放内存。失败的 engine 和其 tensor owners 保留到成功重试或进程退出。

参考：XM-Sparse §4.3.2–4.3.3、Figure 8(b)；NVIDIA open-gpu-kernel-modules `595.99.02`，`e394a404108a9ce5bba988c1dddf694dabbd4a43`。
