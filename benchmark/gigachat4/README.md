# GigaChat4-37B-A4B 单 H800 HiSparse 基线

本分支从 `mpu-exp/05-glm-5.3-flash-4gpu-0mpu` 的 `ab3ed322ca` 延展，回移官方 GigaChat4 target 实现（SGLang #50613，`7f00b8e55bac8f644e31e6de8d56c38bbba36d5a`）。

模型固定为 `ai-sage/GigaChat4-37B-A4B`，revision `af4aac63c24348e7bcfce5c3b8fd57824364fb65`。加载原始 FP8 权重，计算激活和主 KV 使用 BF16，保持单 rank、NoPD、无 speculative decoding、关闭 radix/HiCache、prefill 每次一个请求。

32 层中，3、7、11、15、19、23、27、31 层使用 trained DSA，其余 24 层使用 Gated DeltaNet。每个 DSA 层的主 KV 为 512 维 latent＋64 维 RoPE，即 1152 bytes/token/layer。Indexer 使用 RMSNorm、top-k 2048，每层独立选择，无 Hadamard 和 IndexShare。

CPU DDR HiSparse 保存全量 DSA 主 KV，H800 保存每请求 4096-token hot/LRU、index K 和 GDN recurrent state。原生 HBM 对照使用同一 DSA selector；两条路径显式使用 FA3、page size 64 和相同 FP8 MoE。

两条路径使用 FlashInfer TopK，运行入口固定 `SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC=1` 与 `SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK=small`。真实文档正确性入口从 server info 核对实际后端，并从 trace 核对 eager／Graph 的实际执行模式。

实验开启 `--enable-deterministic-inference`，FA3 固定 `num_splits=1`，GDN decode 和 prefill 显式使用 Triton。该配置固定不同 batch 下的数值计算路径，DSA dispatcher 和 trained indexer 保持启用。

性能对照固定计算卡主 KV 物理池容量为 131072 slots，另有 64-slot padding，使原生 HBM 能同时容纳两条 32K 输入及其输出。CPU ratio=2 的逻辑历史 KV 容量为 262144 slots；实际 decode batch 另由 trace 记录。prefill Graph 关闭，decode 分别验收 eager 和 Graph。

两条存储路径的 prefill 均使用 absorbed MLA。运行入口显式设置 `SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD=0`，使 HBM 短输入与 HiSparse 使用相同的投影及 attention 数值路径。

## 已完成的实卡基线

`source015`／`baseline-005` 已在 NVIDIA H800 PCIe 上完成完整 FP8 模型验证。CPU DDR／HBM × eager／Graph 四组通过输出与缓存生命周期验收；12 项 abort-prefill、abort-decode、retract-decode 恢复通过。

固定 LongBench-v2 的 8 篇真实文档，覆盖 8192／32768-token、客户端并发 1／2、四种存储与执行组合、三轮重复，共完成 48 个正确性组合、384 个请求、12288 个生成 token；56 项重复和跨路径对照全部通过，最大 logprob 误差为 0。

性能矩阵使用相同文档、两个输入长度、客户端并发 1／2 和三轮 CPU DDR／HBM 配对，每请求生成 128 token，24 个测量点全部完成，12 组配对的全部生成文本一致。CPU DDR 相对 HBM 的 TPOT 增加 5.94%—8.12%，输出吞吐下降 2.90%—5.04%。同请求、同进度的 batch=1 窗口中，8K／32K 的 CUDA decode 成本分别增加 4.28%／5.74%。表格、具名内存、实际 batch 和逐轮数据见 [实卡结果](RESULTS-20261202.md)及[结果 JSON](results/20261202-baseline005.json)。

CPU DDR 的全量主 KV 后备池为 2304.5625 MiB，GPU Indexer K/scale 为 264.0645 MiB；HBM 对照的 Indexer K/scale 为 132.0645 MiB。backing ratio=2 带来 132 MiB 的 Indexer 常驻分配增量。HiSparse 专属管理张量按实际配置和源码形状核算为 8K 3.3073 MiB／32K 3.8698 MiB，其中 hot/LRU 为 1.0522 MiB。

`source015` 的 Linux 验收为 72 项通过；新增元数据核算工具在 Windows／Linux 各通过 7 项 CPU 测试。

运行源码 commit 为 `7515c13f21e0fc606e0da0cb5015a7ac693daec2`。完整证据保存在 `D:/skyler/mpu-h800-validation/2026-12-02-gigachat4-hisparse-001` 和服务器任务目录的 `results/baseline-005`。

## 运行

模型目录：`/home/user/Workspace/mpu/models/GigaChat4-37B-A4B-af4aac63`。源码与结果目录：`/home/user/Workspace/mpu/gigachat4-hisparse-20261202-001`。运行环境使用已交付的 05 DSA 镜像 `sha256:11ea9dc41949973106269f086e091e94438098fa9603a97091b01284473a25cb`，与分支的 Torch 2.14.1、sglang-kernel 0.4.10 依赖一致。

```bash
export GIGACHAT_SOURCE_ROOT=/home/user/Workspace/mpu/gigachat4-hisparse-20261202-001/source015
cd "$GIGACHAT_SOURCE_ROOT"
bash benchmark/gigachat4/environment_prepare.sh
bash benchmark/gigachat4/run_h800.sh benchmark/gigachat4/verify_checkpoint.py \
  /models/gigachat4 --output /results/results/checkpoint-verified.json
bash benchmark/gigachat4/run_h800.sh benchmark/mpu_stages/model_snapshot.py create \
  --stage benchmark/gigachat4/stage.json --model /models/gigachat4 \
  --reference benchmark/gigachat4/model-reference.json --full-checksum \
  --output /results/results/model-snapshot.json

# 先检查原生模型加载与输出
bash benchmark/gigachat4/run_h800.sh benchmark/gigachat4/native_smoke.py \
  --stage benchmark/gigachat4/stage.json --model /models/gigachat4 \
  --input-lens 8192 --output-len 32 --concurrencies 1 --max-total-tokens 16384 \
  --disable-cuda-graph --execute --output-dir /results/results/native-smoke

# 两条存储路径、eager/Graph、slot reuse、abort/retract恢复
bash benchmark/gigachat4/run_h800.sh benchmark/gigachat4/correctness.py \
  --stage benchmark/gigachat4/stage.json --model /models/gigachat4 \
  --include-hbm --lifecycle --execute --output-dir /results/results/correctness

# 固定真实文档 workload 的重复测量
bash benchmark/gigachat4/run_h800.sh benchmark/gigachat4/freeze_workload.py \
  --source-json /data/source/data.json \
  --source-sha256 15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2 \
  --source-repo zai-org/LongBench-v2 --source-revision 2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9 \
  --source-license apache-2.0 --tokenizer /models/gigachat4 \
  --input-lens 8192 32768 --num-prompts 8 --seed 1729 --output-dir /results/workload
bash benchmark/gigachat4/run_h800.sh benchmark/gigachat4/real_workload_correctness.py \
  --stage benchmark/gigachat4/stage.json --model /models/gigachat4 \
  --model-manifest /results/results/model-snapshot.json \
  --include-hbm --workload /results/workload/workload.json \
  --input-lens 8192 32768 --concurrencies 1 2 --num-prompts 8 --repeats 3 \
  --output-len 32 --execute --output-dir /results/results/real-workload-correctness
bash benchmark/gigachat4/run_h800.sh benchmark/mpu_stages/paired_run.py \
  --stage benchmark/gigachat4/stage.json --model /models/gigachat4 \
  --model-manifest /results/results/model-snapshot.json \
  --include-hbm --workload /results/workload/workload.json \
  --input-lens 8192 32768 --concurrencies 1 2 --num-prompts 8 --repeats 3 \
  --execute --output-dir /results/results/performance
```

`correctness.py` 使用可重复的合成记录，检查 token/logprob 一致性和缓存生命周期。`real_workload_correctness.py` 与性能入口使用相同的 LongBench-v2 文档和固定输入 IDs，覆盖 CPU DDR／HBM、eager／Graph、同路径重复和槽位复用；两个长度桶使用同一批文档及固定顺序。

性能记录客户端 TTFT/TPOT/吞吐量、实际 decode batch、扣除服务端 prefill 的 decode 估算，以及主 KV、index K/scale 和 GDN 的具名池。Graph capture 显存增量由启动 API 另行记录。SLO 与小时成本保留待填。

DeepGEMM 的实际缓存变量 `SGLANG_DG_CACHE_DIR` 显式指向任务目录的 `cache/deepgemm`，首次预编译结果会供后续独立进程复用。

`campaign.sh` 会等待权重完整校验和 GPU 空闲，依次执行以上验收。默认结果保存至任务目录的 `results/baseline-001`；同一版本重启时跳过成功的健康检查与正确性检查，并通过 `paired_run --resume` 恢复完整配对块。失败的正确性尝试保留在独立目录。修改模型实现或实验配置后，设置新的 `GIGACHAT_CAMPAIGN_RESULT` 名称开始一轮。

本次正式实卡结果使用 `GIGACHAT_SOURCE_ROOT=$TASK_ROOT/source015` 与 `GIGACHAT_CAMPAIGN_RESULT=baseline-005`。重新运行时使用新的结果名称，例如 `baseline-006`，保留各轮原始证据。

运行完成后可由 `summarize_results.py --results-root <baseline-005目录>` 从原始 receipt、请求记录和 trace 生成 `summary.json` 与 `summary.md`。恢复证据到其他磁盘后也可重新汇总；表格分别展示客户端指标、实际 batch 的稳定 decode 窗口，以及注册的主 KV、index K/scale、GDN 数据池与状态。

`match_decode_windows.py --results-root <结果目录> --workload <workload.json> --output-dir <结果目录>/matched-decode` 会按固定文档身份和逐请求 decode ordinal 匹配两条路径的连续窗口，输出同 batch、同请求集合、同生成进度的成本对照及生成文本一致性。

`hisparse_metadata.py --server-info <CPU性能组server-info.json> --source-root <Git工作树> --checkpoint-report <checkpoint-verified.json> --output <核算JSON>` 从实际 NoPD 配置核算逐张量的 shape、dtype 和逻辑字节，并绑定模型与源码。输出分别列 hot/LRU、其它 coordinator、full→hot 映射、共用 request 映射及初始 free-page 长度。
