042／043 v2 已完成 Windows 82 项 CPU 验收与 Linux 066 的 82 项 CPU 验收。Linux 066 保存了执行参数、原始容器检查、log、XML、终态 JSON，并删除了容器；独立 D 盘 custody 复核另行记录。这些结果只验收复算与拒绝逻辑，目前报告模板接受的容量点仍为 0。

正式复算入口：

```powershell
D:\skyler\.venv-hisparse\Scripts\python.exe -X utf8 `
  D:\skyler\mpu-h800-validation\2026-11-27-xm-sparse-qwen-001\helpers\source017_capacity_raw_review042.py `
  --request <D盘新的完整request.json> --output <D盘新的strict-review.json>
```

请求须满足 `source017-capacity-raw-review-request-v2-schema053.json`，使用 `kind=source017_capacity_raw_review_request_v2`、真实 `GPU_model_measurement=true`、严格 R14／C14、三次 paired repeat 中的一个点。CLI 没有允许 CPU fixture 进入正式数据的选项。字段缺失、重复、来源替换、失败或不完整的原始文件都会拒绝。

`source_tree` 使用完整的 `D:\skyler\source-xm017-capacity054`；该目录由 source017 archive 恢复，重新核过 core1973／benchmark174。archive 未包含外部 `.mpu-source.json`，该 marker 从原 039 custody 原样复制并单独披露；三个非 regular archive links 没有物化，不属于两组已核文件集。仓库当前分支的代码已有后续修改，不能拿来替代冻结 source017。

`artifact_bindings` 为每个实际文件指定唯一逻辑 name、九种已定义 role 之一、D 盘绝对 path、bytes、SHA256、原 Linux origin_path，必要时添加原始 JSON 中的其他 origin_aliases。原始 JSON 不重写路径。它同时绑定压力原始点、计划、授权、终态、校准、参考、stage、实际服务配置、完整 SSE／numeric／native11fields、完整 native／Graph、owned 启动和 teardown 三个文件，以及全部冻结工具和 Linux CPU 依赖。

原 control 的六个 arm／eager-Graph group 需各自绑定原 native manifest、server info、完整 native／Graph、生命周期 baseline 和全部故障条目、三轮原 response／beforeHTTP／response-binding。原 manifest 内嵌的 trace、sidecar、round response 和 beforeHTTP identities 必须与这些文件相同；不能用另一套自洽 raw 替代。原轮 0、2 是 first-R 真实 16K 文档；原轮 1 是 65／4097 synthetic 输入。启动 I6／O8、HEALTH_CHECK I1／O1 和生命周期故障另行归因，不能计入被测 R×511。

036 的原完整 QKV suite、capture config、bootstrap identity、ledger 和八份 snapshot 原始字节，也必须与 control／baseline eager native trace 绑定。042 只复核它们的字节、metadata、RID 和 decode ordinal；不执行张量算子，也不替代独立 035 算术重放。

当前运行依赖为新 060 runner，而不是旧 041／052：runner SHA `cf5268fed34aac1613876c836c456cfc9f1fb201db893b50d8d8958bf02f81d3`，freeze061 SHA `54e9e6bdbb4f938de2643a1b096081259a8f3aa6d271599f51b7d71ccd1a4db2`，实际 Linux CPU45 custody062 SHA `3d809a74502d382b9fa1a34a6b5d16b1029017081cf985ff279914cea6f9772a`。原 numeric034／029 及其 Linux CPU43 的冻结证据也必须准确绑定。

通过的正式 review 可追加到新报告 manifest：

```powershell
D:\skyler\.venv-hisparse\Scripts\python.exe -X utf8 `
  D:\skyler\mpu-h800-validation\2026-11-27-xm-sparse-qwen-001\helpers\source017_capacity_report_append043.py `
  --review <D盘strict-review.json> --output <D盘新的append-manifest.json>
```

`source017-capacity-append-pending043-v2.json` 只是准备模板。追加接口保留封存 ready022 基底，不修改旧 024 或失败 raw，也不自行合并 PDF。PDF 的最终合并与版面检查由报告交付流程执行。

主表使用原 HTTP monotonic 时钟复算 singleton mean／P99 TBT、TTFT、HTTP-close TPOT 和完整 NoPD 吞吐；native perf_counter 值单独列示。压力点全部开启 return_logprob 和 cumulative SSE，只能在相同配置内比较，不能与旧 B4 text-only 表拼成同一性能曲线。扣除被测 RID 的 prefill CUDA 时间仍包含准入、排队、host 和 HTTP 尾部。

8 GiB 是人为统一的 registered cache＋backend 预算。每个真实观察单独核 cache、backend、总量与 headroom，不把不同时间的峰值相加。未暴露的 allocator resolved bytes、active prefill／stable decode 峰值、weights、Graph 私有池、workspace 临时峰值和 NVML 总峰值仍为未知。当前融合实现的主要 HBM 净省来自替换 384 MiB FlashInfer workspace；Qwen 页面 min／max 摘要不能代表论文训练型 K-index。R15／16／17 另见 CPU-design065，必须新协议、same-R 参考／校准和明确授权，不由当前 R14 工具自动运行。
