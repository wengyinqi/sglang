# GigaChat 4 H800 运行环境

本分支固定使用 05 GLM 离线运行环境，模型源码由当前 checkout 挂载覆盖。

| 项目 | 固定值 |
| --- | --- |
| Image | `sha256:11ea9dc41949973106269f086e091e94438098fa9603a97091b01284473a25cb` |
| Runtime prefix | `/opt/mpu/ci-stage05` |
| Torch | `2.14.1+cu130` |
| SGLang kernel | `0.4.10` |
| Transformers | `5.19.0` |
| Triton | `3.8.0` |
| FlashInfer | `0.7.2` |
| XGrammar | `0.2.7` |

完整镜像 archive 的大小和 SHA256 记录在 `environment.json`。首次部署时，把该 archive 保存为 `$GIGACHAT_TASK_ROOT/environment/dsa-stage05-image.tar.gz`，再执行：

```bash
export GIGACHAT_TASK_ROOT=/home/user/Workspace/mpu/gigachat4-hisparse-20261202-001
mkdir -p "$GIGACHAT_TASK_ROOT/environment"
cp benchmark/gigachat4/environment*.py benchmark/gigachat4/environment*.sh \
  "$GIGACHAT_TASK_ROOT/environment/"
bash "$GIGACHAT_TASK_ROOT/environment/environment_restore_stage05.sh"
bash "$GIGACHAT_TASK_ROOT/environment/environment_validate_stage05.sh"
```

`environment_prepare.sh` 从镜像内 Triton 包取得 `cuobjdump`，保存内容校验值，并以单文件只读 bind 接入 CUDA 工具链。DeepGemm 使用它读取 JIT CUBIN 的入口符号。

验收入口依次检查完整依赖、BF16 MLA 512＋RoPE64 的 FA3、64-head FP8 indexer、16-key-head／32-value-head GDN、模型与 HTTP 入口导入，以及 Linux 配置测试。FA3、indexer 和 GDN 同时检查 eager 与 CUDA Graph。JSON、日志和 JUnit 结果统一保存至任务的 `environment/`。

模型与服务实验统一由 `run_h800.sh` 启动，使用同一镜像、源码挂载和 CUDA 工具链。

组件验收后，执行 `bash "$GIGACHAT_TASK_ROOT/environment/environment_dummy_probe.sh"` 检查完整的 GDN／DSA 缓存数据通路。它使用 `dummy_stage.json` 的四层随机权重配置，分别运行 CPU DDR 和 HBM 的 eager／CUDA Graph 长短请求、槽位复用、prefill 中止、decode 中止与回收测试。验收生成 256 个 token，为服务控制接口提供可观测的 decode 中止窗口，结果保存至 `results/dummy-stage05-acceptance/`。再次执行时用 `GIGACHAT_DUMMY_RESULT` 指定新的结果目录名。
