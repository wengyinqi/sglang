# GigaChat4 trained K-index 卸载与预取实验

从单H800 HiSparse基线建立独立实验分支
`research/gigachat4-kindex-dma-prefetch-1gpu-0mpu`。三条CPU DDR路径在同一
源码中分别运行常驻index、按需页面传输、跨层与跨步lookahead。每个64-token
index page保持8192byte FP8 K与256byte FP32 scale；两块GPU stage复用八个DSA层，
完整八层index保存在CPU pinned backing。GPU产生copy与semaphore命令，CPU批量
发布到Hopper GPFIFO并写doorbell。GDN、trained scoring、TopK和主KV hot/LRU沿用基线。

`kindex_campaign.py`依次运行三路真实文档与生命周期正确性、九次正式B4配对、
三路独立显存诊断和三路独立Nsight诊断。真实文档使用同一Giga tokenizer的LongBench-v2
冻结16K/32K输入。正确性覆盖eager/Graph和abort/retract；正式16K/B4每请求输出512token，
四个请求、三轮平衡顺序。首token保持原有SSE发布，仅在正式同batch实验中等待剩余prefill
与HiSparse staging完成后进入decode。

所有对照固定服务端请求容量32与GDN实际33个state slots。容量测量保留普通调度，
使用R8、32K输入、512输出、32篇文档、客户端C8/16/24。`kindex_capacity.py calibrate`
先完成R8正确性和九个真实owner校准点；每路P65536/98304/131072分别核对主KV、
index stage、映射、GDN、native RM与backend的实际分配。`plan`从初始3GiB共同预算求
page64对齐的物理容量，再执行27个目标点。backend按各初始/idle owner的最大值留足，
GDN与native RM各扣一次。目标逐点验收实际physical slots、共同预算、实际batch与客户端指标。

显存结果分开列K向量、scale、host backing、两个stage、管理元数据、native RM、workspace、
Graph池、allocated/reserved与NVML。`kindex_diagnostics.py`使用Nsight中独立NVTX实际
forward范围，连接request集合、sequence和CUDA提交correlation，逐kernel与分项给出耗时，
按观察到的forward数、八个DSA层及24个GDN层归一化。

先在本地生成计划：

```bash
python benchmark/gigachat4/kindex_campaign.py \
  --model /models/gigachat4 --model-manifest /results/model-snapshot.json \
  --workload /results/workload32/workload.json --output-dir /results/index-plan
```

H800运行入口为`run_index_experiments.sh`，需要先设置冻结源码、独立task root、
workload与完整模型manifest路径。脚本复用已有05离线镜像和Giga权重，native publisher
通过`build_index_pages.py --exec`预载，随后串行执行全部验收与测量。

```bash
export GIGACHAT_SOURCE_ROOT=/home/user/Workspace/mpu/gigachat4-kindex-dma-20261204-001/source
export GIGACHAT_TASK_ROOT=/home/user/Workspace/mpu/gigachat4-kindex-dma-20261204-001
export GIGA_INDEX_WORKLOAD=/results/workload32/workload.json
export GIGA_INDEX_MODEL_MANIFEST=/results/model-snapshot.json
bash "$GIGACHAT_SOURCE_ROOT/benchmark/gigachat4/run_index_experiments.sh"
```

`kindex_review.py`从immutable receipt、原始响应和trace重建正确性及同请求同进度窗口；
`kindex_report.py`导出三路显存/TPOT/吞吐CSV与黑白图表，并连接27点容量曲线。
本地与恢复证据放在D盘，GPU运行的原始数据保存在服务器独立task root。
