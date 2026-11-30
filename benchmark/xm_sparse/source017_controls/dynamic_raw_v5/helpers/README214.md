# 动态 NoPD 独立 raw 数值诊断 214

214 是独立目录与 `same_trajectory214_v1` recipe。冻结 source017 和 online 202 原件保留。当前只有 CPU/接口验收；尚未执行 GPU、模型、P2P 或新性能实验。

Target 继承已审 152 的 resident-summary / separate-attention CPU DDR baseline，使用 fresh client R4、16K、O512、dynamic mixed-B；target pool 仍为 R14/cap79104，hot4096、topK2048、page64、seed1729、Graph B1…14。它先验证记录与数值证明入口，不能据此声称两个新机制收益。

214 在线阶段只记录：cache 写入前的完整 BF16 prefill K/V；每个实际 decode ×48 层的 Q、当前 prewrite K/V、attention output、actual positions/locations、slot/length、Graph COPY epoch。成功路径也写 actual bytes。实际 gather 的 selected K/V 和实际 backing_bounds 在 float 转换前按连续 BF16 uint16、小端、C order 计算 SHA256，连同 shape/dtype/order/endianness保存。摘要仍是 Quest backing 域，未直接捕获 DMA prefetch score buffer。

单个 gzip payload 顺序保存 bytes，gzip NDJSON index 对每个 blob记录 offset/size/SHA，并逐事件 hashchain。terminal只声明完整记录，`raw_numerical_proof=false`、`full_model_greedy_proof=false`；不保存 GPU flags 作为数值证明。

模型停止并通过原 owned-container/NUMA 清理门后，`raw214.py` 逐事件读取 index/payload，只建立一份完整独立 prewrite history，按 RID/input row/slot generation/token history/ordinal 重建摘要、Quest选择、selected KV与same-Q FP64 attention。实际 selectedKV/bounds SHA与独立重建字节一致，output按原 atol/rtol；完整48×511覆盖才能通过。CLI还要求冻结 recording config 与原始 target trajectory，并以实际 batch/Graph/sample和sealed raw字节交叉绑定。任何缺失、篡改或早期终止均拒绝。

完整模型正确性仍需要独立 baseline original full512 greedy ID/LP（原 LP atol0.02）及原 fixed-reference/bitwise 门。独立 attention raw 证明不覆盖 projection、MLP、logits或MPU/P2P，也不替代性能实验。

在线不分配完整6.187GiB CPU oracle历史，也不执行每层FP64。真实 Linux synthetic Qwen shape 测量表明原oracle函数约37.88ms/请求层，R4×511×48的算子工作量约62分钟；不包括 GPU、D2H、hash/压缩/I/O、模型baseline。这个结果是工作量估计，不是模型性能。

R4独立历史6.187GiB（offline才分配）；全部成功raw payload未压缩约10.68GiB，实际gzip比率未知。配置单列payload16GiB、index/trajectory8GiB、disk reserve12GiB，CPU record/offline transient各512MiB、offline CPU reserve12GiB；全程不计入原target cache+backend8GiB。需要真实运行前再次检查总DDR/原allowedNUMA、GPU workspace/Graph banks、磁盘余量和所有ownership清理门。资源不足拒绝，不缩短full512。

214的静态bank COPY/add Graph设计来自202，但真实GPU replay与实际byte ingress仍待一次独立授权诊断。不能用Python capture回调或CPU fake Graph当成GPU证明。
