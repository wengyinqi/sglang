# Trained K-index 页卸载与预取实现

实验分支为`research/gigachat4-kindex-dma-prefetch-1gpu-0mpu`。基线保留八个DSA层的
GPU index；按需和lookahead路径使用`OffloadedIndexKeyCache`。全量CPU pinned backing
为`uint8[8,P,8448]`，GPU为`uint8[2,P,8448]`两个stage。P由全量logical index容量和
page64 padding确定。每页先放64×128=8192byte FP8 K，再放64×4=256byte FP32 scale。
stage的物理page ID与HiSparse的logical page ID保持相同。

混合模型先通过`HybridLinearKVPool._transfer_full_attention_id`把绝对DSA层
3/7/11/15/19/23/27/31映射为pool ordinal0—7；stage按ordinal的奇偶选择。
`DSAIndexer.forward_cuda`外层scope覆盖原有CUDA分支，prepare在新token的index K/scale
写入前完成。scope先等待stage旧writeback，GPU从logical page table、seqlens与真实
非padding token数产生live-page load命令，再等待load完成；原有GPU fused写入、trained
query评分和TopK继续读取stage。

scope退出时等待indexer alt stream，GPU将本层out-cache-loc触及的完整8448byte页产生
D2H writeback命令。lookahead随后产生下一DSA层的预取；第八层完成所有本步writeback
命令后，产生下一decode步前两个DSA层的预取。当前层的按需load也覆盖新分配的写入页，
并利用实际stage generation和live-page覆盖复用既有数据。ModelRunner的forward
publication marker保持GPU命令生成到CPU发布的顺序；请求完成、abort、retract及逻辑页
释放使用drain与generation invalidation再复用page。

native命令路径为`sglang.kernels.jit.xm_index_pages.HostPageCopyEngine`。GPU producer
生成完整copy命令dwords写入command buffer；CPU worker读取已发布批次，发布Hopper
RM GPFIFO并写usermode MMIO doorbell。载荷双向传输由Copy Engine执行。CPU统计和GPU
计数分别保留；idle后同步核对H2D/D2H bytes、GPU生成copy命令、发布批数、doorbell、
submitted/completed bytes及错误计数。native publisher通过`build_index_pages.py --exec`
预载，早于首次CUDA上下文创建。

正式三路配置均为`index_cache_protect=False`。native priority路径由单独GPU测试覆盖，
无保护三路的priority checkpoint计数为0。统计验收按实际priority配置检查checkpoint
命令，同时核对双向页面传输与完整命令的发布证据。

所有对照固定服务端请求容量32和GDN实际33个state slots。正式同batch使用受限benchmark
decode hold，保留prefill、staging收集与首token SSE；容量扫描关闭hold。K、scale、两个
stage、八层backing、管理张量、GDN与backend按真实storage去重。GPU RM为独立外部分配，
CPU mapped queue与host RM分别计量；command buffer是mapped queue内子区域，MMIO映射
使用单独映射口径。9点owner校准选择共同3GiB预算下的page64容量，27点目标测量再验
实际初始/idle owner和真实客户端并发、decode batch。

工具入口与运行顺序见[INDEX-EXPERIMENTS.md](INDEX-EXPERIMENTS.md)。原始模型响应、
forward trace、统计和Nsight保持immutable receipt，报告入口从这些原始文件重建结果与
黑白图表。
