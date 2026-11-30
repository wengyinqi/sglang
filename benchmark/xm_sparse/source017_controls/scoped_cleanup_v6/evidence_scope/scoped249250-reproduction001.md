# Fresh239 / 250 的独立复现

正式结果为九点全部通过冻结244的完整原件重放，构造manifest时又以`replay_raw=True`重放九点。最终manifest在`review250-003/ninepoint-manifest244.json`，SHA256 `7bded4cdd0b46e938c352ad520e5ffa2b4a56c7c2b0d6e37d25e1b05ffa78392`；250 receipt在同目录，SHA256 `af060fd9e8f6b9e48c1139c8572e7f966e8cd39db6c8ff923ab7d4aa9acd3ca1`。

这里验证的是Qwen＋Quest适配的固定C14/B14、物理KV槽79104、具名8GiB预算、三轮配对顺序。普通动态NoPD、容量效果和MPU/P2P的accepted数量仍为0。指标定义和性能解释以195/246正式报告为准。

## 需要保留的D盘闭包

- `c227-249/raw/`与`scoped-samecap227-239-D-custody249.json`保留实际248/249新包，530个payload（含seal）＋2176个canonical文件均逐SHA校验。该包传输校验与完整旧参考闭包是两层。
- `r14q043-custody001/raw/`、其`local-verification.json`及pinned048 seal保留原067的043底层参考。每个245 request明确引用`b14-baseline/evidence/cpu-graph-ratio8-round0.json`、`inputs-baseline/request-0003-beforeHTTP.json`、`inputs-baseline/request-0003-response-binding.json`。三文件已按固定原Linux路径投影、逐bytes/SHA及out-of-band048 seal核验，见`review250-original043-closure003.json`。不能用重建的响应或只有normalized reference替代。
- D232/D223/D226与原CPU文件仍需按Catalog中的显式D路径保留；`review250-003/explicit-origin-catalog250.json`保存所有实际来源与alias。未登记原件不会通过路径搜索补齐。
- `helpers/`保留冻结244/245及其导入闭包；完整source017在`D:\skyler\source-xm017-capacity054`。模型权重不属于CPU复审输入。
- `review250-001/`、`review250-002/`的fail-closed记录以及旧190失败原件保持原样。001是未登记旧043参考alias；002是同一文件多逻辑绑定的`RawReader.name`解析顺序。

## CPU运行入口

```powershell
& D:\skyler\.venv-hisparse\Scripts\python.exe -X utf8 .\helpers\review_scoped249_ninepoint_driver250.py `
  --output-root D:\skyler\mpu-h800-validation\2026-11-27-xm-sparse-qwen-001\review250-reproduction001 `
  --custody249-bytes 1301015 `
  --custody249-sha256 df328a4ca6eb9a0edb8ad89f7e003c1e6c333f94f416297530f84622f7672d5a
```

在本实验E目录执行，使用新的、不存在的输出目录。该入口没有SSH/Docker/GPU/model/pressure操作；每点244门全部保留。

## 同文件重复alias的顺序规则

250只把`cleanup_worker214`和`cleanup_model_FD_binding`两类primary row置后。之前先证明与之共享alias的所有row实际D path、bytes、SHA完全相同，再证明按逻辑name排序的所有完整row typed SHA前后相等。任何role、origin、alias、文件身份都不移除或覆盖。9份`*-binding-precedence250.json`记录两类alias组和前后完整集合证据；4个CPU集成用例包括真实245的全部244 owned门正例及不同路径、byte count、SHA三反例。

旧多个CPU容器使用相同`/out/tests.xml`、`/evidence/freeze216.json`的未限定地址不会被全局猜测归并，Catalog中省略这些歧义alias并保留ledger。245对具体实际CPU身份的绑定仍必须完成，所有实际所需原件均已由244严格重开。
