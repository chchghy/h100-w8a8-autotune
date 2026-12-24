# V11：Epilogue 与资源占用优化

在 V10 上保留同一个 persistent WGMMA 主循环，并将 epilogue 的互替方案参数化：

- AScalePolicy=0：global 直接加载。
- AScalePolicy=1：每个 consumer warpgroup 的 shared A-scale 缓存。
- AScalePolicy=2：每线程寄存器复用 A-scale。
- OutputStages=1/2：单/双 shared 输出缓冲，在 shared-memory 占用与 TMA 写回重叠之间选择。
- 配套索引微优化：常见 job 使用带边界保护的 32-bit 除法/取模，大 job 保留 64-bit 回退。

Stage 5 对每个保留的 persistent 配置生成 3×2 组合，沿用逐 M 排名、配置去重、跨 stage 合并与最终复测机制。其他 family 保持原有路径。这些是同一个模板的编译期实例，不是六份 kernel 源码。

入口：`bash autotune.sh`。mode 编码新增策略字段，必须使用独立新结果目录，不能混用 V10 的 mode/best 表。

本版已针对两个目标 shape 做部分 H100 编译、正确性和策略消融测试，尚未证明稳定明显的性能收益，未完成全量 autotune。不能将历史 V25 的测量标为 V11 新策略的性能。当前 V12 承载后续结构调整实验，latest 仍指向 V11；V26 保持暂停。结果见 `../../results/target-kernel-20261201/`。
