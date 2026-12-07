# Basic 10 冻结源码

[English](README.md)

本目录保存 `20261205_0013_basic10_astra_approach` 的 G1/Dex3 Basic 10 源码，包含 Astra 接近段编辑和修订、固定命令的 G 摆位、连续 GRPO 救援以及独立精确回放。该批次选出的 100 条源示范中，有 49 条得到认证扩增。

`launch_campaign.sh` 是原始入口。`campaign/` 保存各执行阶段，`code_v2/` 保存源示范筛选、物理回放和观测。`baseline.json` 记录运行版本和 SONIC 模型哈希。在本目录核验源码字节：

```bash
sha256sum -c SOURCE_SHA256
```

## 复现前提

原始入口从 `experiments/2026-12/05/20261205_0013_basic10_astra_approach/` 解析工作区路径。执行需要保持原目录布局并准备以下依赖：

- HUMANO 原生资产、G1/Dex3 及由 `cap-sim/scripts/humano_python.sh` 启动的固定 SONIC 1.0 CPU 环境。
- Basic 源数据及 `20261204_2352_basic10_astra_approach/input_verification_v2` 的合格样本。
- `20261201_1718` 的 G 投影源码、`20261203_2149_humano_basic10_unrestricted_g` 历史 G 记录，以及 `20261203_2018_humano_basic10_5cm`、`20261106_0903_single_position_grpo_ab` 的 GRPO 依赖。
- 规划阶段需要可访问记录中 Astra 模型的 Codex CLI。

仓库中的源码快照用于查阅。运行完整实验还需要上述本地资产、命令带和实验记录。
