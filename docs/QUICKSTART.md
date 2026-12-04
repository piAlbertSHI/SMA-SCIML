# Quickstart / 使用指南

## What this release contains / 当前分发内容

The repository contains the Python/PyTorch implementation, architecture and protocol documentation, aggregate evidence, and pre-rendered field demonstrations. Raw simulation arrays and trained `.pt` checkpoints are kept outside this curated release. A clean clone therefore supports source inspection, bundle-integrity validation and offline visualization, but not model retraining or exact checkpoint replay.

仓库包含 Python/PyTorch 实现、架构与实验协议文档、汇总证据及预渲染场演示。原始仿真数组和训练得到的 `.pt` 检查点不在此精简分发包中。因此，克隆仓库后可以检查源码、验证分发文件完整性并离线浏览演示，但不能直接重训模型或精确回放检查点。

## Install and validate / 安装与校验

```bash
git clone https://github.com/piAlbertSHI/SMA-SCIML.git
cd SMA-SCIML
python -m pip install -r requirements.txt
python -m examples.validate_bundle
```

The validator checks the curated file hashes, local documentation links and a limited set of common secret and absolute-path patterns. It is an integrity check, not a scientific-validity or complete security audit.

校验器检查精简分发文件的哈希、本地文档链接，以及一组常见密钥和绝对路径模式。它用于完整性校验，不代表科学有效性证明或完整安全审计。

## Explore the results / 浏览成果

- Open the [offline field explorer](../assets/showcase/explorer.html) in a browser.
- View the [three-cycle HRO animation](../assets/hro_modal/multicycle_comparison.gif) and [30/100-cycle model-only projection](../assets/hro_long_horizon/hro_long_horizon_field_atlas.png).
- Read the [architecture and benchmark report](HRO_MODAL.md), [research overview](SHOWCASE.md), and [data card](DATA_CARD.md).

- 在浏览器中打开[离线场浏览器](../assets/showcase/explorer.html)。
- 查看[三循环 HRO 动画](../assets/hro_modal/multicycle_comparison.gif)和[仅模型推演的第 30/100 循环结果](../assets/hro_long_horizon/hro_long_horizon_field_atlas.png)。
- 阅读[架构与基准报告](HRO_MODAL.md)、[研究概览](SHOWCASE.md)和[数据说明](DATA_CARD.md)。

The 30–100 cycle trajectories are model-only projections. Archived physical labels end at cycle 3, so these later cycles demonstrate autonomous execution and do not establish long-horizon accuracy.

第 30–100 循环轨迹属于模型推演。归档物理标签最远到第 3 循环，因此后续循环展示的是自主推演能力，不构成长时精度验证。

## Reproduction requirements / 复现条件

Training, checkpoint replay and most numerical audits described in the method reports require the matching archived `.npz` arrays and `.pt` checkpoints. They are not present in a clean GitHub checkout. Obtain the authorized, hash-matched research bundle before running those commands; the reports specify the expected model, split and verification protocol.

方法报告中的训练、检查点回放及多数数值审计，需要匹配的归档 `.npz` 数组和 `.pt` 检查点。精简 GitHub 克隆中不含这些文件。运行相应命令前，请先取得经过授权且哈希匹配的研究数据包；报告中列明了模型、数据划分和核验协议。
