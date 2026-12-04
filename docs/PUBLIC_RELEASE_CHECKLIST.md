# Release policy / 发布规范

SMA-SCIML is publicly visible as a research and engineering showcase. Presentation quality, scientific evidence, licensing and publication authorization remain separate requirements. This policy defines the boundaries for the public surface; it does not imply unrestricted redistribution or that every scientific gate is closed.

SMA-SCIML 当前作为科研与工程展示仓库公开可见。展示质量、科学证据、许可及发布授权仍是独立要求。本规范用于界定公开展示面的边界，不等于授予不受限制的再分发权，也不表示所有科学门槛均已关闭。

## Release requirements / 发布要求

- [ ] Confirm ownership and institutional/collaborator permission for code, data, figures and checkpoints. / 核实代码、数据、图像及权重的所有权和机构、合作者许可。
- [ ] Select explicit code, data and weight licenses; no license is implied by repository access. / 明确代码、数据及权重许可，仓库访问不代表再分发许可。
- [ ] Review complete Git history, attachments and release assets for credentials, personal information and unpublished material. / 审查完整 Git 历史、附件及发布资产中的凭据、个人信息和未发表资料。
- [ ] Verify installation, CPU inference and documented examples in a clean environment. / 在干净环境验证安装、CPU 推理与文档示例。
- [ ] Complete browser rendering and interaction acceptance for the offline explorer; mock DOM tests alone are insufficient. / 完成离线浏览器的真实渲染与交互验收，模拟 DOM 测试不能替代。
- [ ] Verify model/data cards, all method names, figure provenance and scientific limitations. / 核验模型与数据说明、方法命名、图表来源及科学限制。
- [ ] Document contributions and assistance accurately without inferring individual expertise from generated artifacts. / 准确记录贡献与辅助方式，不从生成的产物推断个人能力。
- [ ] Decide which historical development notes belong in the public distribution. / 确定哪些历史开发笔记纳入公开分发。
- [x] Owner-approved public visibility and public hosting are recorded for `piAlbertSHI/SMA-SCIML`; future visibility changes still require explicit approval. / 已记录所有者批准的 `piAlbertSHI/SMA-SCIML` 公开可见与公共托管；后续可见性变更仍需明确批准。

Current checks cover distribution hashes, known sensitive-text patterns, model contracts, checkpoint replay and presentation terminology. The maintained presentation audit also verifies the current Markdown set, generated showcase labels and figure provenance hashes. These checks do not replace ownership review, an exhaustive historical security audit or independent experimental validation.

现有检查覆盖分发哈希、已知敏感文本模式、模型接口、权重回放及展示术语。维护中的展示审计还核验当前 Markdown 集合、生成展示标签和图像溯源哈希。这些检查不替代权属审查、完整历史安全审计或独立实验验证。

The current static readiness result is recorded in [RELEASE_READINESS_AUDIT.md](RELEASE_READINESS_AUDIT.md) and its [audit.json](../evidence/local_studies/release_readiness_20261128_r14/audit.json). The reachable-history scan is recorded in [audit.json](../evidence/local_studies/git_history_safety_20261128_r1/audit.json) and contains one historical absolute-path hit in an older energy-audit blob. The open checklist items remain explicit public-surface and scientific limitations; they do not change the repository visibility already approved for this showcase.

当前静态准备结果记录在 [RELEASE_READINESS_AUDIT.md](RELEASE_READINESS_AUDIT.md) 及其 [audit.json](../evidence/local_studies/release_readiness_20261128_r14/audit.json) 中。可达历史扫描记录在 [audit.json](../evidence/local_studies/git_history_safety_20261128_r1/audit.json) 中，发现旧版能量审计 blob 含一处历史绝对路径。上述未完成项继续作为公开展示面和科学边界保留，不改变本展示仓库已批准的公开可见性。
