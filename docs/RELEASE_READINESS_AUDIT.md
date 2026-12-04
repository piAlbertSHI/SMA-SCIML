# Public presentation readiness audit / 公开展示准备审计

The machine-readable [audit](../evidence/local_studies/release_readiness_20261128_r14/audit.json) checks the repository's public-facing inventory. It verifies the bilingual README markers, required documentation, known sensitive-text patterns, working-tree state and license-file presence.

机器可读[审计](../evidence/local_studies/release_readiness_20261128_r14/audit.json) 检查仓库的公开展示清单，包括双语 README 标记、必需文档、已知敏感文本模式、工作树状态和许可证文件。

The audit keeps the remaining publication-grade gates explicit while the repository is publicly visible as a showcase. Clean-environment installation and local rendering are evidenced below; ownership and redistribution permission, license selection, hosted interaction acceptance and independent scientific validation remain open. The audit does not change GitHub visibility.

审计在仓库公开展示的同时，继续明确保留尚未闭合的正式发布门槛。干净环境安装和本地渲染证据见下文；所有权与再分发许可、许可证选择、托管交互验收以及独立科学验证仍开放。审计不会改变 GitHub 可见性。

The clean-environment installation and offline replay are now verified in [release_clean_environment_20261124/audit.json](../evidence/local_studies/release_clean_environment_20261124/audit.json). A local Microsoft Edge smoke render now verifies the bilingual explorer shell, controls, field images and metric labels in [release_browser_render_smoke_20261125/audit.json](../evidence/local_studies/release_browser_render_smoke_20261125/audit.json). Hosted interaction acceptance, license selection, ownership review and independent scientific validation remain open.

干净环境安装和离线回放现已在 [release_clean_environment_20261124/audit.json](../evidence/local_studies/release_clean_environment_20261124/audit.json) 中验证。真实 Microsoft Edge 本地 smoke 渲染已在 [release_browser_render_smoke_20261125/audit.json](../evidence/local_studies/release_browser_render_smoke_20261125/audit.json) 中核验双语 explorer 外壳、控件、场图像和指标标签。托管交互验收、许可证选择、权属审查和独立科学验证仍开放。

The reachable Git-history known-pattern scan is recorded in [git_history_safety_20261128_r1/audit.json](../evidence/local_studies/git_history_safety_20261128_r1/audit.json). It found one historical absolute-path hit in `examples/audit_archived_energy_readout_v12.py`, while the current-tree scan reports zero known-pattern hits. The historical blob is retained for provenance; the public showcase therefore keeps the finding visible and limits claims about unrestricted redistribution. Ownership and unpublished-material review remain open.

可达 Git 历史的已知模式扫描记录在 [git_history_safety_20261128_r1/audit.json](../evidence/local_studies/git_history_safety_20261128_r1/audit.json) 中。扫描在 `examples/audit_archived_energy_readout_v12.py` 的历史 blob 中发现一处绝对路径，当前工作树扫描为零个已知模式命中。该历史 blob 为溯源保留，因此公开展示继续明确限制不受约束的再分发声明。所有权和未发表材料审查仍开放。

The offline explorer's mock DOM/canvas contract passes all interaction checks in [release_browser_logic_20261124/audit.json](../evidence/local_studies/release_browser_logic_20261124/audit.json). The local Edge smoke render now supplies real-window visual and accessibility evidence. Its interaction action list is intentionally empty, so hosted interaction acceptance remains open.

离线 explorer 的 mock DOM/canvas 契约已通过全部交互检查，见 [release_browser_logic_20261124/audit.json](../evidence/local_studies/release_browser_logic_20261124/audit.json)。本地 Edge smoke 渲染补充了真实窗口的视觉和可访问性证据。该记录没有执行交互动作，因此托管交互验收继续开放。

The maintained presentation audit is recorded in [presentation_audit_20261129_r15/audit.json](../evidence/local_studies/presentation_audit_20261129_r15/audit.json). It checks 100 maintained Markdown files, generated showcase labels, figure provenance hashes and the repository inventory. The text and asset checks pass. Browser rendering acceptance remains a separate open boundary.

维护中的展示审计记录在 [presentation_audit_20261129_r15/audit.json](../evidence/local_studies/presentation_audit_20261129_r15/audit.json)。该审计检查 100 个维护中的 Markdown 文件、生成展示标签、图像溯源哈希和仓库清单。文本与资产检查已通过，浏览器渲染验收仍作为独立开放边界保留。
