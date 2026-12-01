# 统一研究验收材料

`cases.json` 包含 29 条人工标注问题：23 条真实云服务用例和 6 条需要受控故障或空证据的离线用例。覆盖中文和英文、纯内部、纯网页、混合比较、分析与建议、冲突、无答案和部分故障。内部事实均来自相邻 `../knowledge/*.md` 中的虚构材料；旧版内部规则应按材料描述的阶段解释，不能当作统一 graph 的当前实现说明。

每题保留 `expected_status`、必需证据片段 `required_evidence`、`expect_conflict`、`require_analysis` 和独立人工检查点 `manual_review`。`required_evidence.source` 是内部文件名或官方网页 URL，`substring` 是该证据必须包含的连续文本。该片段用于衡量是否召回并引用正确证据；摘录是否真正支持答案仍须逐条人工审核。

云用例为 `u01`–`u23`，其中两道无答案题仅限制在固定内部材料中，避免用不可穷尽的公开互联网搜索断言“绝对没有答案”。网页 gold 来自 [RFC 9110](https://www.rfc-editor.org/rfc/rfc9110.html) 和 [RFC 8259](https://www.rfc-editor.org/rfc/rfc8259.html)，分别核对 404/503 与 JSON 编码/成员名规范。真实验收必须重新发现并读取官方原网页，不能以此处的离线摘要代替原文快照。

`offline_web.json` 提供固定的合成 collector 输入，明确带有摘要标记，供无网络测试构造本地快照。它不声称是实际 HTTP 响应。离线适配器应依据所需 record 创建 `WebEvidence`、原始/文本快照与哈希，使用测试本轮 `run_id` 注册；内部适配器可读取 `../knowledge` 中对应文件。

| 用例 | 受控条件 | 期望 |
| --- | --- | --- |
| u24 | 网页采集器错误，内部可用 | partial；保留内部答案，明确网页任务失败 |
| u25 | 内部采集器错误，网页可用 | partial；保留网页答案，不把故障说成内部资料不存在 |
| u26 | 两类采集器错误 | error；无编造引用 |
| u27 | 网页采集结果为空 | insufficient；不宣称已穷尽真实互联网 |
| u28 | 只返回不相关差旅材料 | insufficient；拒绝由无关证据推断加密算法 |
| u29 | 内部有材料但无工资证据，网页可用 | partial；区分无证据与来源故障 |

`offline_only` 用例不进入付费云测试，它们须由离线集成测试用注入依赖执行。标注文件或云测试跳过不等于这些条件已验证。

真实测试在全新随机 Qdrant collection 和 pytest 临时数据目录中导入固定内部材料，使用生产 `build_default_graph`。每题 JSON 保留问题、原始 graph 结果、本轮证据、自动检查错误和人工检查点。汇总统计 `required_evidence_recall` 是整轮计划任务采集结果中的 gold 覆盖率，不能称为 recall@8；每个内部子任务仍最多检索 8 个片段。

人工审核须检查：每个事实确由对应连续摘录支持；内部与网页适用范围没有混淆；分析或建议有标记且没有冒充既有事实；矛盾材料双方均列明且未擅自确定优先级；缺失任务与采集失败明确区分。报告中的 `human_review_status` 初始为 `pending`，自动检查通过不会自动改为人工通过。

如只需用修订后的验收规则重新核对已有运行，验收脚本提供 `audit_saved_cases(settings, report_dir, dataset=None)`。`settings` 必须指向原运行的 collection 和本地数据目录，`report_dir` 是原逐题 JSON 目录。该函数只读取本地 SQLite、结果、证据与快照，不创建云客户端；重新计算全部错误和证据覆盖，核对逐题记录与原始运行 manifest/result 一致后重写逐题及汇总报告，并将人工审核状态重置为 `pending`。须等原验收进程全部结束后使用，避免同时写入报告；缺失或损坏的用例仍记为失败。
