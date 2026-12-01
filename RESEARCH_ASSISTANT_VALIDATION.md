# 统一研究助手：实现与验证记录

动态策略、持久化预算、取消恢复与 2026-10-27 的新增验收见 [EXECUTION_VALIDATION.md](EXECUTION_VALIDATION.md)。本文保留原研究流程验收历史。

日期：2026-10-26。

已新增 `research_assistant` 七步主图、每轮独立证据 registry、混合引用、程序出处检查、独立语义核验、一次修复及安全拒答。原 `research`、`knowledge` 入口保留；已有业务知识库无需重新 ingest。使用方式见 [RESEARCH_ASSISTANT.md](RESEARCH_ASSISTANT.md)。

## 环境与检查

复用 WSL `.venv`，Python 3.12.14。未创建或整体同步虚拟环境，未修改实际 `.env`，未覆盖原有模型配置，未修改核心 SDK 公共接口。

| 检查 | 实测结果 |
| --- | --- |
| `python -m pytest tests -q` | 混合修复后 246 passed，2 skipped；真实云测试默认需显式启用，另行完成下列云验收 |
| `ruff check research_assistant tests` | 通过 |
| `ruff format --check research_assistant tests` | 混合修复后通过，22 个文件 |
| `uv lock --check --offline` | 通过，220 个锁定包；未同步环境 |
| `git diff --check` | 通过；仅有既有锁文件 LF/CRLF 提示 |
| LangGraph API 流式调用 | answered、1 条内部引用、无 error 事件，答案包含 RTO 4 小时 |
| LangGraph API 主动取消 | interrupted；单元测试另覆盖跨 Context 关闭流、追踪开关、并行隔离及取消清理 |

本次临时测试服务已正常关闭，避免其测试用追踪开关影响后续使用。按使用文档重新运行 `langgraph dev` 即可。

## 真实云验收

已使用 Qdrant Cloud、DeepSeek 官方 API 和 Tavily 执行取证、生成及核验。资料是固定虚构内部文件及公开 RFC，使用独立测试 collection，不复用业务 collection。测试 collection 与历史快照均保留。

| 验收集 | 最终保存结果 |
| --- | --- |
| 统一研究 | 23/23 符合自动验收预期，必需证据覆盖率 100% |
| 原内部知识问答 | 25/25 通过，关键证据 recall@8 为 100% |
| 故障与空结果 | 另有 6 条标注离线用例，覆盖来源失败、预算耗尽、部分覆盖及拒答 |

统一研究统计整轮任务召回的标注证据，不能称为 recall@8；原内部知识验收才是单次 Top-8 关键证据召回率。

统一结果是初次完整执行后修复、定向重试得到的最终逐题结果集，**不是一次运行 23 题全部成功的可靠性指标**。过程中遇到真实服务超时、模型结构化输出失败及摘录字符不一致。未满足检查的运行返回 partial、insufficient 或 error，没有将失败草稿当作最终报告发布。

Qdrant 仅对只读传输故障重试一次，保留整轮五分钟及模型单次六十秒上限。模型检查失败最多修复一次。仅有空白差异的摘录可映射回连续原文范围，最终引用仍逐字来自原文；省词拼接、改数字和改标点仍被拒绝。

实测材料均位于被 Git 忽略的 `.knowledge/`：

- [统一汇总](.knowledge/acceptance/unified-20261026-v1/test_research_assistant_cloud_0/research_acceptance_report.json)
- [23 条逐题结果](.knowledge/acceptance/unified-20261026-v1/test_research_assistant_cloud_0/research_acceptance_cases/)
- [内部知识云验收](.knowledge/acceptance/unified-20261026-v1/test_research_assistant_cloud_0/knowledge_acceptance_report.json)
- [人工复核清单](.knowledge/acceptance/unified-20261026-v1/test_research_assistant_cloud_0/research_acceptance_manual_review.md)
- [AI 逐题语义复核](.knowledge/acceptance/unified-20261026-v1/test_research_assistant_cloud_0/agent_semantic_review.md)
- [Studio 同等 API 实测](.knowledge/acceptance/studio_smoke.json)

初次执行的 JUnit 文件保留当时的失败快照；最新逐题及汇总 JSON 是后续重试、出处复查后的记录，不能用旧 JUnit 宣称最终通过。

## 语义复核边界

AI 复核曾发现 u08 把问答调用归到导入阶段、u07/u10 引入无关价格冲突，以及建议把“材料未说明”扩大成“尚未实现”。相应约束已加入生成与独立核验，替换结果已重新检查。

当前最终结果未发现上述实质性问题。仍有呈现限制：部分英文问题得到中文正文；u19/u23 的一个短摘录在句子结束前截断，完整证据上下文含有剩余依据，后续可改进摘录边界。出处完整性与模型核验不能保证语义永远正确。

**人工复核状态仍为 pending。** AI 逐题检查不是人工签收，未将任何用例改成人工通过。正式验收仍需按清单对照原件，确认整项断言、推导前提、冲突及缺口均获得支持。

## 后续混合故障修复

用户实际问题：“先从已导入的内部备份文档中提取恢复目标和备份策略，再检索公开的灾难恢复最佳实践进行对比，指出风险并提出建议。分别引用内部文件与公开网页。”

原运行 `dc2a0bac0ad54fffacfdec366b96cff9` 成功取到 1 条内部证据与 33 条网页证据，但修复后的 c7、c18 摘录仍未逐字存在于对应网页片段，导致整份草稿被拒绝。首版 23 条验收没有覆盖这类“长报告中个别引用失败，其余结论仍可用”的情况；其通过不能证明所有混合问题稳定。

修复现在在唯一一次修复额度内移除个别不合格结论，并对剩余候选重新做完整出处与独立语义检查，核验仍看到全量原始证据。移除结论涉及显式冲突、全局完整性或核验完整性错误时，不使用此裁剪路径。任何最终核验失败或服务故障仍拒绝发布，不增加修复上限。

新增 `test_hybrid_partial_repair.py` 的 10 条回归覆盖坏引用、语义不支持、冲突保护、全量证据重验、最终失败不发布、连续编号和一次修复上限。

使用用户给出的原 JSON，通过现有 LangGraph API 流式复测得到运行 `32ca557db3544a8887770289d4205bb7`：`partial`，13 条引用，来源同时包含 internal 与 web，0 条流式 error。唯一修复移除了 c5、c13，最终候选的 11 条结论全部经过独立语义核验。受影响子任务的 `coverage.note` 明确记录省略，不把已移除内容渲染出来。

本次内部召回只包含《平台概览》，能支持 RTO 为 4 小时，不能据此补造 RPO、备份频率或保留期。网页建议保持公开背景及明确标记的分析、建议；此场景返回 `partial` 合理，不表示混合链路运行失败。测试没有重新 ingest 或修改原知识库。

- [本次流式复测记录](.knowledge/acceptance/hybrid-fix-20261027.json)
- [最终报告](.knowledge/research_runs/32ca557db3544a8887770289d4205bb7/report.md)
- [最终核验及省略记录](.knowledge/research_runs/32ca557db3544a8887770289d4205bb7/verification.json)

## 原文片段选择修复（2026-10-27）

统一研究入口与旧 `knowledge` 入口均已移除“模型抄写 `quote`”的生成协议。程序按原文行与长度边界产生至多 600 字符的连续范围；片段 ID 绑定运行或文档版本、证据 ID、原文哈希及字符位置。模型使用 `ReportSelection` / `AnswerSelection` 选择 `evidence_id` 与 `span_id`，程序直接切取摘录，最终回答与 `citations` 字段保持兼容。

Markdown 链接、表格、数字、标点和空白不再依赖模型复写。不存在、跨来源、跨轮次或原文变更后的片段不能解析，进入原有最多一次修复流程；不使用模糊匹配或拼接。独立核验仍看到全量原文，真实摘录仍可能不支持结论；原有语义失败裁剪、冲突保护及完整性检查继续生效。

本次验证：

- 离线全套：**268 passed，4 skipped**。四条云测试按环境开关跳过，不能计为云端通过。覆盖 Markdown 链接和表格保留、未知及跨来源/跨轮次片段、模型额外填写 `quote` 或偏移被拒、一次重新选择、语义不支持、冲突保护、流式与取消行为。
- Ruff 检查及格式检查通过；七个修改源文件的作用域类型检查通过（`mypy --follow-imports=skip --ignore-missing-imports`）。全依赖类型扫描未完成，观察到的既有 `config.py` 与 `parsing.py` 报错未纳入本次修改。
- 原始混合问题在 Studio 后台实际完成：运行 `5af23b5058a445a3aba8ec080850675e`，**partial，19 条结论通过最终独立核验，29 条引用，包含 internal 与 web，所有摘录均精确等于程序提供的原文片段，裁剪记录为空**。`partial` 来自部分公开网页无法连接。本轮首次独立核验返回结构错误，使用唯一一次修复后完成；不能称为首轮无故障通过。
- 上述流式客户端在服务重载期间提前结束，因此通过后台最终状态、落盘报告及 checkpoint 历史确认完成；未把该次流式连接记为正常结束。
- 新增的两条固定 Markdown 证据真实模型测试首次均完成了断言，但 pytest 退出时因未关闭网络连接而失败；测试已增加显式关闭客户端。之后两次云端重跑均遭遇连接超时，**尚未取得该云测试文件完整成功退出的记录**。另一轮原始问题复测 `4c113ceedc0b4f71899b17cb6eac152d` 同样在规划阶段失败，没有发布回答。上述失败保留，不能把单次后台完成推广为云服务稳定性保证。

本次未重新导入文档，未更改业务 collection；生成模型自定义适配器需返回新的片段选择协议，最终用户输入和回答协议保持兼容。

- [后台完成与逐步核验记录](.knowledge/acceptance/quote-span-completed-20261027.json)
- [本轮最终报告](.knowledge/research_runs/5af23b5058a445a3aba8ec080850675e/report.md)
- [最终独立核验](.knowledge/research_runs/5af23b5058a445a3aba8ec080850675e/verification.json)
- [后续规划失败记录](.knowledge/acceptance/quote-span-studio-20261027.json)

## Studio 核验结构错误修复（2026-10-27）

用户运行 `773eeb35eb39494daff4870f2cf1ea89` 的 16 条结论两次均通过引用检查，但两次独立核验都返回 `invalid_structured_verification` / `model_type`。旧日志未保存原始响应，无法从该错误代码直接断定失败内容。冻结同一份草稿及 17 条证据后真实重放，复现了核验工具参数 JSON 在完整对象后多一个 `}` 的问题（`json.loads` 报 `Extra data`）；框架将其记为无效工具调用并返回 `parsed=None`，最终被上层归并为笼统的对象类型错误。

修复将规划、片段选择及核验这些仅返回数据的调用统一切到 [DeepSeek 原生 JSON 输出](https://api-docs.deepseek.com/guides/json_mode/)，在可信系统指令中提供阶段对应的 JSON Schema。程序直接校验完整原始响应，禁止部分 JSON 修补及字符串到布尔值等隐式类型转换；原有出处检查、逐条语义核验、覆盖检查和冲突保护继续生效。核验格式失败只在原有一次修复额度内重试同一份草稿，避免重新生成答案。新增 `verification_history` 保存核验尝试及脱敏错误代码。

本轮验证：

- 离线全套 **289 passed，4 skipped**；新增回归覆盖真实的多余右花括号、框架丢失解析值、完整 JSON、空响应、截断、拒绝响应、错误/多个工具调用、严格字段类型、脱敏诊断和核验重试时保留原草稿。
- 两条专项真实模型云测试 **2 passed，进程退出码 0**；该结果只覆盖固定 Markdown 证据的内部与统一回答，不代表全量云验收通过。
- 对用户失败的同一份 16 条结论、17 条证据，用最终 JSON 核验协议连续重放两次：两次均得到完整报告，16 条结论均通过支持判断，覆盖与冲突检查无错误。未更换草稿或删去结论。
- Ruff、格式检查及八个修改源文件的作用域类型检查通过。
- 中间使用工具调用协议的一轮 Studio 运行 `105275123b3b44ba88aa5e0d0350b031` 完成，20 条结论通过最终核验、33 条引用、无省略；该结果是中间版本，不能代替最终 JSON 协议的整链路结果。
- 最终 JSON 协议的一轮 Studio 运行 `b302cd7f96d943e2b50456fab6538012` 未出现结构错误，但内部检索连接异常、网页研究与搜索失败，生成空草稿并返回 `error`，没有发布回答。该失败继续保留。
- 后续完整重试 `bea7bfe3594545a68250bc3c64d1b1ab` 同样因取证服务连接失败返回 `error`，未进入生成或核验。脱离研究主图的只读探测确认：Qdrant SDK 的 `ResponseHandlingException.source` 为 `ConnectTimeout`，Qdrant 与 Tavily 的独立 HTTPS 探测也均连接超时。这是当前完整链路仍未恢复的明确限制，不能用固定证据的模型测试通过替代整链路成功。

- [真实无效工具参数响应](.knowledge/acceptance/invalid-verifier-tools-20261027.json)
- [冻结失败输入](.knowledge/acceptance/failed-verifier-input-773eeb35.json)
- [相同失败草稿的两次 JSON 核验重放](.knowledge/acceptance/json-verifier-replay-20261027.json)
- [最终 JSON 协议 Studio 复测记录](.knowledge/acceptance/json-verifier-studio-20261027.json)
- [独立取证连接探测](.knowledge/acceptance/retrieval-connectivity-20261027.json)
