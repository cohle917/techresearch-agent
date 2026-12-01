# 统一研究助手

`research_assistant` 将已导入的内部材料与公开网页放在同一条取证、写作和核验流程中。默认 `source_mode="hybrid"`，可显式限制为 `internal` 或 `web`。原有 `knowledge` 内部问答和 `research` 网页研究入口继续保留。

简单查询直接取证；复杂问题由一次轻量路由确定最多三个覆盖需求，再复用 Deep Agents 原生规划与委派。可用 `execution_mode="auto" | "direct" | "research"` 选择策略。最多三个活跃研究单元共享持久化预算，研究单元的总结不能充当证据。事实、分析、建议都必须引用本轮实际采集的证据。内部事实需要内部材料支持；网页不能替代内部政策。分析和建议带明确标记，矛盾材料分别引用并显示“来源分歧”。

生产入口新增价格卡前置检查、全任务 Token/金额限制、持久化 checkpoint 与取消/暂停/恢复控制。首次运行前请完成 [EXECUTION.md](EXECUTION.md) 的价格卡配置；未知计费上界会拒绝付费调用。SDK 推荐使用该文档的 `ResearchRuntime` 上下文，以下直接 graph 调用仍兼容。验收记录见 [EXECUTION_VALIDATION.md](EXECUTION_VALIDATION.md)。

Studio 中可看到七个主节点。引用检查先排除错误 ID、拼接摘录及来源不匹配；独立语义核验再检查结论是否获得支持。核验未通过最多修复一次，仍失败时不发布草稿。

个别结论引用错误或被判为不受支持时，唯一一次修复可移除这些结论，保留其他候选，并让最终候选重新完成出处检查与独立语义核验。被移除结论的子任务在 `coverage.note` 中说明，结果保守标为 `partial`。这不直接发布首次失败草稿；快照损坏、不完整核验、冲突相关问题及核验服务故障仍不能裁剪后放行，第二次检查仍失败也不会发布。

```mermaid
flowchart LR
    normalize[请求规范化] --> plan[任务规划]
    plan --> collect[并行取证]
    collect --> draft[结构化草稿]
    draft --> check_citations[引用检查]
    check_citations --> verify[独立语义核验]
    verify --> render[渲染]
    verify -->|最多一次修复| draft
```

## 使用现有 WSL 环境

本示例复用 `.venv`，无需创建新环境：

```bash
cd techresearch-agent
source .venv/bin/activate
```

在既有 `.env` 或进程环境中配置以下变量，值使用自己的配置：

```dotenv
QDRANT_URL=https://your-cluster.cloud.qdrant.io
QDRANT_API_KEY=replace-me
QDRANT_COLLECTION=techresearch_knowledge_v1
KNOWLEDGE_DATA_DIR=.knowledge
DEEPSEEK_API_KEY=replace-me
TAVILY_API_KEY=replace-me
KNOWLEDGE_TRACING=false
```

`DEEPSEEK_MODEL`、`DEEPSEEK_BASE_URL` 和 LangSmith 配置沿用现有示例。`internal` 使用 Qdrant 与 DeepSeek，延迟初始化网页依赖，不需要 Tavily；`web` 使用 DeepSeek 与 Tavily，不打开内部知识库。`hybrid` 按规划任务使用对应来源。内部向量模型、collection 结构及数据目录约束见 [KNOWLEDGE.md](KNOWLEDGE.md)。

已有文档无需重新导入。继续使用与原知识库对应的 `QDRANT_COLLECTION` 和 `KNOWLEDGE_DATA_DIR` 即可；不可只改 collection 或只拷贝本地目录。新材料仍通过既有命令逐个明确路径导入：

```bash
python -m knowledge_agent ingest '/absolute/path/policy.md'
python -m knowledge_agent doctor
```

## Studio 输入

在上述 WSL 环境和示例目录运行 `langgraph dev`，在 Studio 选择 `research_assistant`。Interact 中用 JSON 提交：

```json
{
  "messages": [
    {
      "role": "user",
      "content": "比较内部备份方案与公开的恢复设计建议，指出风险并给出有出处的改进建议。"
    }
  ],
  "source_mode": "hybrid"
}
```

只问内部材料时使用 `"source_mode": "internal"`；仅查公开网页时使用 `"source_mode": "web"`。省略该字段会使用 `hybrid`，由路由决定需要哪些来源。提交新问题会分配新 `run_id`，本轮证据与上一轮隔离；恢复原任务保留原 ID、证据、预算和来源版本。应把当前要回答的完整问题放在最新一条用户消息中。

## SDK 调用

直接在已有 Python 环境中运行 graph，无需启动 HTTP 服务：

```python
import asyncio

from knowledge_agent.config import Settings
from research_assistant.graph import build_default_graph


async def main():
    graph = build_default_graph(Settings.from_env())
    result = await graph.ainvoke({
        "messages": [{"role": "user", "content": "内部文档规定的备份保留时间和 RPO 是多少？"}],
        "source_mode": "internal",
    })
    print(result["answer"])
    print(result["status"], result["run_id"])


asyncio.run(main())
```

已启动 `langgraph dev` 时，也可通过 LangGraph SDK 使用同一入口：

```python
import asyncio
from langgraph_sdk import get_client


async def main():
    client = get_client(url="http://127.0.0.1:2024")
    result = await client.runs.wait(
        None,
        "research_assistant",
        input={
            "messages": [{"role": "user", "content": "根据 RFC 8259，跨系统 JSON 文本使用什么编码？"}],
            "source_mode": "web",
        },
    )
    print(result["answer"])


asyncio.run(main())
```

## 结果、引用和报告

最终输出包含 `answer`、回答消息、`run_id`、`status`、`citations`、`coverage` 和 `conflicts`。状态含义如下：

| status | 含义 |
| --- | --- |
| answered | 计划中的子问题均有经核验的回答，且没有采集故障 |
| partial | 保留了通过最终核验的部分答案，同时存在未覆盖子问题、来源故障或被省略的不合格结论 |
| insufficient | 当前材料不足以发布通过核验的回答 |
| error | 规划、取证、生成或核验服务失败，无法发布可靠回答 |

`coverage` 逐项区分 `answered`、`insufficient` 和 `error`，并保留受控错误类型。采集失败不能证明来源中不存在相关事实。发现冲突并不自动拒答：可在 `answered` 报告中分别列明双方事实及分歧，不能擅自确定一方已作废。

每条引用由程序赋予连续编号，包含 `number`、连续原文 `quote` 及完整 `evidence`。内部证据保留文档、版本和片段 ID、文件名、位置、原件快照路径及内容哈希；网页证据保留原 URL、抓取时间、文本行号、文本快照、原始响应快照及两类哈希。网页搜索摘要仅用于发现 URL，不作为最终证据。引用编号、来源链接和出处位置由程序渲染。

程序先按原始文本行划分可选摘录，长行按自然边界切为至多 600 字符的连续范围，并为每个范围分配绑定本轮、证据 ID、原文内容和位置的 `span_id`。模型只填写 `evidence_id` 与 `span_id`，程序从原文切取最终 `quote`，不再让模型抄写摘录。Markdown 链接、表格、标点和空白保留原样；需要多段依据时分别引用，不能拼成一条摘录。

不存在、跨来源或跨轮次的片段编号进入最多一次修复流程，不做模糊匹配；模型填写 `quote` 或字符偏移也不能通过生成协议。原文摘录仍须经过独立语义核验，真实摘录不等于支持结论。裁剪仅保留为不受支持结论等局部失败的兜底，冲突与全局完整性检查继续生效。

输入与最终输出接口不变。自定义 `drafter` 的结构化返回值改为 `ReportSelection`；`ReportDraft` 是程序填好摘录后的内部对象，不再作为生成模型的输出协议。旧的 `knowledge` 入口同步使用 `AnswerSelection`，由同一套原文片段机制生成摘录。

规划、片段选择和独立核验采用 DeepSeek 原生 JSON 输出，并在可信系统指令中提供对应 JSON Schema。程序读取完整原始响应并严格校验字段类型，不依赖框架可能为空的 `parsed` 值；缺字段、额外字段、无效 JSON、截断或拒绝响应均不能通过。核验输出格式失败时，唯一一次修复保留原草稿，只重试核验。`verification.json` 中的 `verification_history` 保存每次核验反馈；格式错误附带完成原因、工具调用数和内容长度等诊断，不保存原始响应正文。

研究记录保存在 `KNOWLEDGE_DATA_DIR/research_runs/<run_id>/`，以原子发布的 `result.json` 为最终结果记录：

| 文件 | 内容 |
| --- | --- |
| evidence.json | 采集器登记的本轮证据及来源元数据 |
| collection.json | 各子任务的取证状态、受控错误和证据 ID |
| verification.json | 草稿尝试次数、省略结论与子任务 ID、结构错误代码、最终语义核验结果与拒绝原因，不保存失败草稿正文 |
| result.json | 最终结构化结果，包括拒答或错误 |
| report.md | `answered` 或 `partial` 时的可阅读报告 |
| 网页快照文件 | 原始 HTTP 响应与抽取后的文本，供哈希、行号和摘录核对 |

内部引用继续指向既有知识库的不可变原件快照。链接只在持有对应本地文件的机器上可打开；迁移时应一起保留原知识目录、研究运行目录与对应 collection。

## Trace 与数据流

默认 `KNOWLEDGE_TRACING=false`，执行边界关闭继承的 LangSmith 追踪和调用方追踪回调。需查看 Studio 的 Trace 节点及模型调用时，将已有配置中的开关设为 `true`，重启 `langgraph dev` 后重新提交问题；旧运行不会补录。设置回 `false` 并重启即可恢复默认。

开启追踪会把问题、证据、草稿和回答发送到所配置的 LangSmith。无论追踪开关状态如何，本地研究报告和 Studio 调试会话仍会保留内容。内部片段与检索问题会发送给 Qdrant Cloud；规划、写作、网页研究和核验会调用 DeepSeek；公开检索词发送给 Tavily，网页正文通过 HTTP 抓取。规划器要求公开查询去除内部细节，但这一要求依赖模型遵循指令，使用敏感材料时应选择 `internal` 并按既有数据分类规则处理。

## 验收与限制

离线测试不调用真实云服务：

```bash
python -m pytest tests/unit_tests -q
```

`tests/fixtures/unified_research/cases.json` 提供 29 条标注问题，其中 23 条可跑真实云验收，6 条用于注入采集错误、空结果和部分覆盖的离线测试。具体语义检查点与分组见该目录的 README。

真实服务验收必须显式启用，在当前已有 WSL 环境中运行：

```bash
RUN_RESEARCH_ASSISTANT_CLOUD_TESTS=1 python -m pytest \
  tests/integration_tests/test_research_assistant_cloud.py -q \
  --junitxml=research-cloud-results.xml -o junit_family=xunit1
```

测试需要 Qdrant Cloud、DeepSeek 和 Tavily 的有效配置，会产生托管向量化、搜索及模型调用费用。它创建独立的 `research_acceptance_<随机标识>` collection，导入固定虚构内部材料，并使用 pytest 临时数据目录，不复用业务 collection。远端 collection 和本地文件不会由测试自动删除；需要清理时，请按报告记录的明确名称手动处理。

pytest 临时目录中的 `research_acceptance_report.json` 保存汇总结果，`research_acceptance_cases/<case_id>.json` 保存逐题结果、证据与自动错误，`research_acceptance_manual_review.md` 保存待人工审核清单。JUnit 属性记录这些报告、collection 和本地数据目录的实际路径。测试检查期望状态、必需证据引用、本轮身份、来源元数据、快照哈希、网页行号和摘录原文一致性，要求整轮必需证据召回覆盖至少 90%；该整轮指标不能称为 recall@8。

连续摘录和哈希一致不等于语义正确。每条回答仍需核对引用是否支持整项断言、分析前提是否充分、建议是否冒充事实、冲突是否完整以及缺口是否诚实表达。自动通过后人工审核仍为 `pending`；跳过云测试或仅通过离线测试不能证明真实服务质量。

首版最多三个计划任务，网页搜索总预算为五次、每次最多三个候选 URL，网页研究还受超时、响应大小和可访问性约束。它不保证穷尽互联网；不执行登录后浏览器会话或页面脚本，不把仅有搜索摘要、登录墙或无法抓取的页面当作原文证据。语义核验由另一次模型调用完成，最多修复一次，仍可能误判。首版沿用单人本地目录模型，不提供多用户权限隔离，也不自动清理历史版本或研究快照。

Qdrant 的单次只读请求超时为 20 秒，仅对连接、读取超时及临时协议故障重试一次，仍受整次任务五分钟的上限约束；配置、来源完整性或其他响应错误不重试。模型调用仍有独立的 60 秒上限。取消运行时先结束网络请求，再完成短暂的本地登记清理，不发布被取消任务的最终报告。

本次实现的实测结果、重试说明及人工复核状态记录在 [RESEARCH_ASSISTANT_VALIDATION.md](RESEARCH_ASSISTANT_VALIDATION.md)。
