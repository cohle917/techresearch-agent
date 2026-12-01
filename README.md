# TechResearch Agent

带引用核验的技术调研 Agent：输入一个技术问题，自动检索私有文档与公开网页，生成**每条结论都能追溯到原文**的调研报告。

基于 [LangGraph](https://github.com/langchain-ai/langgraph) 与 [Deep Agents](https://github.com/langchain-ai/deepagents) 构建，模型使用 DeepSeek，内部文档检索使用 Qdrant（multilingual-E5），网页检索使用 Tavily。

## 核心特性

- **按复杂度路由的多 Agent 编排**：单一来源的简单问题直接检索作答，不创建子 Agent；比较、综合类问题先做一次轻量规划，再复用 Deep Agents 的原生规划与委派，最多 3 个研究子 Agent 并发取证。子 Agent 的总结不能充当证据。
- **防编造引用**：模型只能选择证据片段 ID，引文由程序从原文快照截取，并校验来源、哈希与位置；再由独立模型判断证据能否支撑结论。核验失败最多修复一次，仍不合格的结论被移除；整体核验不通过则拒绝发布。
- **可中断、可恢复**：基于 LangGraph checkpointer 持久化任务状态，支持暂停、取消、进程中断与服务重启后续跑。
- **硬性成本控制**：每次模型 / 搜索调用先在 SQLite 账本中预留额度、再按实际 usage 结算；Token、调用次数、金额和活动时间预算跨恢复累计，不会因重启清零；结果未知的在途请求保守占账。
- **测试覆盖**：353 项离线回归测试（含参数化），覆盖引用校验、部分修复、预算账本、多进程锁、生命周期与恢复；另有可选的真实云端验收测试。

## 架构

```mermaid
flowchart LR
    normalize[请求规范化] --> plan[任务规划 / 路由]
    plan --> collect[并行取证<br/>内部文档 + 网页]
    collect --> draft[结构化草稿]
    draft --> check[引用检查<br/>ID / 来源 / 哈希 / 位置]
    check --> verify[独立语义核验]
    verify --> render[渲染报告]
    verify -->|最多一次修复| draft
```

| 模块 | 说明 |
| --- | --- |
| `knowledge_agent/` | 内部文档导入（PDF / DOCX / Markdown / TXT）、结构化分块、Qdrant 检索、带出处的问答与引文截取 |
| `research_assistant/` | 统一研究流程：路由与编排、网页取证、报告渲染、执行账本、checkpoint 与运行时控制 |
| `research_agent/` | 公开网页研究入口（`entry.py`）；`prompts.py` / `tools.py` 沿用 Deep Agents 官方示例 |
| `tests/` | 单元测试、离线验收用例（`tests/fixtures/`）与可选云端集成测试 |

三个 LangGraph 入口（见 `langgraph.json`）：

- `research_assistant`：内部文档 + 网页混合调研（默认）
- `knowledge`：仅内部文档问答
- `research`：仅公开网页研究

## 快速开始

> 运行环境：Linux 或 WSL（多进程账本锁依赖 `flock`），Python 3.11+，[uv](https://docs.astral.sh/uv/)。

```bash
uv venv && source .venv/bin/activate
uv sync --active --inexact --locked --extra dev
cp .env.example .env   # 填入 DeepSeek、Tavily、Qdrant 等配置
```

导入内部文档并提问：

```bash
python -m knowledge_agent ingest ./tests/fixtures/knowledge/platform_overview.md
python -m knowledge_agent doctor
python -m knowledge_agent ask '目标恢复时间是多少？'
```

启动 LangGraph Studio 调试完整研究流程：

```bash
langgraph dev   # 在 Studio 中选择 research_assistant
```

首次运行调研任务前需配置价格卡（`price-card.example.json`），未知计费上界会拒绝付费调用，详见 [EXECUTION.md](EXECUTION.md)。

运行离线测试：

```bash
pytest tests/unit_tests
```

## 文档

- [KNOWLEDGE.md](KNOWLEDGE.md)：内部文档导入、检索与出处追溯
- [RESEARCH_ASSISTANT.md](RESEARCH_ASSISTANT.md)：统一研究流程、路由与引用核验
- [EXECUTION.md](EXECUTION.md)：执行策略、预算账本、暂停 / 恢复与价格卡
- [EXECUTION_VALIDATION.md](EXECUTION_VALIDATION.md)、[RESEARCH_ASSISTANT_VALIDATION.md](RESEARCH_ASSISTANT_VALIDATION.md)：验收记录

## 致谢与许可

本项目起步于 LangChain [deepagents](https://github.com/langchain-ai/deepagents) 仓库的 `examples/deep_research` 示例；`research_agent/prompts.py` 与 `research_agent/tools.py` 保留自该示例，其余模块为本项目新增。依原项目以 MIT 许可发布，见 [LICENSE](LICENSE)。
