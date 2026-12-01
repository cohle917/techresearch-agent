# 动态执行、预算和恢复

三个生产入口共用 `research_assistant` 的取证、引用检查、独立核验与执行账本。`research` 固定公开网页，保留 `/final_report.md`；`knowledge` 固定内部来源，保留平铺引用和 `conflict` 语义。`execution.state` 是任务生命周期，原有 `status` 仍描述回答质量。

## 执行策略和默认限制

输入可增加 `execution_mode: "auto" | "direct" | "research"`，默认 `auto`。单一来源的简单查询直接取证，不创建研究子 Agent；有比较、综合、多主题需求时，一次轻量规划确定来源和覆盖需求，然后由 Deep Agents 原生 `task` / `write_todos` 决定研究拆分。研究单元使用同一个模板，只有受来源范围约束的取证工具，不能继续委派。协调器不访问文件系统或直接检索。子 Agent 的总结不进入证据库。

自动模式取证不足时最多升级一次。升级、修复、暂停、进程重启都沿用原预算；整个任务最多修复一次最终候选。

研究工具 `collect_evidence` 的 `source` 是检索通道，只接受 `internal` 或 `web`，不能填写 URL 或 `hybrid`。研究单元会直接收到程序冻结的任务 ID、允许通道和 URL 范围，协调器的委派描述不能扩大这些范围。URL 仍由原任务的 `web_urls` 管理，工具参数不能覆盖。

参数校验失败会返回错误字段、合法范围和纠正说明，标记 `retryable=false`，不发起外部检索。研究单元被提示纠正一次或停止，不把参数错误当作供应商故障重试。纠正过程中的模型请求仍照常计费、占用原研究轮数；持续错误仍受原有硬限制约束。

| 限制 | 默认值 |
| --- | --- |
| 活跃研究单元 | 3，所有原生委派共用信号量 |
| 协调器及每单元研究决策 | 各 3 次 |
| 模型请求 | 24 次，包含摘要、核验、重试 |
| 输入及输出 Token | 64,000 |
| 保守核算金额 | ¥5 |
| 累计活动时间 | 300 秒，暂停和停机不计 |
| 单次模型 / 工具 | 60 / 20 秒 |
| 取消清理 | 最多 5 秒 |
| Tavily 请求 / 单次 URL | 5 次 / 3 个 |
| 单次模型最大输出 | 4,096 Token |
| 研究可使用的 Token / 金额 | 75%，保留其余额度用于生成和核验 |

`RESEARCH_LIMITS_FILE` 可指定 JSON 默认配置，字段见 `execution-limits.example.json`。SDK 也可传 `ExecutionLimits(...)`。只在创建新逻辑任务时读取；恢复不能借修改环境变量增加额度。`recursion_limit` 是额外保护，不承担预算控制。

`max_tokens` 是整个逻辑任务的累计预算，不是模型的单次上下文长度。可以为新任务配置 `{"max_tokens": 128000, "max_cost_cny": "5"}`，其他字段沿用默认值；单次输出上限仍为 4,096。提高总额能缓解生成、核验及重试预留放不下的问题，但不会清除未知请求占账，也不能保证时间、轮数和外部服务均满足要求。生成与核验都需要证据上下文，仍应控制传入材料的大小。本文默认值和已创建任务的冻结预算保持 64,000。

## 配置计价和 Token 上界

先固定项目依赖，再配置已核对的价格卡：

```bash
source .venv/bin/activate
uv sync --active --inexact --locked
export RESEARCH_PRICE_CARD=/absolute/path/price-card.json
```

价格卡格式见 `price-card.example.json`。环境变量未设置时读取 `KNOWLEDGE_DATA_DIR/price-card.json`。必须提供当前模型对应的 tokenizer JSON、SHA-256、输入/输出价格；Tavily 和 Qdrant 分别配置单次计费上界。未知费率为 `null`，会在发送付费请求前拒绝执行；`0` 表示运营者明确确认该服务无边际费用。网页直读不需要 Tavily，但仍需要模型计价。不能用 E5 检索 tokenizer 为生成模型计费。

`framing_tokens_per_message` 和 `framing_tokens_per_request` 是运营者针对该模型核对的消息、工具和结构化输出封装余量；计数还包含完整请求 JSON。模型型号、非思考模式、单个 completion、显式输出上限均受保护；禁止客户端隐式重试、内建付费工具和流式传输绕过账本。价格、tokenizer 哈希、限制和配置指纹保存在原任务中。价格卡里的模型名称必须与 `DEEPSEEK_MODEL` 一致，别名升级后应为新任务重新核对价格和 tokenizer。

每次调用在 SQLite 事务内先预留，再根据 usage 结算。缺失 usage、失败或进程终止时，保守保留整笔预留；不明结果不能当作免费请求。只有已落盘完成的操作可直接复用。重发须重新预留，并消耗原操作最多两次尝试中的一次。金额是价格卡上界下的核算，不是供应商发票；不包含订阅固定费。如果供应商返回超出预留的 usage，记录真实超量并终止，不截断账本伪造“未超限”。因此硬限制依赖被核对的价格与计数上界，不能约束供应商违反计费契约。

## SDK

推荐使用异步 Runtime，统一管理 checkpointer、模型连接及任务生命周期：

```python
import asyncio
from knowledge_agent.config import Settings
from research_assistant.runtime import ResearchRuntime

async def main():
    async with ResearchRuntime(Settings.from_env()) as runtime:
        task = await runtime.start({
            "messages": [{"role": "user", "content": "内部备份策略的 RTO 是多少？"}],
            "source_mode": "internal",
            "execution_mode": "auto",
        }, entry="research_assistant")
        print(task.run_id, task.thread_id)  # 先保存，供另一终端控制
        result = await runtime.wait(task.run_id)
        print(result["answer"], await runtime.status(task.run_id))

asyncio.run(main())
```

暂停、取消和恢复使用逻辑 `run_id`：

```python
await runtime.pause(run_id)
await runtime.resume(run_id)                    # 异常终止或普通暂停
result = await runtime.wait(run_id)
# 遇到动态 interrupt() 时改用：
# await runtime.resume(run_id, resume_value={"approved": True})
await runtime.cancel(run_id)                    # 持久化终态，之后拒绝恢复
```

`resume()` 不接受新问题。新问题必须 `start()`，新建任务。可在新进程中重新打开相同数据目录后恢复，不需要原 Runtime 对象。`status()` / `pause()` / `cancel()` 不必进入 Runtime 上下文，也不依赖云端凭证或当前价格卡。

状态包括 `running`、`pause_requested`、`paused`、`interrupted`、`completed`、`failed`、`cancelled`。返回策略、停止原因、阶段、checkpoint ID、Token / 金额总占用、预留与未知费用、剩余额度和活动时间。`tokens` 和 `cost_micros_cny` 包含结算与所有保守占账，金额单位为百万分之一元；不能再把 `reserved_*` 加到总额上。回答可以是 `partial`，但生命周期已经 `completed`。

## CLI 和 Studio

```bash
python -m research_assistant start '内部 RTO 是多少？' --entry knowledge
python -m research_assistant start '比较两个公开方案' --source-mode web --execution-mode research
python -m research_assistant status LOGICAL_RUN_ID
python -m research_assistant pause LOGICAL_RUN_ID
python -m research_assistant resume LOGICAL_RUN_ID
python -m research_assistant cancel LOGICAL_RUN_ID
```

`start` 和 `resume` 在打印 ID 后等待结果；另一终端可随时控制。CLI 的 Ctrl-C 使当前执行中断，可恢复；`cancel` 才是终止取消。

Studio 沿用 `langgraph dev` 和现有三个 graph 名称。可以提交 `messages`、`source_mode`、`execution_mode`。宿主安装 checkpointer，应用不再另开 SDK checkpoint 库。SDK Runtime 使用官方 `AsyncSqliteSaver`，所有执行强制 `durability="sync"`。

```bash
python -m research_assistant --server-url http://127.0.0.1:2024 start '内部 RTO 是多少？' --entry knowledge
python -m research_assistant --server-url http://127.0.0.1:2024 resume LOGICAL_RUN_ID
```

本地控制客户端必须与 Studio 使用同一个 WSL、相同配置和数据目录。逻辑 `run_id` 与 Agent Server 每次执行的 `server_run_id` 不同。Studio 原生 Stop 是可恢复中断；终止取消使用以上统一控制客户端。动态 `interrupt()` 必须提供 `--resume-value '{"approved":true}'`，对应 LangGraph `Command(resume=...)`。

## 持久化与故障边界

- `execution.sqlite`：逻辑任务、冻结输入/配置/价格、原子预留、操作响应、重试、熔断、证据、来源版本、委派 ID 与实际来源范围、发布结果。
- `execution.sqlite.writer.lock`：所有本地 SDK / Agent Server 写入共用的进程锁，包括 schema 初始化；不进入 checkpoint。进程内按到达顺序排队，WSL 使用已安装的 util-linux `flock`，以继承的文件描述符取得限时阻塞锁，不执行 shell 命令；写入进程退出时自动释放。两层等待共用原来的 5 秒截止时间，超限返回 `ledger_busy`，不会重放事务。锁文件保留原 inode，不手动删除。

账本对象保留一个空闲 SQLite 连接，让 WAL 在短事务之间保持打开，避免 Windows 挂载盘上每次关闭最后一个连接都触发 checkpoint 和 WAL/SHM 文件清理。事务仍使用独立短连接，维持 WAL 和 `synchronous=FULL`。SDK Runtime 退出时关闭账本的空闲连接；单独使用 `ExecutionLedger` 时可调用 `close()` 提前释放，未显式关闭的对象有回收兜底。

控制请求仍每 0.2 秒检查，心跳持久化约每秒一次。退出时等待已提交给线程的心跳写入完成，再用一个事务保存剩余活动时间、checkpoint ID 和最终状态并释放所有权。checkpoint 读取失败不会跳过释放；清理异常不会替换原始异常，所有模型连接与 SDK checkpoint 连接仍会尝试关闭。若存储持续不可用，释放仍可能失败，日志会保留诊断，不能将其视为成功退出。

模型、工具和 Runtime 的异常诊断记录异常类型、受控停止原因、HTTP/SQLite 错误码及代码位置，不包含任意异常消息、请求正文或凭证。SDK 云测逐入口保留启动、执行、审计失败及 Runtime 清理失败；一个入口失败不会丢弃其他入口的结果。

受控网页搜索由预算执行器统一管理单次 20 秒超时和最多一次重试，搜索器不再用另一个 20 秒总超时提前取消整个重试流程。网页抓取将供应商错误包装成安全提示时保留异常原因链，429、5xx 和连接失败仍能被正确识别；401、非法地址和无效文档不会因此获得额外重试。两次尝试各自预留，未知占账不退回，仍受任务总时间、次数和金额约束。
- `checkpoints.sqlite`：仅嵌入式 SDK 的官方 LangGraph checkpoint；Studio 使用 `.langgraph_api` 中的宿主存储。
- `research_runs/<run_id>/`：证据快照、计划、取证、核验与报告。checkpoint 只保存可序列化值，连接/锁/客户端在运行时重建。

单项取证通过 LangGraph durable task 独立保存。恢复会重跑未完成节点，而不是从 Python 中断行继续；已完成操作优先从账本和 checkpoint 复用。在途付费请求的远端结果可能未知，所以不保证外部请求恰好一次，保证本地不重复扣除同一预留、未知请求占账及重试有界。每次恢复获取独占 lease 并增加执行代次；取消或旧代次不能再登记证据或发布结果。

恢复前校验任务版本、线程、入口、配置指纹和所有原始快照哈希。发布使用稳定消息 ID、原子文件替换和与取消互斥的事务；发布提交后进程即使在最终 checkpoint 前退出，恢复也只协调 checkpoint，不重复发布。取消一旦提交就是终态；已经提交成功的报告属于完成任务，之后取消不会把历史结果倒改为取消。

网络故障、429、5xx 最多重试一次；鉴权、配置、来源完整性错误不重试。单工具连续失败三次在本任务内熔断，成功会清零连续失败数。错误 JSON 和空结果不作为证据，不驱动无界重试。达到限制后只能发布完成最终引用和语义核验的候选，否则返回受控失败/不足；草稿不作为部分答案发布。

`KNOWLEDGE_TRACING=false` 继续阻断外发追踪，但不会关闭本地 checkpoint 和预算。持久化数据包含用户问题、证据和模型响应，应按内部材料管理；不提交 `.knowledge/` 到 Git。当前实现限定单用户 WSL、本地 SQLite 和现有 Studio，没有分布式队列或跨机器恢复。

自动验收命令、实测结果和保留的云端失败见 [EXECUTION_VALIDATION.md](EXECUTION_VALIDATION.md)。
