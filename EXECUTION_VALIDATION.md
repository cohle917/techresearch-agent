# 动态执行与恢复验收

环境：2026-10-27，单用户 WSL，Python 3.12.14，复用 `.venv`。使用现有 `.knowledge` 及知识库 collection，没有重新导入材料或修改核心 SDK。用法及计费前提见 [EXECUTION.md](EXECUTION.md)。

## 复现命令

```bash
source .venv/bin/activate
uv sync --active --inexact --locked
python -m pytest tests/unit_tests -q

# 真实 Agent Server、确定性工具及模型，不调用云服务
RUN_EXECUTION_SERVER_TESTS=1 python -m pytest tests/integration_tests/test_execution_server.py -q -o junit_family=xunit1

# 生产 SDK，真实云服务和现有内部材料，会产生费用
RUN_EXECUTION_CLOUD_TESTS=1 python -m pytest tests/integration_tests/test_execution_cloud.py -q -o junit_family=xunit1

# 生产图、真实 Agent Server、服务重启，会产生费用
RUN_EXECUTION_CLOUD_SERVER_TESTS=1 python -m pytest tests/integration_tests/test_execution_cloud_server.py -q -o junit_family=xunit1
```

SDK 使用官方 AsyncSqliteSaver。服务测试真实启动 `langgraph dev --no-browser --no-reload`，使用宿主 checkpoint 和同步持久化，拥有独立端口、子进程组及状态目录。没有停止用户原有 Studio 服务。验证的是 Studio 共用的 Agent Server API，没有把手工浏览器操作算作自动验证。

## 自动验收覆盖

| 要求 | 验证方式 |
| --- | --- |
| 动态策略 | 简单问题无委派；真实 Deep Agents 原生 task 调用六个研究单元，分别验证并发上限 1、2、3 |
| 跨进程恢复 | 在取证、委派、生成、核验及发布后最后 checkpoint 提交前杀死测试进程，再启动恢复 |
| 幂等与预算连续 | 完成操作不重复，证据/任务 ID 不变，已发布文件修改时间不变；未知付费响应保守占账 |
| 取消及暂停 | 网络等待、委派队列、发布前取消；受控取消在 2 秒内返回；取消不可恢复，暂停可恢复 |
| 动态 interrupt | 中断信号穿透通用异常处理，Command(resume=True) 恢复相同任务 |
| 成本竞态 | 并发预留不越额度；研究最多使用 75%；包含真实摘要中间件、缺失 usage、重试及恢复 |
| 模型边界 | 实际 HTTP MockTransport 验证两个输出上限参数别名，阻止多 completion、隐式重试及流式绕过 |
| 故障有界 | 超时、429、503 最多重试一次；401 不重试；三次连续工具失败熔断；错误 JSON/空结果不无限补证 |
| 一致性 | 重复恢复被拒绝；快照/配置损坏失败；旧执行代次禁止迟到写入；watchdog 存储失败时停止执行 |
| 兼容和隐私 | 原有引用、来源、冲突、追踪隐私回归，research 报告文件，knowledge 平铺引用及 conflict |

工具集成修复前离线 **324 passed**（含原有 289 项），60.99 秒，JUnit：`.knowledge/acceptance/execution-20261027/offline-v3-junit.xml`。确定性宿主 checkpoint / 服务恢复测试 **1 passed**，124.56 秒，报告：`server-v5/server-acceptance.json`。工具修复后的全量结果见本文最后一节。

## 实际服务与冻结计价

使用 DeepSeek 当前 deepseek-flash 对应 V4.1-Flash-1017 的官方 tokenizer，固定 SHA-256，没有用 E5 为生成模型计费。核对资料：[DeepSeek 价格](https://api-docs.deepseek.com/quick_start/pricing/)、[官方模型文件](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)、[Tavily 计费](https://docs.tavily.com/documentation/api-credits)、[Qdrant 推理计费](https://qdrant.tech/documentation/cloud/inference/)。

验收卡采用保守估值：模型输入 ¥3 / 百万 Token、输出 ¥12 / 百万 Token、Tavily ¥0.16 / 请求、E5-small 当前边际价 ¥0。使用核对时峰值美元价及 10 CNY/USD 运营上界向上取整，这不是汇率报价或供应商账单。卡版本、来源和哈希在 `pricing-evidence.json`、`price-card.json`；生效副本为 `.knowledge/price-card.json`，没有改变 `.env`。模型别名升级或正式使用前应重新核对计价与封装上界。

真实成功记录如下，不能把单次成功等同整组云端全绿：

| 链路 | run_id | 观察结果 |
| --- | --- | --- |
| SDK research | 03b5f501eb824c2b80f6dbfeda1ff985 | RFC 原文取证、生成和独立核验成功，保留最终报告 |
| 最终 SDK research（付费搜索） | d2f5895dad8140acb1fc39497da9c1cc | partial，Tavily 1 次，2 条核验后引用，3 次模型含超时占账，核算 ¥0.327691 |
| SDK knowledge | 69342e4615bc484c8ad3be14b6a09504 | answered，1 引用，2 次模型，4,134 Token，核算 ¥0.013806 |
| SDK research_assistant | 4b42a469c00b4f51938d250583da6290 | 实际委派 2 单元，partial，10 条核验后引用，9 次模型，53,092 Token，核算 ¥0.185394，迭代达上限后停止 |
| 生产服务 research_assistant | 8edcff5405534c37b728a8442b06da92 | answered，4 条网页引用，2 次模型 |
| 生产服务 research | 250d688df57949cc8227dfdb991ba006 | answered，4 条网页引用，2 次模型 |
| 生产服务 knowledge | a38db0808154428b8636d678b8f5627e | answered，1 条内部引用，2 次模型 |

账本 `.knowledge/execution.sqlite`、SDK checkpoint `.knowledge/checkpoints.sqlite` 及 `research_runs/<run_id>/` 保存原始证据、工具结果、核验及报告。云测摘要不包含凭证或正文；完整持久化内容应按内部材料管理，不加入 Git。

## 保留的失败

云端测试采用严格断言。外部失败产生失败 JUnit，不会用离线结果替代，也不会跳过后算通过。

- 初期 `sdk-cloud-results.json`、`sdk-knowledge-retry.json` 保留连接失败。
- `sdk-v2`、`sdk-v3` 定位到 SQLite 写争用，已改为 WAL、FULL 持久化、进程内写锁及只读检查；这些是本地实现缺陷，不归类为云服务问题。
- `sdk-v4/sdk-cloud-results.json` 内部问答成功；网页抓取和 DeepSeek 规划分别超时受控退出，没有再出现 SQLite 错误，未知模型请求保留预留。
- `cloud-server-v1`、`cloud-server-v2` 包含三个生产入口的成功调用，但首个网页任务在中断前已连接失败，不能据此宣称该次付费恢复通过。
- `server-v4` 发现挂载盘上的测试记录器并发追加丢行，已串行化 fixture 日志。应用账本中的完成结果仍存在，不是应用证据丢失。

以上相对路径均位于 `.knowledge/acceptance/execution-20261027/`，没有删除或覆盖先前失败。最终付费恢复报告为 `cloud-server-v3/cloud-server-results.json`，其实际结果独立于确定性服务测试。

最终真实付费恢复子场景已通过报告内的恢复断言：任务 `b87f5a955ff44dd6a8408e5051c44c56` 在规划模型请求中断，停止服务后重启恢复为 answered（旧 knowledge 状态，execution.reason 为 partial_coverage）。逻辑任务及线程 ID 不变；模型调用 1 → 4，Token 占账 5,527 → 11,072，核算金额 ¥0.053445 → ¥0.073338。原先在途请求转为 unknown，仍保留 ¥0.053445，未因恢复退回或重置。该子场景与后续三个入口的可用性断言处在同一个测试中，后续外部调用失败使整项 JUnit 仍为失败，不能表述为“该云端测试全通过”。

最后两组付费测试结果：

- `sdk-v5/sdk-cloud-results.json`（121.53 秒）：knowledge answered；research 经 Tavily 实搜后 partial；research_assistant 实际委派两个单元，内部来源遇到 Qdrant schema 失败，网页单元还反复把 URL 填入 source，被参数检查拒绝，没有发起网页抓取，最终触发 iteration_limit，80.63 秒内受控退出。该次包含工具接口约束及反馈不足的问题，不能全部归因于外部服务。整组严格断言失败，无未核验草稿。
- `cloud-server-v3/cloud-server-results.json`（276.57 秒，包含服务启动/停止与多任务）：上述付费恢复成功，research_assistant answered；后续 research 抓取失败、knowledge 核验服务失败，分别约 21.57 / 74.24 秒结束。整组严格断言失败，原始日志、checkpoint 及预算证据完整保留。

结论：本地自动验收和真实服务恢复/预算连续性已有证据；三个入口的 SDK 与生产服务均有成功记录，但两组最终付费全链路用例没有全绿。未提高重试、迭代或成本上限来掩盖这些失败。

依赖固定 Deep Agents 0.7.29、LangGraph 1.2.16、Agent Server 0.16.6、CLI 0.4.38、langchain-openai 1.7.2，锁文件已更新。静态验证包括 Ruff、uv lock --check，以及本次修改的 12 个研究流程模块的 mypy，没有把有限范围类型检查宣称为全仓库检查。

## 工具集成修复

根据上述真实失败的参数回放，`collect_evidence` 现使用带 `source: Literal["internal", "web"]` 的严格输入模型。空查询、非字符串、额外参数在来源访问之前被拒绝；未知任务和越界通道返回同一套可纠正的结构化错误。错误不回显非法参数值，明确给出 `invalid_fields`、冻结的 `allowed_scope`、`retryable=false` 和纠正指引。协调器及研究单元都能看到程序提供的来源范围，保留原 URL 约束及预算，不靠提高轮数绕过失败。

新增 `test_research_tool_contract.py` 的 8 项测试走真实 Deep Agents 原生委派及 BudgetedChatOpenAI HTTP 适配器，使用 MockTransport 确定性回放：URL 误填、hybrid、未知任务、越界内部来源、空查询、错误类型、额外 URL 参数能得到具体反馈并纠正为合法 web 调用；最终只访问一次原范围内的网页来源。持续非法参数的模型在原三轮限制内停止，外部来源访问次数为零。这是工具协议回归，不代表重新通过付费云端全链路。

修复后全量离线 **332 passed**，49.97 秒，JUnit：`.knowledge/acceptance/execution-20261027/tool-contract-offline-junit.xml`。Ruff 和受影响模块的 mypy 通过。该轮修复没有改动依赖、价格卡、轮数或成本上限；随后按要求执行的付费云测见下一节，先前失败记录完整保留。

## 工具修复后的最终云测（2026-10-27）

本轮运行真实生产模型、Tavily、网页抓取及现有 Qdrant 知识库。未修改生产代码或测试断言，没有提高预算或重试上限。SDK 和服务组最初同时访问同一执行账本；发现跨进程锁争用后，等待 SDK 完成，再单独复跑服务组一次。三组严格 JUnit 均为 **1 failed**，不能宣称最终验收全绿。

| 用例 | 结果与证据 |
| --- | --- |
| SDK 三入口，147.22 秒 | `sdk-v6/sdk-cloud-results.json`：knowledge answered，1 引用；research 与 research_assistant 均 error，停止原因为 token_limit，无核验通过的报告 |
| 复杂任务工具集成 | 实际委派 2 个研究单元，7 次 collect_evidence 参数全部通过严格 schema（internal 4 次、web 3 次），没有再把 URL 当作 source；网页抓取及内部检索成功，详见 `sdk-v6/cloud-audit.json` |
| 首次服务组，74.80 秒 | `cloud-server-v4/cloud-server-results.json`：付费任务中断及重启恢复成功；后续创建 research_assistant 任务时，BEGIN IMMEDIATE 抛出 SQLITE_BUSY，尚未创建该逻辑任务，剩余三个入口未全部执行 |
| 串行服务组，160.09 秒 | `cloud-server-v5/cloud-server-results.json`：付费恢复再次成功；后续 research_assistant、research 网页连接失败，knowledge 的 Qdrant schema 查询两次尝试后超时，均在 collection_failed 终止 |

SDK 的失败不能全部归因于云服务：research 的 Tavily 和三次抓取均完成，生成调用实际使用 39,471 Token，其中输入 38,684；后续核验调用的保守预留超过剩余预算，被调用前拦截。复杂任务的研究单元达到原三轮限制后停止，生成阶段有一笔 29,028 Token 的请求未获得可落盘的结果，保留预留；后续预留触发 token_limit。该未知请求的具体上游异常未在结果摘要中记录，不把它臆测为某一种云故障。需要继续完善证据上下文裁剪及生成/核验的预算分配，不能用放宽总上限解决。

两次真实付费恢复分别保留原 run_id / thread_id：

| run_id | Token 占账 | 模型调用 | 核算金额 | 原在途占账 |
| --- | --- | --- | --- | --- |
| 7de6660f26da4f92b513d475282cf169 | 5,527 → 11,039 | 1 → 4 | ¥0.053445 → ¥0.073032 | ¥0.053445 转 unknown 后保留 |
| d481fbdb630d40abb35597984a41489c | 5,527 → 11,069 | 1 → 4 | ¥0.053445 → ¥0.073347 | ¥0.053445 转 unknown 后保留 |

两次恢复均返回 knowledge 的 answered，execution.reason 为 partial_coverage，符合旧入口的状态兼容约定；恢复断言通过不代表整个服务测试通过。首轮 SQLITE_BUSY 属于本地跨进程写争用，串行复跑未复现，但尚未修复，不能归为外部可用性问题或据此宣布问题消失。

本轮 8 个已创建逻辑任务的总核算占账 **¥0.637105**（包含未知及未结算预留，非供应商账单）；每任务金额、Token、调用数及搜索次数均未超过原上限。测试结束活跃任务为 0；账本与 SDK checkpoint 的 SQLite quick_check 均为 ok。失败任务没有发布未核验答案。完整摘要：`.knowledge/acceptance/execution-20261027/final-cloud-summary-v6.json`，同目录保留三组 JUnit、原始服务日志、任务 checkpoint 及先前全部失败记录。

## 后续账本锁修复及 Token 容量核算

针对上轮云测发现的本地锁争用，账本新增跨进程写入门控：使用规范化数据库路径及稳定的 `execution.sqlite.writer.lock`，schema / WAL 初始化与所有写事务共用。保留进程内线程锁，WSL 通过已安装的 util-linux `flock` 取得限时阻塞锁；只传继承的文件描述符，不使用 shell。辅助进程取得锁即退出，写入方继续持有同一 open-file-description 锁，退出后由操作系统释放。接口语义见 [flock(1)](https://man7.org/linux/man-pages/man1/flock.1.html)。等待上限仍为 5 秒；超时返回 ledger_busy，不重放事务体，未增加任务预算或 Python 依赖。参与同一账本写入的 SDK 和常驻 Agent Server 均需加载新代码。

本轮没有只按原生文件系统测试判定成功。最初轮询文件锁在 Windows 挂载盘出现饥饿，`ledger-lock-mounted-junit.xml` 保留测试进程等待超时，`ledger-lock-mounted-v2-junit.xml`、`ledger-lock-mounted-v3-junit.xml` 保留 ledger_busy 失败。单纯让出调度时间仍不足，最终使用内核阻塞等待；没有延长生产锁等待上限。测试进程允许 45 秒完成整批 80 次预留，区别于单次锁等待的 5 秒上限，未减少压力或放宽预算断言。

最终代码的验证：

| 验证 | 结果 | 记录（相对本次 acceptance 目录） |
| --- | --- | --- |
| 全量离线 | 338 passed，62.81 秒 | ledger-lock-offline-v3-junit.xml |
| 实际 Windows 挂载盘的 6 项多进程回归 | 6 passed，44.68 秒 | ledger-lock-mounted-v4-junit.xml |
| 同一挂载盘再次执行四进程并发预留 | 1 passed，34.39 秒 | ledger-lock-mounted-v5-junit.xml |
| 真实本地 Agent Server 三入口、中断及重启恢复，依赖为确定性替身 | 1 passed，84.42 秒 | ledger-lock-server-v3-junit.xml、ledger-lock-server-v3/server-acceptance.json |

新回归使用仅 25 毫秒的 SQLite busy timeout 放大争用：初始化和写事务在进入 SQLite 前等待已有写入方；四进程共 80 次预留恰好 40 次成功、40 次 token_limit，没有额外 ledger_busy；全部占账均为 reserved，总计 40 Token / 模拟 ¥1，余额为零。另验证持锁进程被杀后的自动解锁及未提交写入回滚、限时等待不执行事务体、四进程同时初始化不丢任务。以上模拟账本不调用任何付费模型或检索服务，不计入上一节的真实云测费用。Ruff、格式检查、两处生产模块的 mypy 及 git diff --check 通过。没有重新执行付费云测，旧云端失败不改写为通过。

Token 问题另做了零网络请求的 checkpoint 回放：构造原生产 structured-output 请求，在模型适配器发送前截获，用同一冻结 tokenizer 和价格卡计算预留，而非简单根据已用 Token 猜测。结果保存在 `token-capacity-analysis-v1.json`：

| 原任务 | 已占 Token | 下一次调用预留 | 放行该调用所需总额 |
| --- | --- | --- | --- |
| SDK research 的核验 | 39,471 | 28,145 | 67,616 |
| SDK research_assistant 原样重发未知的生成请求 | 45,527 | 29,028 | 74,555，尚未包含后续核验 |

因此，为**新任务**将累计 max_tokens 从 64,000 配置为 128,000，确实能容纳这两个被拦截调用的预留；这不等于核验结果必然通过，也不解决外部连接故障、研究轮数或累计时间。未知请求的预留仍保留；每任务 ¥5、24 次模型调用、单次输出 4,096 和原有超时/重试限制可以继续生效。已创建任务的冻结配置和当前默认值未被改动。上下文裁剪仍有助于减少重复输入与延迟，但提高一个合理的任务总额也是有效的配置调整。

验证环境说明：一次 uv 命令在没有活动环境标记时误建了未安装依赖的本地 `.venv`。后续全部命令显式选择原 `.venv`，未更换依赖；按用户不批量删除的约束保留该目录。

结构化摘要、源码哈希及两次挂载盘账本审计：`.knowledge/acceptance/execution-20261027/ledger-lock-fix-summary.json`。价格卡哈希与前轮云测一致，生产账本活跃任务为 0。

## 128k 最终真实云测（2026-10-28）

在用户要求下，使用前述账本改动创建新的付费验收任务，将全任务 Token 上限设为 128,000。只通过本次进程的 RESEARCH_LIMITS_FILE / RESEARCH_PRICE_CARD 使用独立配置，保留每任务 ¥5、24 次模型调用、3 次研究决策、60 / 20 秒单次超时、一次重试、4,096 单次输出及 300 秒活动时间。没有修改生产代码、全局默认、旧任务预算或测试断言。

本节结论优先于前节的隔离回归结果：**真实服务组完整通过，但 SDK 两组均失败，整体验收仍未通过，账本锁问题尚未彻底解决。** 没有继续付费重试以凑齐成功记录。

| 组别 | 结果 | 实际观察 |
| --- | --- | --- |
| SDK 与服务组同时执行，访问同一账本 | 1 failed，60.11 秒 | knowledge 抛出 ExecutionStopped，执行进程结束后账本仍为 running；research 搜索失败而 collection_failed；research_assistant 在启动阶段因 ledger_busy 失败，尚未委派研究单元 |
| 真实 Agent Server 三入口及服务重启 | **1 passed，244.75 秒** | research_assistant answered / 4 引用，research answered / 4 引用，knowledge answered / 1 引用；规划模型请求中断、关闭服务、重启并恢复成功 |
| 等服务组结束后单独复跑 SDK，一次隔离验证 | 1 failed，48.52 秒 | ResearchRuntime.__aexit__ 的 5 秒退出清理超时，控制台同时出现未关闭 transport / socket 的 ResourceWarning；最终 reports 为空，初始触发异常被清理异常覆盖，不能断言它来自云服务 |

服务恢复任务为 `4139ce338c8a4a92b24023a11954bf09`，run_id / thread_id 不变，模型计数 1 → 4，Token 占账 5,527 → 11,093，核算金额 ¥0.053445 → ¥0.073392。原在途模型请求转 unknown，¥0.053445 未退回、未重置。恢复结果为旧 knowledge 入口的 answered，execution.reason 为 partial_coverage。后续三个独立入口均通过该组严格引用断言，因此本次服务组可以表述为整项通过；验证通过 Agent Server API 完成，不等于手工浏览器 Studio 操作已验证。

SDK 隔离运行中，复杂任务登记了研究委派后中断，未完成取证、生成及核验。所有新任务的冻结配置确认为 128k，本轮未触发 token_limit；但复杂大上下文任务没有完成，因此不能据此宣布提高额度已通过全链路验收。需要先解决 SDK 的本地写锁等待、失败收尾和异常诊断缺失。

首次 SDK 的 knowledge 及隔离 SDK 的 knowledge / research 共三个任务，在执行进程已退出后仍标记 running。先将原状态、预算及 owner 存活检查保存到 `sdk-before-cleanup.json`，再通过生产控制 API 将这些本次测试任务暂停，保留原 checkpoint、预算及恢复身份，不手工改写 SQL 状态、不取消成终态。`sdk-cleanup.json` 记录了这些操作。另一个复杂任务保持 interrupted；不存在仍在运行的测试进程或任务。暂停后的状态不能代替原始失败结果。

本轮 10 个逻辑任务总核算占账 **¥0.586451**，包含未知和未结算预留，不是供应商账单。各任务的金额、Token、调用、搜索及操作尝试次数均未超过原限制；账本和 SDK checkpoint 的 SQLite quick_check 均为 ok。没有发布未经最终核验的 SDK 草稿。

所有本节相对路径位于 `.knowledge/acceptance/execution-20261028/`：

- `manifest.json`、`limits-128k.json`、`price-card.json`：依赖版本、源码哈希、冻结计价与配置；模型 tokenizer 哈希已核对。
- `sdk-128k-v1-junit.xml`、`sdk-128k-v1/sdk-cloud-results.json`：首次 SDK 失败。
- `cloud-server-128k-v1-junit.xml`、`cloud-server-128k-v1/cloud-server-results.json`：服务组通过、恢复前后预算和三个入口引用；同目录保留服务日志和宿主 checkpoint。
- `sdk-128k-v2-junit.xml`、`sdk-128k-v2/sdk-cloud-results.json`：SDK 隔离复测的清理超时，空 reports 按失败保留。
- `parallel-audit.json`、`sdk-before-cleanup.json`、`sdk-cleanup.json`：来源错误、操作计量、异常退出原状态及暂停动作。
- `final-cloud-summary.json`：完整汇总、所有任务及预算检查。源码哈希与运行前相同，没有将失败云测改写为通过。

## SDK 收尾、账本生命周期与网页重试修复（2026-10-28）

本轮针对上一节的 SDK 本地失败修改了代码，并在同一个 WSL、原 Python 环境、Windows 挂载盘及现有知识库上验证。**已修复并验证本地锁负载、任务收尾、异常覆盖及网页重试缺陷；最终两组真实云测仍未全绿，不能宣布整体验收通过。** 本节的付费测试仍使用上一轮冻结的 128k、每任务 ¥5、24 次模型调用、3 次研究决策、60 / 20 秒单次超时、最多一次重试和 300 秒活动时间，没有提高限制或重置历史任务。

具体修复：

- 进程内写入改为按到达顺序排队，保留跨进程 `flock` 及两层共用的 5 秒等待截止时间。心跳持久化约每秒一次，暂停/取消仍每 0.2 秒检查。
- 账本保留一个空闲连接，避免每个短事务关闭最后一个 SQLite 连接时反复执行 WAL checkpoint、清理 WAL/SHM。挂载盘诊断捕获到了事务提交和关闭连接处的等待；仅调整排队和心跳不足以消除此开销。WAL、FULL 持久化及原子预算预留保持不变。
- 退出时先排空已提交给线程的心跳，再用单个事务保存剩余活动时间、checkpoint ID、最终状态及释放所有权。checkpoint 读取失败不再跳过释放；启动 claim 遇到取消时先等待线程返回并释放已取得的身份。内部 `finish` / `close` 新增的元数据参数均为可选关键字参数，原调用兼容。
- Runtime 即使等待任务退出超时，也会继续关闭所有模型的同步/异步客户端、账本空闲连接及 SDK checkpointer。清理失败附加到原始异常，避免覆盖初始故障。
- SDK 云测在启动前登记每个入口，分别保留启动、执行、状态审计及 Runtime 异常，一个入口失败不再让整组 reports 变空；引用及委派断言保留，并增加完成状态断言。
- 新增只含异常类型、受控原因、状态码和代码位置的诊断，不记录任意异常消息、模型提示或凭证。
- 首轮复测进一步发现：搜索器外层的 20 秒超时先取消预算执行器，导致原本允许的那一次重试无法运行。受控搜索现只由预算执行器管理每次尝试；非受控搜索仍有原 20 秒上限。网页错误包装保留显式原因链，让连接失败、429、5xx 正确进入原有重试，401 和内容校验失败仍不重试。各尝试单独占账，未知费用不退回。

离线及本地服务验证：

| 验证 | 结果 | 证据（本节相对路径均位于 `.knowledge/acceptance/execution-20261028/`） |
| --- | --- | --- |
| 最终全量离线 | **353 passed**，61.77 秒 | `sdk-fix-offline-v3-junit.xml` |
| 挂载盘生命周期回归 | **9 passed**，57.81 秒；包含三个 SDK 入口与独立进程同时写同一账本、checkpoint 失败、启动取消、清理超时及资源关闭 | `sdk-fix-lifecycle-mounted-v3-junit.xml` |
| 挂载盘多进程锁回归及三个入口并发 | **7 passed**，40.22 秒；仍以 25 毫秒 SQLite busy timeout 放大争用 | `sdk-fix-mounted-v2-junit.xml` |
| 网页搜索/抓取及重试回归 | **57 passed**，7.07 秒；验证超时后仅重试一次、双次占账、取消不重试、429/503/401 分类 | `sdk-fix-web-retry-junit.xml` |
| 真实本地 Agent Server 三入口及重启恢复，确定性外部依赖 | **1 passed**，26.54 秒 | `sdk-fix-server-v1-junit.xml`、`sdk-fix-server-v1/server-acceptance.json` |

原代码的挂载盘三个入口并发回放总耗时 51.90 秒，保留空闲连接后的同一用例执行耗时 17.96 秒；这是本地测量，不是云服务性能承诺。最初只调整排队/收尾的挂载盘探索仍出现启动等待超时，诊断后中止该批测试，其 `sdk-fix-v1-junit.xml` 的 1 failed / 10 passed / interrupted 原样保留，不计入最终通过数。未删除测试目录或覆盖旧失败。

Ruff、格式及 `git diff --check` 通过。六个受影响生产模块通过 `mypy --follow-imports=skip --ignore-missing-imports` 的隔离检查；扩大到依赖类型检查时，Runtime 的 LangGraph 包装接口仍报告 16 项类型不匹配，未将隔离检查称为完整依赖或全仓库类型通过。

真实云测均让 SDK 与独立 Agent Server 同时访问生产账本，保留中断、关闭服务、重启恢复及严格引用断言：

| 组别 | 严格结果 | 观察 |
| --- | --- | --- |
| 首次修复后 SDK | **1 failed**，进程 118.55 秒 | knowledge answered / 1 引用；复杂任务委派 2 单元，partial / 10 引用；research 搜索被外层超时取消，collection_failed。由此定位并追加网页重试修复。 |
| 首次修复后服务组 | **1 failed**，进程 104.94 秒 | 三个新入口分别 answered / 9、6、1 引用；恢复任务的剩余一次模型尝试发生 ConnectTimeout，随后 retry_limit，恢复断言未通过。 |
| 最终 SDK | **1 failed**，进程 108.18 秒 | knowledge answered / 1 引用；复杂任务实际委派 2 单元，partial / 8 引用，78,902 Token、¥0.365577，iteration_limit 后完成最终核验；research 的 Tavily 两次尝试均超时，collection_failed，保守占账 ¥0.32。无 Runtime 清理异常。 |
| 最终服务组 | **1 failed**，进程 172.88 秒 | research_assistant answered / 4 引用；research answered / 4 引用；knowledge 的 Qdrant schema 两次超时，collection_failed；恢复任务在生成阶段连续两次模型 ConnectTimeout，generation_failed。 |

最终恢复任务 `a34b3db9952543e3a6c6eb09e67f4cb4` 保留 run_id / thread_id，原请求的 ¥0.053445 转为 unknown 后仍完整占账。模型调用 1 → 4，Token 5,527 → 20,640，金额 ¥0.053445 → ¥0.173934。此处证明预算未重置，不代表恢复结果通过。

两轮各 7 个逻辑任务均已自行完成或失败，**没有残留 running 或 owner，没有再用事后暂停改写测试状态**。两轮日志中的 `ledger_busy`、`SQLITE_BUSY`、`execution_cleanup_failed`、`ResourceWarning` 均为 0，SDK `runtime_exception` 为 null；这只描述本轮观察，不保证任意持续磁盘故障下都可完成清理。所有任务的 Token、金额、调用、搜索及单操作尝试次数均在冻结限制内。两次账本和 SDK checkpoint 的 `quick_check` 均为 ok，没有发布失败任务的未经核验报告。

第一轮总核算占账 ¥0.896125，最终轮 ¥1.139513，合计 **¥2.035638**，包含未知及未结算预留，非供应商账单。最终轮源码与运行前 manifest 一致；第一轮后追加网页修复，因此第一轮 manifest 与最终源码不同，不能混用其版本证据。

随后执行了零凭证、零模型/搜索请求的 DNS / TCP / TLS 探测：三个配置目标在探测时均能建立 TLS，未发现进程环境里的 HTTP 代理配置。这只能排除当时持续不可达，不能否定云测中已记录的间歇性连接及请求超时，也不足以把问题归结为供应商故障。没有修改系统 DNS、代理或网络路由来掩盖失败。

完整证据：`sdk-repair-cloud-v1/`、`sdk-repair-cloud-v2/` 各自保留 manifest、原始日志、严格 JUnit、SDK / 服务摘要和 `audit.json`；零费用连接诊断为 `sdk-repair-network.json`。本地修复已完成，**整体验收剩余阻塞是本轮真实搜索、模型与知识库请求的超时，仍需在可靠连接条件下通过同一严格云测后才能标记全绿**。没有继续重复付费测试以凑齐成功记录。
