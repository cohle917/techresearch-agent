# 内部文档问答与出处追溯

`knowledge` 是独立的内部资料问答入口。先通过命令导入文档，再用本地 `ask` 命令提问；返回带编号的回答、原文摘录和结构化 `citations`。材料不足时拒答，材料冲突时分别引用并指出分歧。现有 LangGraph Studio 入口也可用于调试。

## 安装与配置

本项目复用 WSL 中已有的 `.venv`，无需创建新环境。在 WSL 中安装本示例及开发依赖，然后激活该环境：

```bash
cd techresearch-agent
uv pip install --python .venv/bin/python -e '.[dev]'
source .venv/bin/activate
```

安装命令针对已有解释器增量安装依赖，保留环境中其他项目的包。以下命令均在该 WSL 环境和本示例目录中运行。在 `.env` 或进程环境中配置：

```dotenv
QDRANT_URL=https://your-cluster.cloud.qdrant.io
QDRANT_API_KEY=replace-me
QDRANT_COLLECTION=techresearch_knowledge_v1
KNOWLEDGE_DATA_DIR=.knowledge
DEEPSEEK_API_KEY=replace-me
```

`DEEPSEEK_MODEL` 和 `DEEPSEEK_BASE_URL` 沿用现有示例设置。导入、检索和 `doctor` 只需要 Qdrant 配置，不需要 DeepSeek 或 Tavily 密钥。相对的 `KNOWLEDGE_DATA_DIR` 路径以本示例目录为基准。

使用启用了 [Qdrant Cloud Inference](https://qdrant.tech/documentation/embeddings/qdrant-cloud-inference/) 的云集群及专用 collection。客户端显式使用 `cloud_inference=True`；固定模型为 `intfloat/multilingual-e5-small`，向量为 384 维，距离为 Cosine。已有 collection 的命名向量或维度不兼容时会报错，不会覆盖重建。

文档片段和检索问题会发送到 Qdrant Cloud；回答时，问题与召回证据会发送到 DeepSeek，用于生成和独立语义校验。知识问答默认关闭 LangSmith tracing 和继承的回调。需要在 Studio 的 **Trace** 面板查看 `knowledge`、各节点和模型调用时，在 `.env` 中配置以下开关并重启 `langgraph dev`：

```dotenv
KNOWLEDGE_TRACING=true
LANGSMITH_TRACING=true
```

LangSmith 密钥、项目及区域 endpoint 沿用现有配置。开启后会向 LangSmith 记录问题、检索片段和答案；设置 `KNOWLEDGE_TRACING=false` 并重启即可恢复关闭。开关不会补录旧运行，需重新提交问题后查看新的 trace。无论开关状态如何，Studio 的 Interact 执行与引用输出均可使用；服务端仍会持久保存调试会话。

## 导入、检索与问答

```bash
python -m knowledge_agent ingest '/mnt/d/资料/产品说明.pdf' '/mnt/d/资料/流程.docx'
python -m knowledge_agent ingest './tests/fixtures/knowledge/platform_overview.md'
python -m knowledge_agent doctor
python -m knowledge_agent search '目标恢复时间是多少？'
python -m knowledge_agent ask '目标恢复时间是多少？'
```

Windows 文件在 WSL 中使用 `/mnt/d/...` 形式的路径；`KNOWLEDGE_DATA_DIR` 也应填写 WSL 可访问的路径。需要绕过环境激活时，可直接用 `.venv/bin/python` 执行 Python 命令。

`ask` 直接调用本地 LangGraph SDK，无需启动 HTTP 服务，也不需要额外申请 LangGraph API 或 API Key。需要 Studio 时，可选择运行 `langgraph dev`，在 Studio 中选择 `knowledge` graph，使用既有的 `messages` 输入，例如：

```json
{"messages": [{"role": "user", "content": "目标恢复时间是多少？"}]}
```

`search` 返回检索证据，不调用答案模型。`ask` 和 `knowledge` graph 完成检索、结构化生成、出处校验、独立语义校验和引用渲染；现有 `research` 网页研究入口仍可使用。知识图不调用网页工具。

首次导入自动创建不存在的 collection。首次导入前运行 `doctor` 会报告 `needs_initialization`，此时尚未验证托管推理；导入后再次运行，只有 `ready` 和 `inference: ok` 才确认推理可用。

支持文本 PDF、DOCX、Markdown 和 UTF-8 TXT。PDF 以文件实际页码定位，封面计入页码，片段不跨页；DOCX 保留正文段落、标题和普通表格的表号与行号；Markdown/TXT 保留原始行号。扫描或无文字的 PDF、加密文件和损坏文件明确报错。首版不做 OCR、复杂表格还原或浏览器上传界面。

切分采用该模型 tokenizer，每片段最多 400 tokens、重叠 60 tokens，来源位置随片段保留。E5 在入库时添加 `passage: `，查询时添加 `query: `；引用仍指向不含前缀的原文。默认检索前 8 个片段，只检索当前有效版本；相似度分数不直接决定能否回答。

每个事实要点由模型选择本轮召回的证据 ID 与程序提供的原文片段 `span_id`；程序根据绑定文档版本、原文内容和位置的编号，直接切取至多 600 字符的连续摘录。模型不再填写 `quote`，Markdown 链接、表格、数字、标点和空白保留原样。未知片段或来源进入最多一次修复流程，不能模糊匹配、跨来源套用或拼接不连续原文。另一次模型调用仍核对语义支持，失败最多修复一次，仍未通过则返回材料不足。文件名、页码、段落、引用编号和本地快照链接由程序生成。最终回答接口不变，自定义生成模型改用 `AnswerSelection`；真实原文仍不能保证语义正确，语义支持需要标注集与人工抽查。

内置生成及核验模型使用原生 JSON 输出，并接收明确的 JSON Schema；程序对完整原始响应严格验证字段类型与结构，空响应、无效 JSON、截断响应和缺失核验字段不能被当作通过。

## 数据与版本

本地数据目录保存原件快照、解析文本和 SQLite 文档目录；Qdrant 保存片段、来源信息和向量。跨会话检索依赖这两部分，备份或迁移必须同时保留本地目录与原 collection 的对应关系。返回的快照路径只能在持有该本地文件的机器上打开。

同一路径、相同内容重复导入会校验并复用已有版本，不重新生成向量；同一路径内容更新会先上传并核验新版本，再以本地事务切换有效版本。失败时旧版本继续可用，重新导入即可重试。文件路径构成文档身份的一部分，移动或重命名原文件后导入会形成另一份文档。

历史版本和未激活的候选片段保留，不自动清理或批量删除。首版按单人、单个本地目录维护，不提供多用户访问控制。

## 验收

离线测试不需要云服务凭据：

```bash
python -m pytest tests/unit_tests -q
```

`tests/fixtures/knowledge` 包含 16 份虚构 Markdown 材料与 25 条标注问题，覆盖中文改写、英文术语、跨文档综合、无答案和冲突。所有姓名、组织、日期和政策均为测试数据。

真实云服务验收默认跳过。配置 Qdrant 与 DeepSeek 后显式启用：

```bash
RUN_KNOWLEDGE_CLOUD_TESTS=1 python -m pytest tests/integration_tests/test_knowledge_cloud.py -q \
  --junitxml=knowledge-cloud-results.xml -o junit_family=xunit1
```

此测试会写入全新 `knowledge_acceptance_<随机标识>` collection，并产生托管向量化和模型调用费用。它不会复用业务 collection，也不会删除远端 collection；测试后如需清理，请在 Qdrant 控制台手动处理该明确名称的 collection。

验收先重复导入并重新打开本地知识目录，再计算所有可回答及冲突问题的关键证据 recall@8，要求至少 90%。同时检查期望状态、必需来源引用、摘录与本地快照的一致性。每条问题的回答及引用保存到测试临时目录中的 `knowledge_acceptance_report.json`；JUnit 属性记录报告路径、数据目录及 collection 名称，便于逐条人工核对。仅运行离线测试或看到云测试跳过，均不能说明已达到真实服务召回率或答案质量门槛。

运行依赖使用 [Qdrant 官方 Python 客户端](https://github.com/qdrant/qdrant-client) 访问托管推理，[pypdf](https://github.com/py-pdf/pypdf) 和 [python-docx](https://github.com/python-openxml/python-docx) 解析文档，[Hugging Face tokenizers](https://github.com/huggingface/tokenizers) 执行模型一致的切分。各依赖只承担对应格式或服务的边界功能，不加载本地 embedding 模型。
