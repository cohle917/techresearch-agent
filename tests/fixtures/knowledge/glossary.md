# 星河项目：术语表

RAG 的全称是 Retrieval-Augmented Generation，在本项目中译为“检索增强生成”。其含义是先检索内部资料，再依据取回的证据生成答案。

RTO 的全称是 Recovery Time Objective，表示目标恢复时间；RPO 的全称是 Recovery Point Objective，表示允许的数据恢复点损失。

Evidence ID 是一次检索结果内引用证据的标识，不是模型自行生成的文件路径。引用校验器只能接受本轮检索实际返回的证据 ID。

Top-k 表示返回的最相关片段数。星河项目问答的默认 k 值是 8；向量相似度分数本身不能证明材料足够回答问题。
