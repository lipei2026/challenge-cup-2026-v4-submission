# V4 合约内自观测数学智能体

本仓库保存用于正式测评的 `V4-ContractTelemetry-Submission` 数学智能体。它是一个可以独立提交的
最小运行仓库，不包含本地数据集、参考答案、实验输出或评测日志。

## 评测入口

评测平台从仓库根目录的 `user_agent.py` 加载智能体：

```python
from user_agent import ReasoningAgent

agent = ReasoningAgent(client=official_client)
result = agent.solve(problem, metadata)
```

入口要求平台传入官方 Intern-S client。提交入口只向冻结 V3 暴露约定的
`client.chat(messages, temperature, max_tokens)` 接口，不读取、探测或修改 client 的内部字段。
`solve` 返回一个字典，其中包含非空字符串
`final_response` 和可以被 JSON 序列化的 `trace`。本仓库不保存 API Key，也不要求读取
本地密钥配置文件。

## V4 合约适配层

V4 保留 V3 推理图，但正式入口的 `_ChatOnlyClient` 只调用官方 client 的 `chat()`。适配器自行记录
调用次数、单次耗时、总墙钟时间、请求 `max_tokens`、返回字符数和预期结尾协议是否完整。
这些记录只来自调用参数、返回字符串和本地时钟，不读取官方 token usage、finish reason、鉴权字段
或任何 telemetry 私有接口。V3 所需的 `reset_telemetry`、`set_telemetry_context` 和
`get_telemetry` 均由适配器在进程内自行实现。

适配器把返回状态拆分为 `empty_response`、`response_incomplete` 和
`suspected_truncated`；协议缺失不会自动冒充官方截断结论。普通题最多调用2次，深度题最多调用4次；
运行到360秒后只允许最终综合、修订或应急答案调用，480秒后不再发起新请求。最后一个调用位始终为
可生成答案的节点预留。

## V3 推理架构

V3 根据题目类型和推理状态动态分配计算量：

1. 简单题优先进入 Direct Solve，避免无条件执行长程推理。
2. 简单题的直接回答被截断时，可以进行一次独立短答案恢复。
3. 证明题或困难题进入基于子目标和已验证引理记忆的受限推理。
4. 推理轮和缺口修复都必须输出结束状态、当前答案和唯一剩余缺口协议。
5. 调用或时间预算接近上限时立即进入最终综合，不继续扩展推理轮。
6. 最终答案经过过程验证；发现明确错误时最多修订一次。
7. 修订或部分最终调用失败时，尽可能保留此前完整且可判分的解答。
8. 未被内部节点捕获的超时或异常会在根入口触发一次应急直答，保证接口仍返回非空结果；入口只发起一次调用，重试和超时由平台 client 管理。
9. 所有正式答案提示要求首行先给 `FINAL_ANSWER`，正文后再在末行重复，降低尾部截断造成的不可判分风险。

## 文件说明

- `user_agent.py`：比赛要求的根入口文件。
- `user_agent_v3.py`：V3 自适应计算、短答案恢复和推理预算控制。
- `user_agent_v2.py`：已验证引理记忆、最终综合和过程验证。
- `user_agent_adaptive.py`：V2/V3 继承的 Direct/Deep 题型路由。
- `user_agent_new.py`：共享的 LangGraph 状态、协议解析和基础工具函数。
- `llm_client.py`：本地调试使用的兼容 client；正式评测使用平台提供的 client。
- `requirements.txt`：运行所需的 Python 依赖。

其中 V3 及其继承链文件保持冻结；V4 的 client 合约隔离、自观测 telemetry 和顶层异常降级只位于
`user_agent.py`。

## 运行约束

- 运行时只使用官方 Intern-S client 和本地 Python 库。
- 不调用其他在线模型、外部 API、联网检索或在线 MCP。
- 不依赖绝对路径、隐藏测试数据、参考答案或非 Python 工具链。
- 正式评测入口不依赖平台 client 的私有 telemetry 方法；telemetry 全部由适配器自行产生。
- Python 版本需要为 3.10 或更高版本。

## 提交前检查

建议在干净的 Linux/Python 环境中安装 `requirements.txt`，并确认：

1. 可以从 `user_agent.py` 导入 `ReasoningAgent`。
2. `ReasoningAgent(client=official_client)` 可以正常初始化。
3. `solve(problem, metadata)` 返回非空 `final_response`。
4. 返回字典及 `trace` 可以被 JSON 序列化。
