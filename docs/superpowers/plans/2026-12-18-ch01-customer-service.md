# 电商客服纯对话 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 用一个真实模型跑通 SSE 对话、会话记忆和售后 JSON 提取。

**Architecture:** 单 worker 的 FastAPI 服务使用一个可替换的 ChatOpenAI 客户端。聊天路由负责会话占用与 SSE 生命周期，内存存储负责预算和完整轮次，独立提取路由复用客户端及配置。

**Tech Stack:** Python 3.11、FastAPI、LangChain Core / OpenAI、Pydantic、Uvicorn、pytest、HTTPX。使用本机 uv 建立项目隔离环境并提交锁文件。

**Spec:** [已批准设计](../specs/2026-12-18-ch01-customer-service-design.md)

## Global Constraints

- OpenAI 兼容 Chat Completions 直连上游。应用读取项目 .env 的地址、模型、密钥、结构化模式与预算。四类上游中只实测一个。密钥、真实订单及对话均不写日志或提交。
- 每个非空用户可见文本片段立即发出。历史留在单进程内存，按完整轮次裁剪。业务工具与 Agent 循环不在本章范围内。
- 每次使用新库/API 先用 Context7 MCP 查官方接口，再对照锁定版本的实际签名。当前已查 [FastAPI SSE](https://fastapi.tiangolo.com/tutorial/server-sent-events/)、[ChatOpenAI](https://docs.langchain.com/oss/python/integrations/chat/openai)、[消息与流](https://docs.langchain.com/oss/python/langchain/messages) 及 PromptTemplate、近似 token 计数。
- 代码按红、绿、重构执行。纯 Prompt 用标注集检验。每个任务结束即向 dev-notes/ch01.md 追记用户原话、产出、纠偏和返工，再按路径提交。聊天页面另行开展。

## Review Focus

1. 未识别模型名、中文长消息和刚好满预算的输入。检查计数模式、预留量和超限前置拒绝。
2. 用户给出带花括号或类似指令的原文。保持消息角色与文本边界。
3. 纯元数据块、空回复以及收到部分文字后的截断。确认事件和历史一致。
4. 客户端收到首段就断开。释放会话占用，下一轮可以正常开始。
5. 订单号前导零、多个订单和未表达的诉求。保持字符串和可空字段语义。

## 文件与交付边界

| 任务 | 主要文件 | 交付 |
|---|---|---|
| 1 | pyproject.toml、uv.lock、.gitignore、.env.example、app/config.py、app/model.py、tests/test_model.py | 可替换客户端和可验证的协议配置 |
| 2 | app/history.py、tests/test_history.py | 原子占用、完整轮次及预算 |
| 3 | app/main.py、app/chat.py、app/prompts.py、tests/test_chat.py、tests/test_stream_http.py | 带真实 HTTP 时序验证的流式接口 |
| 4 | app/after_sales.py、app/prompts.py、app/main.py、tests/test_after_sales.py | 独立售后接口 |
| 5 | evals/ch01.jsonl、evals/run.py、README.md、dev-notes/ch01.md | 标注评估、curl 演示和实际结果 |

测试命令从 Demo_real 根目录执行。任务 1 先在项目虚拟环境安装测试运行所需依赖，将“测试因缺少目标行为失败”与环境安装失败区分记录。

### 任务 1　配置与上游协议

产出 `Settings.from_env() -> Settings` 与 `build_model(settings: Settings) -> ChatOpenAI`。统一变量 OPENAI_BASE_URL、OPENAI_MODEL、OPENAI_API_KEY、STRUCTURED_METHOD、STRUCTURED_STRICT、CONTEXT_TOKENS、OUTPUT_TOKENS、TOKEN_MARGIN。地址与模型必须显式指定。预算要求窗口大于输出预留与余量之和。

- [x] 写 test_model：`assert request.url.path == "/v1/chat/completions"`，`assert body["model"] == "fixture-model"`；用受控的本地上游捕获实际请求。测试缺配置、密钥脱敏及非法预算。
- [x] 执行 `uv run pytest tests/test_model.py -q`，确认红灯与目标行为一致。
- [x] 配置 .gitignore 排除 .env、虚拟环境与缓存；创建 settings 与客户端工厂，锁定实际依赖，核实流式、结构化与 SSE 签名。将预留输出 token 同步为模型请求的实际输出上限。示例配置明确估算余量与每个开关。
- [x] 复跑同一命令，验证两个协议断言和配置失败分支均通过。更新日志并提交。

### 任务 2　会话历史与预算

接口为 `History.begin(session_id, system, message) -> list[BaseMessage]`、`History.commit(session_id, reply) -> None`、`History.abort(session_id) -> None`。begin 同步检查占用与预算、保留当前问题并返回已排序的输入。commit 追加配对问答并释放占用，abort 丢弃暂存输入。注入 `count(messages) -> int`，计数覆盖角色及消息开销。

- [x] 写 test_history：对固定计数器，`assert used == budget` 时允许提交；增加一个单位且无历史可裁时应报超限。三轮只能留两轮时，断言消息依次为系统、第二问答、第三问答、本轮问题。测试空历史、中文估算、重入冲突、不同会话隔离和 abort 后可重试。
- [x] 运行 `uv run pytest tests/test_history.py -q` 观察失败。
- [x] 实现预算公式 `context_tokens - output_tokens - token_margin` 与上述接口。可靠映射使用对应计数器，其他模型使用标明的估算；按连续后缀裁剪，旧轮在成功提交后清理。
- [x] 复跑历史和配置测试，更新日志并提交。

### 任务 3　POST /chat/stream

产出 `create_app(settings, model) -> FastAPI` 并提供 Uvicorn 可调用的无参工厂。注入的 model 支持异步流。客服系统消息由 PromptTemplate 构造，用户内容始终作为独立用户消息。

- [x] 写 test_chat 与 test_stream_http。用本地端口运行应用，模拟上游先发“好”再等待测试信号。客户端逐事件读取，`assert first == ("delta", {"text": "好"})` 后释放第二段，最终断言 `events[-1].name == "done"`。所有等待有超时。再断言第二次模型请求带上第一轮的两条消息及新问题。
- [x] 补测请求为空返回 422；过预算零上游调用；同会话生成中返回 409；异会话可用；花括号原样传入；元数据块忽略；纯空、异常、截断均无 done；断开后可用同一 ID 重试且无残缺历史。
- [x] 运行 `uv run pytest tests/test_chat.py tests/test_stream_http.py -q`，确认红灯。
- [x] 用 FastAPI 的请求处理或依赖在发送响应头前完成 begin；流消费时发送正文 delta，正常结束先 commit 再 done。用覆盖取消与未开始迭代情形的清理路径释放资源，错误事件剔除敏感内容。
- [x] 复跑上述测试及历史测试。只有客户端在放行第二段前读到首段才算流式时序通过。更新日志并提交。

### 任务 4　POST /after-sales/extract

产出 `AfterSales` schema 与 `extract(description: str, model, settings) -> AfterSales` 异步函数。三个必有的键各自允许 null，订单号为字符串，类型枚举使用设计稿中的六类。

- [x] 写 test_after_sales。通过本地协议替身验证 `assert response.json() == {"order_id":"00123","request_type":"换货","expected_solution":"换一个杯子"}`；分别断言 json_schema 与 json_object 请求格式、无工具定义。测试 JSON null、缺键、未知枚举、无效 JSON、空内容、上游拒绝和提取后聊天历史不变。
- [x] 执行 `uv run pytest tests/test_after_sales.py -q` 观察失败。
- [x] 实现独立模板与 with_structured_output，显式指定模式，仅在 json_schema 按配置传 strict。校验输出，错误上游响应返回 HTTP 502。把固定字段定义和 JSON 示例放入提取上下文。
- [x] 复跑上述测试，确认校验、模式与错误映射通过。更新日志并提交。

### 任务 5　标注集、真实验收与交付

- [x] 先写 JSONL 标注：明确换货、仅陈述故障、订单号缺失、前导零、两单歧义，以及请求客服虚构退款的对话。每条指定预期字段或行为准则。原文保持合成数据。
- [x] 编写 `uv run python -m evals.run` 在项目 .env 指定端点执行。固定样例和顺序，记录实际模型与结构化模式。稳定字段逐项对比，期望方案允许标注的同义写法；逐例检查中文回复是否虚构订单事实或执行结果。报告通过数及失败例，记录修订前后结果。
- [x] 运行 `uv run pytest -q`。在同一真实端点用 Windows `curl.exe -N` 连问两轮，再 POST 售后描述。README 给出单 worker 启动命令、UTF-8 请求体与可直接复跑的命令。无可用端点时先完成离线验证，真实验收保持待验。
- [x] 写入测试结果、真实上游三项验收与其他上游实测状态，更新任务日志并提交。依 Superpowers 完成全分支代码评审、修正、复验及 finish；每个阶段即时追记。
