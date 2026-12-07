# fde-portfolio

一个面向 FDE（Forward Deployed Engineer）求职与能力展示的作品集项目：从最小可用的 FastAPI 服务起步，逐步加入 LLM 调用、工具调用闭环、RAG 检索与 Agent 编排。当前进度对应 12 周计划的第 2 周（LLM API + Prompt 工程），已经跑通**手写的单工具调用闭环**。

- 生产形态的基础设施：类型化配置、请求 ID 中间件、健康检查、结构化异常映射
- OpenAI 兼容协议：本地 Ollama 与线上模型共用一套客户端，切 `.env` 即可换后端
- 手写 Tool Calling 循环：计划 → 确认 → 执行 → 观察 → 收尾，不依赖 LangChain / Ollama SDK
- 容器与 CI：多阶段 Docker 镜像、GitHub Actions 自动跑测试并构建镜像

---

## 目录结构

```text
fde-portfolio/
├── app/
│   ├── main.py          # FastAPI 工厂、路由、HTTP 中间件与异常映射（薄路由）
│   ├── config.py        # Pydantic Settings：环境变量与 .env 统一收口
│   ├── agent_loop.py    # 工具调用循环：计划/确认/执行/观察/收尾（业务内核）
│   ├── tools.py         # search_kb、手写 JSON Schema、参数校验模型、分发表
│   └── auth_demo.py     # 认证相关练习（模块一遗留）
├── tests/
│   ├── test_main.py
│   ├── test_agent_loop.py   # mock LLM 的工具循环单测，不需要真实 Ollama
│   └── test_auth_demo.py
├── .github/workflows/ci.yml
├── Dockerfile               # 多阶段构建，运行镜像只装生产依赖
├── docker-compose.yml
├── requirements.txt         # 生产依赖
├── requirements-dev.txt     # 测试依赖（含 requirements.txt）
└── pyproject.toml           # pytest / ruff 配置
```

**分层原则**：`main.py` 只处理 HTTP；工具循环的所有逻辑都在 `agent_loop.py`，可以脱离 FastAPI 单独测试。

---

## 快速开始

### 1. 环境

- Python 3.11+（CI 与 Docker 使用 3.13）
- 本地模型服务：Ollama，已拉取 `qwen3:8b`，默认监听 `http://localhost:11434`
- 不需要安装 `ollama` Python 包：项目走的是 Ollama 提供的 OpenAI 兼容端点

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

### 2. 启动

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8080
```

打开 <http://127.0.0.1:8080/docs> 查看 Swagger 文档；`GET /` 返回服务身份。

> 注意：端口由启动命令的 `--port` 决定，`Settings.port` 目前只被读入、没有被 uvicorn 消费。

### 3. 配置

在项目根目录建 `.env`（相对于**进程工作目录**解析，不是相对于 `config.py`）：

```dotenv
APP_NAME=FDE Portfolio Service
ENVIRONMENT=dev
LOG_LEVEL=INFO
LLM_API_BASE=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=qwen3:8b
LLM_TIMEOUT_SECONDS=30
MAX_TOOL_STEPS=8
```

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `LLM_API_BASE` | `http://localhost:11434/v1` | OpenAI 兼容端点；换 DeepSeek / 通义只改这里 |
| `LLM_MODEL` | `qwen3:8b` | 模型名 |
| `LLM_TIMEOUT_SECONDS` | `30.0` | 单次模型调用超时，防止请求卡死 |
| `MAX_TOOL_STEPS` | `8` | 工具循环最大轮次（1–20） |

---

## 接口一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 服务身份：name / version / environment |
| GET | `/health` | 存活探针 |
| GET | `/ready` | 就绪探针（依赖检查后续扩展） |
| POST | `/v1/echo` | 基础回显 |
| POST | `/v1/wordcount` | 按空白切词计数 |
| POST | `/v1/llm/structured` | 结构化信息抽取，模型输出经 Pydantic 校验 |
| POST | `/v1/llm/tools_call` | 工具调用闭环入口 |

所有响应都带 `x-request-id` 头；请求方可通过同名请求头传入自己的 ID。

### 结构化抽取

```bash
curl -X POST http://127.0.0.1:8080/v1/llm/structured \
  -H "Content-Type: application/json" \
  -d '{"text":"张三在北京，今年30岁"}'
```

返回 `{"name":"张三","city":"北京","age":30}`。模型输出先用 `json.loads` 解析、再用 `PersonInfo` 校验，两类失败都映射为 502，不会冒成 500。

### 工具调用

```bash
curl -X POST http://127.0.0.1:8080/v1/llm/tools_call \
  -H "Content-Type: application/json" \
  -d '{"message":"差旅报销标准是多少","confirm":"y"}'
```

返回结构：

```json
{
  "answer": "差旅报销标准：高铁二等座、经济舱，住宿每晚不超过 500 元。",
  "tool_calls_used": ["search_kb"],
  "hits": [{"id": "faq-01", "text": "差旅报销标准：..."}]
}
```

`confirm` 只有两档，默认 `y`：

- `y`：执行模型请求的工具
- `n`：全部拒绝，回填“用户拒绝执行”让模型换方式回答

> 之前的 `confirm="e"` 与 `tool_overrides` 已删除：单次 HTTP 请求中调用方拿不到本轮生成的 `tool_call_id`，逐条覆盖无法真正使用。若后续要做人在回路审批，应改成两次请求（先返回待审批调用，再带审批结果执行）。

---

## 工具调用闭环是怎么跑的

工具不是“交给模型执行”的。模型只看到工具的 JSON Schema，返回 `tool_calls`（想调什么、传什么参数）；真正执行函数的是我们自己的代码，结果再以 `role="tool"` 消息回填。

```text
用户问题
  → 调模型（tools=[SEARCH_KB_SCHEMA], tool_choice="auto"）
  → 模型返回 message.tool_calls（name + arguments 字符串）
  → _to_raw_calls 转成普通 dict，并追加 assistant 消息回传给模型
  → 确认策略 y/n
  → _execute_call：json.loads → Pydantic 校验 → TOOL_IMPL 分发执行
  → 结果 json.dumps 成字符串，以 role="tool" + tool_call_id 回填
  → 再调模型；没有 tool_calls 时拿 answer 收尾
```

关键文件：

- `app/tools.py`：`DOCS`（3 条假文档）、`search_kb`、`SearchKbArgs`、`TOOL_IMPL`、`SEARCH_KB_SCHEMA`
- `app/agent_loop.py`：上述完整循环，以及请求/响应契约、异常与日志

**手写 Schema vs docstring 自动解析**：OpenAI 兼容客户端只认 dict 形式的 `tools`，所以本项目手写 `SEARCH_KB_SCHEMA`。docstring 保留给开发者阅读；Ollama SDK / LangChain `@tool` / OpenAI Agents SDK `@function_tool` 能从函数签名 + docstring 自动生成 schema，但那是框架语法糖，不是 OpenAI 协议本身，留到 Agent 阶段再上。

当前 `search_kb` 只是写死的假文档 + 关键词子串匹配；第 3–5 周做 RAG 时只替换函数体（Embedding + 向量库 + 重排），循环代码不用改。

---

## 测试与 CI

```bash
python -m pytest -q
```

当前 24 项测试全部通过，覆盖：

- 基础路由与健康检查
- 工具循环：无工具调用、正常调用、未知工具、非法 JSON、参数类型错误、`confirm=n`、步数耗尽
- HTTP 端点冒烟测试

测试里的 LLM 是 mock client，**不需要启动 Ollama**。学习用的独立 demo 脚本请放在项目根目录且不要命名为 `test_*.py`，否则会被 pytest 收集并在 CI 里因缺少模型服务而失败。

CI（`.github/workflows/ci.yml`）在 push 到 main 或 PR 时执行：安装 `requirements-dev.txt` → `pytest -q` → Docker 构建冒烟测试。生产依赖只有 `requirements.txt`，所以学习期用的包不要加进生产依赖。

---

## 容器化

```bash
docker build -t fde-portfolio:dev .
docker compose up --build
```

镜像基于 `python:3.13-slim`，多阶段构建、非 root 用户运行，并对 `/health` 做 HEALTHCHECK。容器默认监听 8000 端口。

---

## 路线图

- [x] FastAPI 基础服务、配置与中间件
- [x] 结构化输出 + Pydantic 出口校验
- [x] 手写 Tool Calling 闭环（schema → 分发 → 回填 → 收尾）
- [ ] W3–5：把 `search_kb` 换成真正的向量检索，加入评测
- [ ] W6–8：用 LangGraph `@tool` / ToolNode 重构循环，接 LangFuse 追踪
- [ ] 多人审批流：两次请求 + 持久化，替代同步 `confirm`

---

## 常见坑

- `role="tool"` 的 `content` **必须是字符串**：`search_kb` 返回 `list[dict]`，回填前要 `json.dumps(..., ensure_ascii=False)`；给接口的 `hits` 则保持 `list[dict]`
- `arguments` 是 JSON 字符串，执行前要 `json.loads`；参数还要经 `SearchKbArgs` 校验，防止模型把 `top_k` 写成 `"三"`
- 回填时 `tool_call_id` 必须对应 assistant 消息里的那次调用
- Python logging 的默认格式只显示第一个参数，`extra` 里的字段不会自动打印；关键值要写进 message
- 源码请使用相对导入（`from .config import ...`）：`app` 是包，平铺项目的写法会报 `ModuleNotFoundError`
