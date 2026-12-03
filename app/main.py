"""FDE portfolio baseline service.

A minimal but production-shaped FastAPI service: typed config, structured
logging, health/readiness endpoints, and a request-id middleware. This is the
foundation that later weeks extend with RAG and Agent capabilities.
"""
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
from openai import AsyncOpenAI, APIError
from openai.types.beta import assistant
from pydantic import BaseModel, Field, ValidationError

from . import __version__
from .config import Settings, get_settings
from .tools import SEARCH_KB_SCHEMA, TOOL_IMPL

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("fde-service")
MAX_STEPS = 8

# ---- 数据契约：定义在模块顶层，一次定义、全程序复用，OpenAPI schema 干净 ----
class WorkCountRequest(BaseModel):
    text: str


class ExtractRequest(BaseModel):
    text: str = Field(min_length=1)


class PersonInfo(BaseModel):
    """出口数据契约：模型输出必须满足这个 schema。"""

    name: str
    city: str
    age: int


class ToolsCallRequest(BaseModel):
    message: str = Field(min_length=1)


class ToolsCallResponse(BaseModel):
    answer: str
    tool_calls_used: list[str]
    hits: list[dict]


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings: Settings = app.state.settings
    logger.info(
        "service_starting",
        extra={"app": settings.app_name, "environment": settings.environment},
    )
    yield
    logger.info("service_stopped")


def confirm_tool_calls(tool_calls: list) -> list | None:
    if not tool_calls:
        return tool_calls

    print("\n" + "  " + "=" * 56)
    print("  [CONFIRM 人工确认中断点] 模型请求执行以下工具：")
    for i, call in enumerate(tool_calls, 1):
        fn = call["function"]
        print(f"    {i}. {fn['name']}({fn['arguments']})")
    print("  " + "-" * 56)
    print("    y = 全部执行   n = 全部拒绝   e = 逐个审阅/改参数   q = 退出")
    print("  " + "=" * 56)

    choice = input("  你的决定 [y/n/e/q，默认 y]: ").strip().lower() or "y"

    if choice == "q":
        print("  用户中止。")
        return None
    if choice == "n":
        for call in tool_calls:
            call["_rejected"] = True  # 打标记，EXECUTE 阶段回填"用户拒绝"
        print("  已拒绝全部工具调用。")
        return tool_calls
    if choice == "e":
        for i, call in enumerate(tool_calls, 1):
            fn = call["function"]
            print(f"\n    第 {i} 个：{fn['name']}({fn['arguments']})")
            sub = input("    y=执行 / n=拒绝 / 直接输入新参数JSON(改后执行) [y]: ").strip().lower() or "y"
            if sub == "n":
                call["_rejected"] = True
            elif sub not in ("y", ""):
                try:
                    new_args = json.loads(sub)
                    fn["arguments"] = json.dumps(new_args, ensure_ascii=False)
                    print(f"    已改为：{fn['arguments']}")
                except json.JSONDecodeError:
                    print("    不是合法 JSON，保持原参数。")
        return tool_calls
    return tool_calls  # y：原样执行

def create_app(
        settings: Settings | None = None,
        llm_client: AsyncOpenAI | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.llm_client = llm_client or AsyncOpenAI(
        base_url=settings.llm_api_base,
        api_key=settings.llm_api_key,
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = (time.perf_counter() - start) * 1000
        response.headers["x-request-id"] = request_id
        logger.info(
            "request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "duration_ms": round(duration_ms, 2),
            },
        )
        return response

    @app.get("/", tags=["meta"])
    async def root() -> dict[str, str]:
        """Service identity — proves the app is alive and which build is running."""
        return {
            "service": settings.app_name,
            "version": __version__,
            "environment": settings.environment,
        }

    @app.get("/health", tags=["meta"])
    async def health() -> dict[str, str]:
        """Liveness probe: process is up. Used by Docker/K8s health checks."""
        return {"status": "ok"}

    @app.get("/ready", tags=["meta"])
    async def ready() -> JSONResponse:
        """Readiness probe: dependencies are available. Extended in later weeks
        with vector-store / LLM connectivity checks."""
        return JSONResponse(content={"status": "ready", "dependencies": {}})

    @app.post("/v1/echo", tags=["baseline"])
    async def echo(payload: dict[str, object]) -> dict[str, object]:
        """Baseline typed endpoint; week 2 replaces dict with Pydantic models
        and wires it to an LLM call."""
        return {"received": payload, "count": len(payload)}

    @app.post("/v1/wordcount", tags=["baseline"])
    async def wordcount(payload: WorkCountRequest) -> dict[str, int]:
        return {"count": len(payload.text.split())}

    @app.post("/v1/llm/structured", tags=["llm"], response_model=PersonInfo)
    async def structured(question: ExtractRequest, request: Request) -> PersonInfo:
        client: AsyncOpenAI = request.app.state.llm_client
        settings: Settings = request.app.state.settings
        messages = [
            {
                "role": "system",
                "content": "你是一个信息抽取助手，只输出 JSON：name/city/age。",
            },
            {"role": "user", "content": question.text},
        ]

        try:
            response = await client.chat.completions.create(
                model=settings.llm_model,
                messages=messages,
                response_format={"type": "json_object"},
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
        except APIError as e:
            logger.exception("LLM 调用失败")
            raise HTTPException(status_code=502, detail="模型服务暂不可用") from e

        content = response.choices[0].message.content if response.choices else None
        if not content:
            raise HTTPException(status_code=502, detail="模型未返回有效内容")

        # 出口收口：JSON 解析 + Pydantic 校验，两类失败分别转 502，
        # 不让 ResponseValidationError 冒成 500。
        try:
            data = json.loads(content)
        except json.JSONDecodeError as e:
            logger.warning("LLM 输出不是合法 JSON: %s", e)
            raise HTTPException(status_code=502, detail="模型输出格式错误") from e

        try:
            return PersonInfo.model_validate(data)
        except ValidationError as e:
            logger.warning("LLM 输出字段不符合约定: %s", e)
            raise HTTPException(status_code=502, detail="模型输出字段不符合约定") from e

    @app.post("/v1/llm/tools_call", tags=["llm"])
    async def tools_call(question: ToolsCallRequest, request: Request) -> ToolsCallResponse:
        client: AsyncOpenAI = request.app.state.llm_client
        settings: Settings = request.app.state.settings
        messages = [
            {
                "role": "system",
                "content": (
                    "你是企业内部知识助手。涉及差旅报销、年假、VPN 等公司内部政策的问题，"
                    "必须先调用 search_kb 检索知识库，并只依据检索到的片段作答；"
                    "检索不到就明确说'知识库中未找到相关信息'，不要编造。"
                    "通用常识或闲聊直接回答，不必调用工具。"
                ),
            },
            {"role": "user", "content": question.message},
        ]

        tool_used = []
        rag_hits = []
        ## 从1循环到8，可是下标是从1到8，不是从0~7
        for step in range(1, MAX_STEPS + 1):
            print(f"  --- 第 {step} 轮 · [PLAN 模型规划] ---")
            try:
                response = await client.chat.completions.create(
                    model=settings.llm_model,
                    messages=messages,
                    tools=[SEARCH_KB_SCHEMA],
                    ## tool_choice 三档："auto"（模型自己决定，当前）、"none"（禁用工具，纯文本作答）、"required"（必须至少调一个）
                    tool_choice="auto",
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
            except APIError as e:
                logger.exception("LLM 调用失败")
                raise HTTPException(status_code=502, detail="模型服务暂不可用") from e

            msg = response.choices[0].message if response.choices else None
            if not msg:
                raise HTTPException(status_code=502, detail="模型返回的choice为空")

            # 把 assistant 消息转成普通 dict，方便在中断点编辑参数
            assistant_msg = {
                "role": "assistant",
                "content": msg.content,
            }

            raw_calls = []
            if msg.tool_calls:
                for call in msg.tool_calls:
                    raw_calls.append(
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.function.name,
                                "arguments": call.function.arguments or "{}"
                            },
                        }
                    )
                assistant_msg["tool_calls"] = raw_calls

            ## 整个回给模型的消息体重增加工具调用的信息和参数
            messages.append(assistant_msg)

            if not raw_calls:
                print(f"\n  [ANSWER 最终答案]\n")
                print(msg.content or "(空)")
                return ToolsCallResponse(
                    answer=msg.content or "",
                    tool_calls_used=tool_used,
                    hits=rag_hits,
                )

            # ---------- 状态：CONFIRM 人工确认中断点 ----------
            decided = confirm_tool_calls(raw_calls)
            if decided is None:
                return ToolsCallResponse(
                    answer="用户中止",
                    tool_calls_used=tool_used,
                    hits=rag_hits,
                )

            # ---------- 状态：EXECUTE + OBSERVE ----------
            print(f"  --- 第 {step} 轮 · [EXECUTE 执行 / OBSERVE 回填] ---")
            for call in decided:
                if call.get("_rejected"):
                    result = "用户拒绝执行该工具调用。请根据已有信息回答，或换一种方式检索。"
                    print(f"      [已拒绝] {call['function']['name']}")
                else:
                    name = call["function"]["name"]
                    args = json.loads(call["function"]["arguments"] or "{}")
                    print(f"      [模型决策] {name} {args}")
                    tool_used.append(name)
                    result = TOOL_IMPL[name](**args)
                    rag_hits.extend(result)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content":json.dumps(result, ensure_ascii=False),
                    }
                )

        print(f"\n达到最大步数 {MAX_STEPS}，强制停止。")
        return ToolsCallResponse(
            answer="",
            tool_calls_used=tool_used,
            hits=rag_hits,
        )

    return app


app = create_app()
