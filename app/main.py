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
from pydantic import BaseModel, Field, ValidationError

from . import __version__
from .agent_loop import (
    ToolCallError,
    ToolsCallRequest,
    ToolsCallResponse,
    run_tools_call,
)
from .config import Settings, get_settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("fde-service")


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


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings: Settings = app.state.settings
    logger.info(
        "service_starting",
        extra={"app": settings.app_name, "environment": settings.environment},
    )
    yield
    logger.info("service_stopped")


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

    @app.post("/v1/llm/tools_call", tags=["llm"], response_model=ToolsCallResponse)
    async def tools_call(question: ToolsCallRequest, request: Request) -> ToolsCallResponse:
        """薄路由：把 HTTP 请求交给工具循环，异常统一映射为 HTTP 状态码。"""
        client: AsyncOpenAI = request.app.state.llm_client
        settings: Settings = request.app.state.settings
        try:
            return await run_tools_call(
                client,
                settings,
                question,
            )
        except ToolCallError as e:
            raise HTTPException(status_code=e.status_code, detail=e.detail) from e

    return app


app = create_app()
