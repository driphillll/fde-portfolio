"""FDE portfolio baseline service.

A minimal but production-shaped FastAPI service: typed config, structured
logging, health/readiness endpoints, and a request-id middleware. This is the
foundation that later weeks extend with RAG and Agent capabilities.
"""
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
from openai import OpenAI, AsyncOpenAI, APIError
from pydantic import BaseModel, Field

from . import __version__
from .config import Settings, get_settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("fde-service")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings: Settings = app.state.settings
    logger.info(
        "service_starting",
        extra={"app": settings.app_name, "environment": settings.environment},
    )
    yield
    logger.info("service_stopped")


# def create_app(settings: Settings | None = None) -> FastAPI:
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

    class workCountRequest(BaseModel):
        text: str

    @app.post("/v1/wordcount", tags=["baseline"])
    async def wordcount(payload: workCountRequest) -> dict[str, int]:
        return {"count": len(payload.text.split())}

    class ExtractRequest(BaseModel):  # 别再借 workCountRequest，语义不对
        text: str = Field(min_length=1)

    class PersonInfo(BaseModel):  # 出口数据契约
        name: str
        city: str
        age: int

    @app.post("/v1/llm/structured", tags=["llm"], response_model=PersonInfo)
    async def structured(question: ExtractRequest, request: Request) -> PersonInfo:
        if not question.text:
            raise HTTPException(status_code=422, detail="No text")

        client: AsyncOpenAI = request.app.state.llm.client
        settings: Settings = request.app.state.settings
        system_prompt = """你是一个信息抽取助手，只输出 JSON：name/city/age。"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question.text},
        ]

        print("  --- 第 1 轮 / 共 1 轮 · [PLAN 模型规划] ---")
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

        msg = response.choices[0].message

        assistant_msg = {
            "role": "assistant",
            "content": msg.content,
        }

        messages.append(assistant_msg)

        result = {}
        try:
            result = json.loads(msg.content)
        except json.JSONDecodeError as e:
            ## 此处应该写入log，可是这个是测试项目，所以暂时print,不加日志类了
            print(f"JSON解析异常，错误信息:{e}")
        return result

    return app


app = create_app()
