"""Baseline tests demonstrating pytest + FastAPI TestClient.

Run: pytest -q
Note: no network / no Docker needed — this validates the app wiring.
"""

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

# _env_file=None 隔离本地 .env：测试不依赖开发者机器上的配置。
# 显式写死测试关心的字段（app_name/environment），断言与注入值一致。
client = TestClient(
    create_app(Settings(_env_file=None, app_name="Test Service", environment="test"))
)


def test_root():
    res = client.get("/")
    assert res.status_code == 200
    body = res.json()
    assert body["service"] == "Test Service"
    assert body["environment"] == "test"
    assert "version" in body


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_ready():
    res = client.get("/ready")
    assert res.status_code == 200
    assert res.json()["status"] == "ready"


def test_echo():
    payload = {"message": "hello", "n": 1}
    res = client.post("/v1/echo", json=payload)
    assert res.status_code == 200
    assert res.json()["received"] == payload
    assert res.json()["count"] == 2


def test_request_id_header():
    res = client.get("/health", headers={"x-request-id": "test-123"})
    assert res.headers["x-request-id"] == "test-123"


def test_unknown_route():
    assert client.get("/does-not-exist").status_code == 404

def test_wordcount():
    res = client.post("/v1/wordcount", json={"text": "I'm your daddy!"})
    assert res.status_code == 200
    assert res.json()["count"] == 3


# ---- /v1/llm/structured：用 fake client 验证，不连真实模型 ----
from types import SimpleNamespace

from openai import AsyncOpenAI

from app.main import create_app


class FakeCompletions:
    """最小化的 chat.completions.create 替身：返回预置的 message.content。"""

    def __init__(self, content: str | None):
        self.content = content

    async def create(self, **kwargs):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))]
        )


def fake_llm_client(content: str | None) -> AsyncOpenAI:
    fake = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions(content)))
    return fake  # 鸭子类型：structured 只用到 .chat.completions.create


def structured_client(content: str | None):
    return TestClient(
        create_app(
            Settings(_env_file=None, app_name="Test Service", environment="test"),
            llm_client=fake_llm_client(content),
        )
    )


def test_structured_ok():
    res = structured_client('{"name": "张三", "city": "上海", "age": 30}').post(
        "/v1/llm/structured", json={"text": "张三住在上海，30岁"}
    )
    assert res.status_code == 200
    assert res.json() == {"name": "张三", "city": "上海", "age": 30}


def test_structured_empty_text_422():
    # min_length=1 在入参校验阶段就拦掉，不会进到 handler
    res = structured_client("{}").post("/v1/llm/structured", json={"text": ""})
    assert res.status_code == 422


def test_structured_bad_json_502():
    res = structured_client("模型返回了一段不是 JSON 的文本").post(
        "/v1/llm/structured", json={"text": "任意输入"}
    )
    assert res.status_code == 502
    assert res.json()["detail"] == "模型输出格式错误"


def test_structured_schema_mismatch_502():
    # JSON 合法但缺 age：出口契约校验失败
    res = structured_client('{"name": "张三", "city": "上海"}').post(
        "/v1/llm/structured", json={"text": "任意输入"}
    )
    assert res.status_code == 502
    assert res.json()["detail"] == "模型输出字段不符合约定"