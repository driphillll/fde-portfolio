"""Tool-calling loop tests — no network, no real Ollama.

Run: pytest -q
"""
import asyncio
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.agent_loop import ToolsCallRequest, run_tools_call
from app.config import Settings
from app.main import create_app


def _message_response(content: str | None, tool_calls=None):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _tool_call(name: str, arguments: str, call_id: str = "call_1"):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


class FakeCompletions:
    """按脚本返回预置响应，并记录每次请求参数。"""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.responses:
            return self.responses.pop(0)
        return _message_response("(脚本已耗尽)")


def fake_client(responses):
    return SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions(responses)))


def settings(**overrides) -> Settings:
    return Settings(_env_file=None, app_name="Test Service", environment="test", **overrides)


def run(fake, cfg, **request):
    return asyncio.run(
        run_tools_call(fake, cfg, ToolsCallRequest(message="差旅报销标准是多少", **request))
    )


def test_no_tool_calls_returns_answer_directly():
    fake = fake_client([_message_response("通用常识可以直接回答")])
    res = run(fake, settings())
    assert res.answer == "通用常识可以直接回答"
    assert res.tool_calls_used == []
    assert res.hits == []
    assert len(fake.chat.completions.calls) == 1


def test_tool_call_then_final_answer():
    fake = fake_client(
        [
            _message_response(None, [_tool_call("search_kb", '{"query":"差旅"}', "c1")]),
            _message_response("高铁二等座、经济舱"),
        ]
    )
    res = run(fake, settings())
    assert res.answer == "高铁二等座、经济舱"
    assert res.tool_calls_used == ["search_kb"]
    assert res.hits[0]["id"] == "faq-01"
    assert len(fake.chat.completions.calls) == 2


def test_unknown_tool_is_reported_not_raised():
    fake = fake_client(
        [
            _message_response(None, [_tool_call("delete_all", "{}", "c1")]),
            _message_response("已按已有信息回答"),
        ]
    )
    res = run(fake, settings())
    second_messages = fake.chat.completions.calls[1]["messages"]
    assert any("未知工具" in m.get("content", "") for m in second_messages if m["role"] == "tool")
    assert res.tool_calls_used == []


def test_invalid_json_arguments_are_reported():
    fake = fake_client(
        [
            _message_response(None, [_tool_call("search_kb", "not json", "c1")]),
            _message_response("已按已有信息回答"),
        ]
    )
    run(fake, settings())
    second_messages = fake.chat.completions.calls[1]["messages"]
    assert any("参数解析失败" in m.get("content", "") for m in second_messages if m["role"] == "tool")


def test_schema_validation_rejects_wrong_type():
    fake = fake_client(
        [
            _message_response(None, [_tool_call("search_kb", '{"query":"差旅","top_k":"三"}', "c1")]),
            _message_response("已按已有信息回答"),
        ]
    )
    res = run(fake, settings())
    second_messages = fake.chat.completions.calls[1]["messages"]
    assert any(
        "参数不符合约定" in m.get("content", "")
        for m in second_messages
        if m["role"] == "tool"
    )
    assert res.tool_calls_used == []


def test_confirm_n_rejects_all_calls():
    fake = fake_client(
        [
            _message_response(None, [_tool_call("search_kb", '{"query":"差旅"}', "c1")]),
            _message_response("已按已有信息回答"),
        ]
    )
    res = run(fake, settings(), confirm="n")
    second_messages = fake.chat.completions.calls[1]["messages"]
    assert any("用户拒绝" in m.get("content", "") for m in second_messages if m["role"] == "tool")
    assert res.tool_calls_used == []


def test_max_steps_forces_final_answer_without_tools():
    fake = fake_client(
        [
            _message_response(None, [_tool_call("search_kb", '{"query":"差旅"}', "c1")]),
            _message_response("强制收尾答案"),
        ]
    )
    res = run(fake, settings(max_tool_steps=1))
    assert res.answer == "强制收尾答案"
    assert fake.chat.completions.calls[1]["tool_choice"] == "none"


def test_endpoint_uses_thin_route():
    fake = fake_client([_message_response("ok")])
    client = TestClient(create_app(settings(), llm_client=fake))
    res = client.post("/v1/llm/tools_call", json={"message": "你好"})
    assert res.status_code == 200
    assert res.json() == {"answer": "ok", "tool_calls_used": [], "hits": []}


def test_endpoint_rejects_confirm_e():
    fake = fake_client([_message_response("ok")])
    client = TestClient(create_app(settings(), llm_client=fake))
    res = client.post("/v1/llm/tools_call", json={"message": "你好", "confirm": "e"})
    assert res.status_code == 422
