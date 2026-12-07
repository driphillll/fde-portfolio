"""工具调用循环（不依赖框架，走 OpenAI 兼容协议）。

这个文件是从 main.py 抽出来的“业务内核”，对应你之前在路由里手写的过程：
    计划（调模型）→ 确认（y/n）→ 执行（调 search_kb）→ 观察（回填 role=tool）→ 收尾（拿答案）

为什么要单独放一个文件：
1. main.py 只做 HTTP 的事：收请求、调本文件的 run_tools_call、映射异常；
2. 循环逻辑可以脱离 FastAPI 单测（tests/test_agent_loop.py 里用假 client 测）；
3. 将来换 Ollama 原生 SDK 或 LangGraph 时，只改这一层，路由不动。

一个最重要的概念（贯穿全文）：
    工具不是“交给模型执行”的。我们只把工具的 JSON Schema 告诉模型；
    模型返回 tool_calls（想调什么、传什么参数）；
    真正执行函数的是下面 _execute_call 里的我们自己的代码；
    执行结果以 role="tool" 消息回填，模型才能基于结果给出最终答案。
"""
import asyncio
import json
import logging
from typing import Literal

from openai import AsyncOpenAI
from pydantic import BaseModel, Field, ValidationError

# 配置与工具定义都从同包内导入（app 是包，所以必须用相对导入）
from .config import Settings
from .tools import SEARCH_KB_SCHEMA, TOOL_ARGS, TOOL_IMPL

logger = logging.getLogger("fde-service")
# 日志格式在 main.py 里是 "%(asctime)s %(levelname)s [%(name)s] %(message)s"，
# 它只打印第一个参数（message），不会自动显示 extra 里的字段。
# 所以用 "事件名 key=%s" 的形式把关键值写进 message，extra 仍保留给未来的结构化日志处理器。

# 系统提示词只负责告诉模型“什么时候该调用工具、该怎么回答”。
# 注意这里不要求模型输出 JSON：answer 是最后一轮的自然语言，
# tool_calls_used / hits 是 HTTP 出口由我们代码组装的，模型不参与（别混两层）。
SYSTEM_PROMPT = (
    "你是企业内部知识助手。涉及差旅报销、年假、VPN 等公司内部政策的问题，"
    "必须先调用 search_kb 检索知识库，并只依据检索到的片段作答；"
    "检索不到就明确说'知识库中未找到相关信息'，不要编造。"
    "通用常识或闲聊直接回答，不必调用工具。"
)


class ToolCallError(Exception):
    """领域异常：业务层只管抛出，HTTP 层负责转成 502。

    这样 agent_loop.py 不 import FastAPI，能单独测试、也方便换框架。
    detail 是对调用方可见的原因，status_code 是默认的 HTTP 状态码。
    """

    def __init__(self, detail: str, status_code: int = 502):
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


class ToolsCallRequest(BaseModel):
    """HTTP 入口的入参契约（FastAPI 自动从 JSON body 解析并校验）。"""

    message: str = Field(min_length=1, description="用户问题")
    confirm: Literal["y", "n"] = Field(
        default="y",
        description="工具调用确认策略：y=全部执行（默认）；n=全部拒绝",
    )
    # 之前删掉的 confirm="e" / tool_overrides 不再出现：
    # 单次 HTTP 请求里调用方拿不到本轮生成的 tool_call_id，逐条覆盖没法真正使用。


class ToolsCallResponse(BaseModel):
    """HTTP 出口的返回契约。

    三个字段的分工：
    - answer：模型最后一轮生成的自然语言答案；
    - tool_calls_used：我们代码在循环里记下的工具名（模型不输出这个）；
    - hits：search_kb 返回的文档片段（模型也不知道这个）。
    """

    answer: str
    tool_calls_used: list[str]
    hits: list[dict]


def apply_confirm_decision(tool_calls: list, choice: Literal["y", "n"]) -> list:
    """把确认策略应用到模型返回的 tool_calls 上。

    这是一个纯函数：不调用 input()、不阻塞 async 事件循环（以前 CLI Agent 那套不能搬进 HTTP 接口）。
    - y：什么都不做，原样执行；
    - n：给每条调用打 "_rejected" 标记，执行阶段会回填一句“用户拒绝”给模型，
         让模型知道工具没跑、只能基于已有信息回答或换方式检索。
    """
    if choice == "n":
        for call in tool_calls:
            call["_rejected"] = True

    logger.info(
        "tool_confirm_applied choice=%s calls=%s",
        choice,
        len(tool_calls),
        extra={"choice": choice, "calls": len(tool_calls)},
    )
    return tool_calls


async def _ask_model(
    client: AsyncOpenAI,
    settings: Settings,
    messages: list[dict],
    *,
    tool_choice: Literal["auto", "none"] = "auto",
):
    """向模型发一次请求，统一处理超时和异常。

    几个关键点：
    - messages 每轮都把之前的 assistant / tool 消息带上，模型才能看到自己发起过哪些调用及结果；
    - tools=[SEARCH_KB_SCHEMA] 是手写 schema 的 dict（OpenAI 兼容协议只认 dict，不解析 docstring）；
    - tool_choice="auto" 让模型自己决定是否调用工具；步数耗尽时改用 "none" 强制只输出文本；
    - asyncio.wait_for 给每次调用设预算，防止本地小模型卡死整个请求；
    - extra_body 里的 enable_thinking=False 是关掉 qwen3 的思考模式，不是隐藏输出；
    - 超时和各种 SDK 异常都转成 ToolCallError，由 main.py 统一映射成 HTTP 502。
    """
    try:
        return await asyncio.wait_for(
            client.chat.completions.create(
                model=settings.llm_model,
                messages=messages,
                tools=[SEARCH_KB_SCHEMA],
                tool_choice=tool_choice,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            ),
            timeout=settings.llm_timeout_seconds,
        )
    except asyncio.TimeoutError as e:
        raise ToolCallError("模型调用超时") from e
    except Exception as e:
        # 不在这里依赖具体 SDK 异常类型，方便测试替身与不同厂商兼容
        logger.exception("model_call_failed")
        raise ToolCallError("模型服务暂不可用") from e


def _to_raw_calls(msg) -> list[dict]:
    """把 SDK 返回的 tool_calls 对象转成普通 dict。

    为什么要转：
    - SDK 对象不能直接塞回 messages 里再发给模型，要用纯 dict 重建结构；
    - 注意 arguments 在 OpenAI 协议里是 JSON 字符串（不是 dict），这里统一兜底成 "{}"；
    - id 就是 tool_call_id，回填工具结果时靠它和这一次调用对上号。
    """
    raw = []
    for call in getattr(msg, "tool_calls", None) or []:
        function = getattr(call, "function", None)
        if function is None:
            continue
        raw.append(
            {
                "id": getattr(call, "id", ""),
                "type": "function",
                "function": {
                    "name": getattr(function, "name", ""),
                    "arguments": getattr(function, "arguments", None) or "{}",
                },
            }
        )
    return raw


def _execute_call(call: dict, tool_used: list[str], rag_hits: list[dict]) -> str:
    """执行一条工具调用，返回“要回填给模型的字符串结果”。

    完整链路（今天手写循环的核心）：
    1. 被拒绝 → 不执行，直接返回一句说明，让模型换个方式回答；
    2. 模型给的 arguments 是 JSON 字符串 → json.loads 解成 dict；
    3. 按名字查白名单：TOOL_ARGS 负责参数校验、TOOL_IMPL 负责真正执行；
       查不到说明模型幻觉出未定义的工具名，回填错误而不是抛 KeyError；
    4. Pydantic 按 SearchKbArgs 校验参数（query 非空、top_k 1–10），
       防止模型把 top_k 写成 "三" 之类的脏值进函数；
    5. 执行成功：**validated.model_dump() 把 dict 解成关键字参数**调用 search_kb；
    6. 结果有两个去处：hits 收集给接口调用方看（list[dict]），
       同时 json.dumps 成字符串塞进 role="tool" 消息的 content（协议要求必须是字符串）。
    """
    name = call["function"]["name"]

    if call.get("_rejected"):
        logger.info("tool_rejected tool=%s", name, extra={"tool": name})
        return "用户拒绝执行该工具调用。请根据已有信息回答，或换一种方式检索。"

    try:
        args = json.loads(call["function"]["arguments"] or "{}")
    except json.JSONDecodeError as e:
        logger.warning(
            "tool_args_invalid tool=%s error=%s", name, e, extra={"tool": name, "error": str(e)}
        )
        return f"工具参数解析失败：{e}"

    arg_model = TOOL_ARGS.get(name)
    func = TOOL_IMPL.get(name)
    if arg_model is None or func is None:
        logger.warning("tool_unknown tool=%s", name, extra={"tool": name})
        return f"未知工具：{name}"

    try:
        validated = arg_model.model_validate(args)
    except ValidationError as e:
        logger.warning(
            "tool_args_schema_invalid tool=%s error=%s",
            name,
            e,
            extra={"tool": name, "error": str(e)},
        )
        return f"工具参数不符合约定：{e}"

    try:
        tool_used.append(name)
        raw_result = func(**validated.model_dump())
    except Exception as e:
        logger.exception("tool_failed tool=%s", name, extra={"tool": name})
        return f"工具执行失败：{e}"

    # raw_result 是工具函数的返回值（search_kb 返回 list[dict]）。
    # isinstance(raw_result, list) 判断它是不是 list（或 list 的子类）：是→摊平，否→包装。
    if isinstance(raw_result, list):
        # extend 是「把 raw_result 里的每个元素逐个追加进来」，追加的是元素而非整个列表；
        # 想要「把整个 list 当成一个元素追加」得用 append，那会得到 [[d1,d2,d3]] 这种嵌套结构。
        # 这里必须摊平成一层的 list[dict]，因为接口契约 hits: list[dict]，
        # hits[0] 要直接是一条文档片段（如 {'id':'faq-01', ...}），不能是另一个列表。
        rag_hits.extend(raw_result)
    else:
        # 非 list 的返回值（str / int / 单个 dict 等）不能直接塞进 hits，
        # 先包一层 {"tool": 工具名, "result": 值} 再 append，同样保住 list[dict] 形状。
        rag_hits.append({"tool": name, "result": raw_result})
    # 同一份结果有两个去处：上面给接口调用方看（hits），这里给模型看——
    # tool 消息的 content 必须是字符串，ensure_ascii=False 保留中文原文不转义。
    return json.dumps(raw_result, ensure_ascii=False)


async def run_tools_call(
    client: AsyncOpenAI,
    settings: Settings,
    question: ToolsCallRequest,
) -> ToolsCallResponse:
    """主循环：计划 → 确认 → 执行 → 观察，直到模型不再请求工具。

    这个函数完全不碰 HTTP：入参是 Pydantic 模型，出参也是 Pydantic 模型，
    异常用 ToolCallError 抛出。所以可以脱离 FastAPI 直接用假 client 单测。
    """
    # 每一轮都把完整 messages 发给模型；它不知道执行结果，只能靠我们回填的 tool 消息看到。
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question.message},
    ]
    tool_used: list[str] = []   # 给接口返回的“调用了哪些工具”
    rag_hits: list[dict] = []   # 给接口返回的“检索到了哪些片段”

    # 注意 step 是轮次计数（1,2,...），不是列表下标；上限来自 .env 的 max_tool_steps
    for step in range(1, settings.max_tool_steps + 1):
        # ---------- 状态：PLAN 让模型决定调不调工具 ----------
        logger.info(
            "第 %s 轮 · plan 模型规划", step, extra={"step": step, "phase": "plan"}
        )
        response = await _ask_model(client, settings, messages)
        msg = response.choices[0].message if response.choices else None
        if msg is None:
            raise ToolCallError("模型返回的 choice 为空")

        raw_calls = _to_raw_calls(msg)
        # 先把模型的 assistant 消息追加进去（带 tool_calls），下一次请求要原样回给模型，
        # 否则它不记得自己发起过哪些调用，后面回填的 tool 消息会对不上。
        messages.append(
            {
                "role": "assistant",
                "content": getattr(msg, "content", None) or "",
                # 这句 = 有条件地往 assistant 消息里加 tool_calls 键。拆两层看：
                # ① 内层 (A if 条件 else B) 是三目表达式：条件为真取 A，为假取 B。
                #    - raw_calls 非空（命中 if）→ 取 {"tool_calls": raw_calls}
                #    - raw_calls 为空（走 else）→ 取 {}
                #    注意：两支的结果都是「一个字典」，只是有的带键、有的是空的。
                # ② 外层 ** 是字典解包：把字典的键值对摊平到当前这层大括号里，
                #    而不是把整个字典当成一个值塞进去。
                #    - 解包 {"tool_calls": raw_calls} → 相当于直接写 "tool_calls": raw_calls
                #    - 解包 {} → 什么都不加
                # 为什么不建议写死 "tool_calls": raw_calls？因为 raw_calls 为 [] 时
                # 会留下空键 tool_calls: []，而 OpenAI 协议里只有真发起调用时才该有该字段。
                #
                # 例1  raw_calls = [{"id": "call_1", ...}]
                #      内层取 {"tool_calls": [...]}, 解包后 →
                #      {"role": "assistant", "content": "...", "tool_calls": [...]}
                # 例2  raw_calls = []
                #      内层取 {}, 解包后 →
                #      {"role": "assistant", "content": "..."}   （没有 tool_calls 键）
                **({"tool_calls": raw_calls} if raw_calls else {}),
            }
        )

        # ---------- 状态：ANSWER 模型不再请求工具 → 循环结束 ----------
        if not raw_calls:
            logger.info(
                "第 %s 轮 · 拿到最终答案 tools=%s",
                step,
                tool_used,
                extra={"step": step, "tools": tool_used},
            )
            return ToolsCallResponse(
                answer=getattr(msg, "content", None) or "",
                tool_calls_used=tool_used,
                hits=rag_hits,
            )

        # ---------- 状态：CONFIRM 由请求参数决定，不用 input() ----------
        decided = apply_confirm_decision(raw_calls, question.confirm)

        # ---------- 状态：EXECUTE + OBSERVE ----------
        logger.info(
            "第 %s 轮 · execute 执行/回填", step, extra={"step": step, "phase": "execute"}
        )
        for call in decided:
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],  # 必须对应上面 assistant 消息里的那次调用
                    "content": _execute_call(call, tool_used, rag_hits),
                }
            )
        # 回到循环顶部再调一次模型，它这次能看到工具结果，给出答案或继续请求下一个工具。

    # 步数耗尽（模型一直要调工具）：最后一轮禁用工具再问一次，尽量给个可读答案
    logger.warning(
        "达到最大步数 max_steps=%s",
        settings.max_tool_steps,
        extra={"max_steps": settings.max_tool_steps},
    )
    try:
        final = await _ask_model(client, settings, messages, tool_choice="none")
        answer = (
            final.choices[0].message.content or ""
            if final.choices and getattr(final.choices[0].message, "content", None)
            else ""
        )
    except ToolCallError:
        logger.exception("final_answer_failed")
        answer = ""

    return ToolsCallResponse(
        answer=answer or "达到最大工具调用步数，未能生成最终答案。",
        tool_calls_used=tool_used,
        hits=rag_hits,
    )
