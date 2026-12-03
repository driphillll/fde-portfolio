from pydantic import BaseModel, Field


DOCS = [
    {"id": "faq-01", "text": "差旅报销标准：高铁二等座、经济舱，住宿每晚不超过 500 元"},
    {"id": "faq-02", "text": "年假规则：入职满一年 5 天，满五年 10 天"},
    {"id": "faq-03", "text": "内网访问需申请 VPN，审批人为部门主管"},
]

def search_kb(query: str, top_k: int = 3) -> list[dict]:
    """在本地知识库中检索与用户问题相关的文档片段

    Args:
        query: 用户提出的中文问题或者关键字
        top_k: 返回的最相关的片段数量，默认：3
    """
    # 把用户问题按空格切成关键词列表，例如 "差旅 报销" -> ["差旅", "报销"]
    keywords = query.split()

    # 列表推导式：等价于下面这个 for 循环
    #   hits = []
    #   for d in DOCS:                       # 遍历每一条假文档（dict）
    #       if any(k in d["text"] for k in keywords):   # 只要有任意一个关键词出现在文档文本里
    #           hits.append(d)               # 就把这条文档收进结果
    # 拆开看三层：
    #   1) for d in DOCS  -> 依次取出 faq-01 / faq-02 / faq-03
    #   2) k in d["text"] -> 子串判断："报销" in "差旅报销标准..." 为 True
    #   3) any(...)       -> 对 keywords 逐个判断，只要有一个 True 就返回 True
    #      （any 里面那层 for 是生成器表达式，边算边给 any，不会先建列表）
    # 注意：这里是"任意一个关键词命中"就算命中，不是全部命中；
    #       也不是向量相似度，只是最粗暴的子串匹配，W3-5 再换成真检索。
    hits = [d for d in DOCS if any(k in d["text"] for k in keywords)]

    # 切片：只取前 top_k 条。hits[:3] 表示从下标 0 取到下标 2（不含 3）；
    # 不足 3 条时返回已有的全部，不会报错。等价于 C++/Go 里的取前 N 个元素。
    return hits[:top_k]

class SearchKbArgs(BaseModel):
    """执行前校验模型给出的参数，防止幻觉参数直接进函数。"""

    query: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=10)


TOOL_IMPL = {"search_kb": search_kb}
TOOL_ARGS = {"search_kb": SearchKbArgs}

SEARCH_KB_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_kb",
        "description": "在本地知识库中检索与用户问题相关的文档片段",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "用户提出的中文问题或者关键字"},
                "top_k": {"type": "integer", "description": "返回的最相关的片段数量", "default": 3}
            },
            "required": ["query"]
        }
    }
}