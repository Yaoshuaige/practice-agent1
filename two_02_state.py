from typing import Annotated, TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

class DataCenter(TypedDict):
    # 1. 核心底单
    messages: Annotated[list[BaseMessage], add_messages]
    route: str          # "direct" | "rag" | "tool"
    answer: str         # 回答成品/草稿

    # 2. 查库与计算物料
    query_text: str     # 改写后的检索词
    docx: str           # 检索出的正文
    tool_result: str    # 工具计算结果

    # 3. 质检回路
    check: bool | None  # 质检合格标志
    feedback: str       # 整改批注
    retry_count: int    # 质检重试计数器