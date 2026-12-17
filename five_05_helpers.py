import json
import logging
from langchain_core.messages import BaseMessage

logger = logging.getLogger("campus_agent")

def latest_user_question(messages: list[BaseMessage]) -> str:
    """取最近一条用户提问，防止质检重写时误取 AI 自己的回答"""
    for msg in reversed(messages):
        if msg.type == "human":
            return str(msg.content)
    return ""


def parse_json_object(text: str | None) -> dict:
    """安全解析大模型返回的 JSON 字符串，防崩溃兜底"""
    try:
        data = json.loads(text or "{}")
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        logger.warning("模型返回内容不是合法 JSON: %s", text)
        return {}