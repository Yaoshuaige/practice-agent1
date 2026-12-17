"""
07_routers.py
条件路由判断逻辑
"""
import importlib.util
from pathlib import Path

from langgraph.graph import END


def _load_module(module_name: str, file_name: str):
    module_path = Path(__file__).with_name(file_name)
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载模块: {file_name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


config_module = _load_module("study_config", "one_01_config.py")
state_module = _load_module("study_state", "two_02_state.py")

MAX_RETRIES = config_module.MAX_RETRIES
DataCenter = state_module.DataCenter


def route_after_check_input(state: DataCenter) -> str:
    """意图分流路由"""
    route = state.get("route")
    if route == "rag":
        return "rewrite_query"
    if route == "tool":
        return "call_tool"
    return "generate_answer"


def route_after_generate(state: DataCenter) -> str:
    """生成后路由：RAG 路线进质检，其余直接出厂"""
    return "check_answer" if state.get("route") == "rag" else END


def route_after_check(state: DataCenter) -> str:
    """质检结果路由：合格出厂，超限兜底，否则打回重写"""
    if state.get("check"):
        return END
    if state.get("retry_count", 0) >= MAX_RETRIES:
        return "fallback_answer"
    return "generate_answer"