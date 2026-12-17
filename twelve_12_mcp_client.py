"""
twelve_12_mcp_client.py
第 12 课：MCP（Model Context Protocol）跨进程客户端适配器
核心职责：
1. 使用当前虚拟环境的 Python 解释器（sys.executable）与绝对路径拉起 MCP 服务端进程（stdio 传输层）；
2. 动态握手（initialize -> list_tools），自动将 MCP JSON Schema 转换为 OpenAI Function Calling 标准格式；
3. 同时提供异步非阻塞调用（call_mcp_async / get_mcp_tools_async）与兼容已运行事件循环的同步桥接函数。
"""

import asyncio
import concurrent.futures
import json
import sys
from typing import Any
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from one_01_config import BASE_DIR, MODEL_NAME, llm_client

# 锁定服务端脚本的绝对路径与当前虚拟环境解释器，确保在任意工作目录或 Docker 容器中均能可靠拉起子进程
MCP_SERVER_SCRIPT = str(BASE_DIR / "eleven_11_mcp_server.py")


def _build_server_params() -> StdioServerParameters:
    """构造标准 stdio MCP 服务端启动参数"""
    return StdioServerParameters(
        command=sys.executable,
        args=[MCP_SERVER_SCRIPT],
    )


def _extract_tool_schema(mcp_tool: Any) -> dict[str, Any]:
    """兼容 MCP SDK v1 (inputSchema) 与 v2 (input_schema) 的属性命名差异"""
    schema = getattr(mcp_tool, "input_schema", None) or getattr(mcp_tool, "inputSchema", None)
    if isinstance(schema, dict):
        return schema
    return {"type": "object", "properties": {}}


def _to_openai_tool(mcp_tool: Any) -> dict[str, Any]:
    """将单个 MCP 工具元数据转换为大模型识别的 OpenAI Function Calling 格式"""
    return {
        "type": "function",
        "function": {
            "name": mcp_tool.name,
            "description": mcp_tool.description or "",
            "parameters": _extract_tool_schema(mcp_tool),
        },
    }


async def get_mcp_tools_async() -> list[dict[str, Any]]:
    """异步拉取 MCP 服务端注册的全部工具说明书"""
    params = _build_server_params()
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            res = await session.list_tools()
            return [_to_openai_tool(t) for t in res.tools]


async def call_mcp_async(tool_name: str, args: dict[str, Any]) -> str:
    """供异步智能体工位无阻塞调用 MCP 远程进程工具"""
    params = _build_server_params()
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            res = await session.call_tool(tool_name, args)
            if not res.content:
                return ""
            first_block = res.content[0]
            return str(getattr(first_block, "text", first_block))


def _run_coro_safely(coro: Any) -> Any:
    """
    安全同步桥接器：
    - 若当前主线程尚未启动事件循环（普通脚本顶层调用），直接走 asyncio.run()；
    - 若当前已处于事件循环内（例如 Uvicorn / FastAPI 启动期导入），切换独立单线程执行，
      避免触发 RuntimeError: asyncio.run() cannot be called from a running event loop。
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def get_mcp_tools_sync() -> list[dict[str, Any]]:
    """同步拉取 MCP 工具说明书列表"""
    return _run_coro_safely(get_mcp_tools_async())


def call_mcp_sync(tool_name: str, args: dict[str, Any]) -> str:
    """同步调用指定 MCP 工具"""
    return _run_coro_safely(call_mcp_async(tool_name, args))


async def run_mcp_agent(question: str) -> None:
    """单轮独立演示：拉起 MCP 工具服务 -> 动态发现工具 -> 大模型自主选型并跨进程执行"""
    openai_tools = await get_mcp_tools_async()
    print(f"[MCP 握手成功] 已动态发现 {len(openai_tools)} 个标准工具: {[t['function']['name'] for t in openai_tools]}")

    res = llm_client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": question}],
        tools=openai_tools,  # type: ignore[arg-type]
    )
    msg = res.choices[0].message
    if msg.tool_calls:
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments or "{}")
            result_text = await call_mcp_async(tc.function.name, args)
            print(f"大模型自主选用 MCP 工具 [{tc.function.name}]({args}) -> 执行结果: {result_text}")
    else:
        print(f"大模型直接回复: {msg.content}")


if __name__ == "__main__":
    asyncio.run(run_mcp_agent("帮我算一下 85、90、95 这三门课的平均分与绩点"))
