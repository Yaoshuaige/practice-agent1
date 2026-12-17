"""
nine_09_api.py
第 9 课：生产级 FastAPI + SSE（Server-Sent Events）全链路异步流式网关
核心能力：
1. Lifespan 生命周期管理：服务启动时预热 AsyncSqliteSaver 检查点连接，停机时优雅释放；
2. /chat 流式端点：基于 app.astream(..., stream_mode="updates") 实时推送节点流转事件（stage）、
   最终汇总回复（message）以及高危敏感操作人工审批断点（interrupt）；
3. /approve 断点恢复端点：接收前端或终端的审批结果，通过 Command(resume=...) 异步唤醒挂起的工作流；
4. /history/{session_id} 与 /health：支持会话历史回放与 Docker 容器健康探针检查。
"""

from contextlib import asynccontextmanager
import logging
import os
from typing import AsyncGenerator
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from pydantic import BaseModel, Field, model_validator
from one_01_config import BASE_DIR, MODEL_NAME
from four_04_database import close_async_memory
from ten_10_multi_agent import get_multi_app

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("campus_agent")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """FastAPI 异步生命周期钩子：启动预热多智能体图与异步检查点，关闭时安全回收连接"""
    await get_multi_app()
    logger.info("高校多智能体协同网关启动完成，模型: %s", MODEL_NAME)
    try:
        yield
    finally:
        await close_async_memory()
        logger.info("异步 SQLite 检查点连接已优雅关闭")


web_server = FastAPI(
    title="高校业务多智能体协同服务网关",
    description="基于 LangGraph + MCP + HITL + 双层记忆的全链路异步流式 API 服务",
    version="2.0.0",
    lifespan=lifespan,
)

web_server.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    session_id: str = Field(default="caiwen_session_01", description="会话工牌 ID (thread_id)")
    thread_id: str | None = Field(default=None, description="兼容终端客户端的 thread_id 别名")
    user_id: str = Field(default="stu_ycw", description="跨会话长期记忆用户标识 (user_id)")
    question: str = Field(..., min_length=1, max_length=2000, description="同学提问内容")

    @model_validator(mode="after")
    def sync_session_and_thread(self) -> "ChatRequest":
        """若调用方传入了 thread_id，则优先对齐至 session_id，兼容 Web 前端与 CLI 客户端"""
        if self.thread_id and self.session_id == "caiwen_session_01":
            self.session_id = self.thread_id
        return self


class ApproveRequest(BaseModel):
    session_id: str = Field(default="caiwen_session_01", description="待恢复的会话工牌 ID")
    user_id: str = Field(default="stu_ycw", description="用户标识")
    decision: str = Field(default="确认", description="人工审批意见（确认 / 拒绝）")


@web_server.get("/health")
async def health_check() -> dict:
    """容器与负载均衡健康检查探针接口"""
    return {
        "status": "ok",
        "service": "campus-multi-agent-gateway",
        "model": MODEL_NAME,
    }


@web_server.get("/")
async def index_page() -> FileResponse:
    """返回可视化多智能体流式交互前端页面"""
    return FileResponse(BASE_DIR / "index.html")


@web_server.post("/chat")
async def chat_endpoint(req: ChatRequest) -> StreamingResponse:
    """SSE 异步流式问答入口：实时推送工位调度轨迹、回复文本与高危审批拦截卡片"""
    app = await get_multi_app()
    config = {"configurable": {"thread_id": req.session_id, "user_id": req.user_id}}
    inputs = {"messages": [HumanMessage(content=req.question)]}

    async def event_stream() -> AsyncGenerator[str, None]:
        try:
            async for payload in app.astream(inputs, config=config, stream_mode="updates"):  # type: ignore[arg-type]
                for node_name, node_output in payload.items():
                    yield f"event: stage\ndata: {node_name}\n\n"
                    if node_name == "summary" and isinstance(node_output, dict) and node_output.get("messages"):
                        final_text = str(node_output["messages"][-1].content).replace("\n", "\\n")
                        yield f"event: message\ndata: {final_text}\n\n"

            # 流结束后核查状态快照是否停留在 HITL 人工审批断点
            state_snapshot = await app.aget_state(config)  # type: ignore[arg-type]
            if state_snapshot.next and state_snapshot.tasks and state_snapshot.tasks[0].interrupts:
                prompt_text = str(state_snapshot.tasks[0].interrupts[0].value).replace("\n", "\\n")
                yield f"event: interrupt\ndata: {prompt_text}\n\n"
        except Exception as exc:
            logger.error("SSE 异步流式执行异常: %s", exc, exc_info=True)
            safe_err = str(exc).replace("\n", " ")
            yield f"event: error\ndata: {safe_err}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@web_server.post("/approve")
async def approve_endpoint(req: ApproveRequest) -> dict:
    """人工审批放行/驳回接口：唤醒停在 interrupt 断点的多智能体流水线继续执行"""
    app = await get_multi_app()
    config = {"configurable": {"thread_id": req.session_id, "user_id": req.user_id}}
    res = await app.ainvoke(Command(resume=req.decision), config=config)  # type: ignore[arg-type]
    return {"reply": str(res["messages"][-1].content)}


@web_server.get("/history/{session_id}")
async def history_endpoint(session_id: str) -> dict:
    """按 thread_id 拉取持久化历史对话（自动过滤后台专员内部调度回执，仅展示面向用户的对话）"""
    app = await get_multi_app()
    state = await app.aget_state({"configurable": {"thread_id": session_id}})  # type: ignore[arg-type]
    msgs = state.values.get("messages", []) if state and state.values else []
    visible = []
    for m in msgs:
        text = str(m.content)
        # 过滤专员与质检员写给总台的内部回执（以【教务专员】/【后勤财务专员】/【质检员】开头）
        if m.type != "human" and text.startswith(("【教务专员】", "【后勤财务专员】", "【质检员】")):
            continue
        visible.append({"role": m.type, "content": text})
    return {"session_id": session_id, "history": visible}


if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("nine_09_api:web_server", host=host, port=port, reload=False)
