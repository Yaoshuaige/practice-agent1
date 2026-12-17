"""
ten_10_multi_agent.py
第 10 课：Supervisor 主从多智能体异步并行编排 + 人在回路（HITL）高危审批
架构拓扑：
    START -> supervisor (总调度主管：支持单派或并行群派 Fan-out)
               ├─ academic_agent (教务专员：ChromaDB 检索 + MCP 工具异步 ReAct 微循环) ─┐
               ├─ finance_agent  (财务专员：查余额 + 挂失前触发 interrupt 人工审批断点) ─┼─> supervisor
               └─ FINISH -> reflection (质检反思专员：核验是否有遗漏诉求)
                               ├─ RETRY -> supervisor (打回补派)
                               └─ PASS  -> summary (前台总台统一汇总回复) -> END
"""

import asyncio
import json
import sqlite3
from contextlib import closing
from typing import Annotated, Any, TypedDict
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt
from one_01_config import BASE_DIR, MODEL_NAME, async_llm_client
from four_04_database import close_async_memory, get_async_memory, student_collection
from five_05_helpers import latest_user_question, parse_json_object
from twelve_12_mcp_client import call_mcp_async, get_mcp_tools_async

# 异步缓存 MCP 工具字典，首次调用时通过 stdio 动态加载，避免导入期阻塞
_MCP_TOOLS_CACHE: dict[str, dict[str, Any]] = {}


async def ensure_mcp_tools() -> dict[str, dict[str, Any]]:
    """懒加载并缓存 MCP 工具说明书字典"""
    if not _MCP_TOOLS_CACHE:
        tools_list = await get_mcp_tools_async()
        for tool in tools_list:
            _MCP_TOOLS_CACHE[tool["function"]["name"]] = tool
    return _MCP_TOOLS_CACHE


def _load_user_profile_hint(config: RunnableConfig) -> str:
    """
    联动第 13 课长期记忆库（可选增强）：
    若请求传入了 user_id 且本地 long_term_memory.db 中已有该同学的跨会话画像（如学号），
    自动读取作为背景提示注入专员节点，实现多智能体跨会话免追问体验。
    """
    configurable = config.get("configurable") or {}
    user_id = configurable.get("user_id")
    db_path = BASE_DIR / "long_term_memory.db"
    if not user_id or not db_path.exists():
        return ""
    try:
        with closing(sqlite3.connect(str(db_path))) as conn:
            rows = conn.execute(
                "SELECT mem_key, mem_value FROM user_memories WHERE user_id = ? ORDER BY mem_key",
                (str(user_id),),
            ).fetchall()
        if not rows:
            return ""
        facts = "；".join(f"{k}: {v}" for k, v in rows)
        return f"\n【该同学跨会话长期档案（可直接取用学号等已知信息）】：{facts}"
    except sqlite3.Error:
        return ""


class TeamState(TypedDict):
    """多智能体协同全局状态总线"""
    messages: Annotated[list[BaseMessage], add_messages]
    next_worker: list[str] | str
    steps: int


async def supervisor_node(state: TeamState) -> dict:
    """总调度主管（异步版）：根据对话进展决定单派、并行群派专员或进入质检收尾"""
    cur_steps = state.get("steps", 0) + 1
    if cur_steps > 6:
        return {"next_worker": ["FINISH"], "steps": cur_steps}

    prompt = """你是高校校园服务大厅总调度主管，手下有两位业务专员：
1. academic_agent：负责查询学生成绩、奖学金与选课规章制度、计算平均分与绩点(GPA)。
2. finance_agent：负责查询校园一卡通实时余额、账户状态与办理紧急挂失。
3. FINISH：当同学的所有诉求均已由专员回复完毕、专员正在向同学追问缺失学号，或仅为日常闲聊问候时选择此项。
若同学在同一句话中同时提出教务和财务两项需求，请一次性同时指派两位专员并行办理！
必须返回纯 JSON 对象：{"next": ["academic_agent", "finance_agent"]} 或 {"next": ["FINISH"]}"""

    history = [
        {"role": "user" if m.type == "human" else "assistant", "content": str(m.content)}
        for m in state["messages"]
    ]
    res = await async_llm_client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": prompt},
            *history,  # type: ignore[list-item]
            {"role": "user", "content": "请根据以上对话进展，决定下一步指派哪些专员或是否 FINISH？"},
        ],  # type: ignore[arg-type]
        response_format={"type": "json_object"},
    )
    raw_next = parse_json_object(res.choices[0].message.content).get("next", ["FINISH"])
    if isinstance(raw_next, str):
        raw_next = [raw_next]
    valid = [w for w in raw_next if w in {"academic_agent", "finance_agent", "FINISH"}] or ["FINISH"]
    return {"next_worker": ["FINISH"] if "FINISH" in valid else valid, "steps": cur_steps}


async def academic_agent(state: TeamState, config: RunnableConfig) -> dict:
    """教务专员（异步 ReAct 微循环版）：融合 ChromaDB 知识检索与 MCP 绩点计算工具"""
    mcp_tools = await ensure_mcp_tools()
    history = [
        {"role": "user" if m.type == "human" else "assistant", "content": str(m.content)}
        for m in state["messages"][-6:]
    ]
    q = latest_user_question(state["messages"])
    res = student_collection.query(query_texts=[q], n_results=3, include=["documents", "distances"])
    docs = (res.get("documents") or [[]])[0]
    ref = " | ".join(docs) if docs else "无相关本地档案"
    profile_hint = _load_user_profile_hint(config)

    prompt = (
        f"你是高校教务专员。本地检索参考档案：【{ref}】。{profile_hint}\n"
        "请结合档案与工具进行推理解答教务相关问题（非教务诉求请忽略，交由其他专员处理）。"
    )
    msgs: list[Any] = [
        {"role": "system", "content": prompt},
        *history,
        {"role": "user", "content": "请仅针对教务、成绩、绩点与规章部分给出专业解答。"},
    ]

    for _ in range(3):
        llm_res = await async_llm_client.chat.completions.create(
            model=MODEL_NAME,
            messages=msgs,  # type: ignore[arg-type]
            tools=[mcp_tools["mcp_calculate_gpa"]],  # type: ignore[list-item]
        )
        msg = llm_res.choices[0].message
        if not msg.tool_calls:
            return {"messages": [AIMessage(content=f"【教务专员】：{(msg.content or '').strip()}")]}
        # 原样保留 SDK 返回的 msg 对象，确保 Gemini 3 / DeepSeek-R1 等推理模型的思维签名不丢失
        msgs.append(msg)
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments or "{}")
            obs = await call_mcp_async(tc.function.name, args)
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": str(obs)})

    return {"messages": [AIMessage(content="【教务专员】：教务核算步骤超限，请简化问题后重试。")]}


async def finance_agent(state: TeamState, config: RunnableConfig) -> dict:
    """后勤财务专员（异步 + HITL 审批版）：负责一卡通余额查询与高危挂失人工审批拦截"""
    mcp_tools = await ensure_mcp_tools()
    history = [
        {"role": "user" if m.type == "human" else "assistant", "content": str(m.content)}
        for m in state["messages"][-6:]
    ]
    profile_hint = _load_user_profile_hint(config)
    prompt = (
        "你是高校后勤财务专员。请结合上下文对话，调用 MCP 工具办理一卡通余额查询或紧急挂失业务"
        "（若缺少学号等关键信息请礼貌向同学追问，严禁臆造学号；非财务与一卡通问题请忽略）。"
        f"{profile_hint}"
    )
    llm_res = await async_llm_client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": prompt},
            *history,  # type: ignore[list-item]
            {"role": "user", "content": "请处理财务与一卡通部分的诉求。"},
        ],  # type: ignore[arg-type]
        tools=[mcp_tools["mcp_query_card_balance"], mcp_tools["mcp_report_card_loss"]],  # type: ignore[list-item]
    )
    msg = llm_res.choices[0].message
    if msg.tool_calls:
        tc = msg.tool_calls[0]
        args = json.loads(tc.function.arguments or "{}")
        # 命中高危敏感写操作：触发 LangGraph interrupt 挂起状态图并落盘等待人工批复
        if tc.function.name == "mcp_report_card_loss":
            decision = interrupt(
                f"⚠️ 高危操作拦截：是否确认冻结并挂失学号 [{args.get('student_id')}] 的校园一卡通？"
            )
            if str(decision).strip().lower() not in {"yes", "y", "确认", "同意", "approve"}:
                return {"messages": [AIMessage(content="【后勤财务专员】：管理员已驳回或取消一卡通挂失操作。")]}
        reply = await call_mcp_async(tc.function.name, args)
    else:
        reply = (msg.content or "").strip()
    return {"messages": [AIMessage(content=f"【后勤财务专员】：{reply}")]}


async def reflection_node(state: TeamState) -> dict:
    """质检反思专员（异步版）：核验专员是否完整回应同学全部诉求，有遗漏则打回主管补派"""
    history = [
        {"role": "user" if m.type == "human" else "assistant", "content": str(m.content)}
        for m in state["messages"][-6:]
    ]
    res = await async_llm_client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "你是服务大厅质检员。请核验专员是否已完整回应同学最新提问中的所有业务点（或已合理追问缺失参数）。"
                    '全部回应或为日常闲聊返回 {"pass": true, "note": "质检通过"}；'
                    '若有明显遗漏的子问题未处理则返回 {"pass": false, "note": "具体遗漏点说明"}。'
                ),
            },
            *history,  # type: ignore[list-item]
            {"role": "user", "content": "请给出纯 JSON 格式的质检结论。"},
        ],  # type: ignore[arg-type]
        response_format={"type": "json_object"},
    )
    verdict = parse_json_object(res.choices[0].message.content)
    is_ok = bool(verdict.get("pass", True)) or state.get("steps", 0) >= 5
    return {
        "next_worker": "PASS" if is_ok else "RETRY",
        "messages": [AIMessage(content=f"【质检员】：{verdict.get('note', '核验完成')}")],
    }


async def summary_node(state: TeamState) -> dict:
    """前台总台（异步版）：将各专员的内部办理回执整合成自然得体的最终答复"""
    history = [
        {"role": "user" if m.type == "human" else "assistant", "content": str(m.content)}
        for m in state["messages"][-8:]
    ]
    res = await async_llm_client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "你是高校智能服务大厅前台总台接待员。请将各位专员的查询、计算或办理结果"
                    "整合成一段自然、礼貌、条理清晰的最终回复（不要暴露后台调度术语）。"
                ),
            },
            *history,  # type: ignore[list-item]
            {"role": "user", "content": "请汇总以上办理进展并统一回复同学。"},
        ],  # type: ignore[arg-type]
    )
    return {"messages": [AIMessage(content=(res.choices[0].message.content or "").strip())], "steps": 0}


# ============================================================
# 组装多智能体协同状态图（team_graph 可在不绑定数据库时直接导出拓扑图）
# ============================================================
team_graph = StateGraph(TeamState)
team_graph.add_node("supervisor", supervisor_node)
team_graph.add_node("academic_agent", academic_agent)
team_graph.add_node("finance_agent", finance_agent)
team_graph.add_node("reflection", reflection_node)
team_graph.add_node("summary", summary_node)

team_graph.add_edge(START, "supervisor")
team_graph.add_conditional_edges(
    "supervisor",
    lambda s: s["next_worker"],
    {
        "academic_agent": "academic_agent",
        "finance_agent": "finance_agent",
        "FINISH": "reflection",
    },
)
team_graph.add_conditional_edges(
    "reflection",
    lambda s: s["next_worker"],
    {"PASS": "summary", "RETRY": "supervisor"},
)
team_graph.add_edge("academic_agent", "supervisor")
team_graph.add_edge("finance_agent", "supervisor")
team_graph.add_edge("summary", END)

_multi_app: CompiledStateGraph | None = None


async def get_multi_app() -> CompiledStateGraph:
    """异步单例获取挂载了 AsyncSqliteSaver 检查点的多智能体编译图"""
    global _multi_app
    if _multi_app is None:
        checkpointer = await get_async_memory()
        _multi_app = team_graph.compile(checkpointer=checkpointer)
    return _multi_app


async def _main() -> None:
    """命令行独立验证入口：完整演示异步高危挂失拦截（interrupt）与断点恢复（Command(resume)）"""
    try:
        app = await get_multi_app()
        cfg = {"configurable": {"thread_id": "async_hitl_demo_01"}}

        print(">>> 1. 同学发起高危一卡通挂失请求...")
        await app.ainvoke(
            {"messages": [("user", "我的校园卡丢了，快帮学号 2021001 办理紧急挂失！")]},
            cfg,  # type: ignore[arg-type]
        )
        state = await app.aget_state(cfg)  # type: ignore[arg-type]
        print("第一次执行精准停在人工审批断点，待恢复工位:", state.next)
        if state.tasks and state.tasks[0].interrupts:
            print("拦截提示内容:", state.tasks[0].interrupts[0].value)

        print("\n>>> 2. 模拟主管签批放行 Command(resume='确认')...")
        res2 = await app.ainvoke(Command(resume="确认"), cfg)  # type: ignore[arg-type]
        print("审批放行后前台总台最终答复:\n", res2["messages"][-1].content)
    finally:
        await close_async_memory()


if __name__ == "__main__":
    asyncio.run(_main())
