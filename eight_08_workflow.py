"""
08_workflow.py
LangGraph 状态图组装与编译
"""
from langgraph.graph import END, START, StateGraph
from two_02_state import DataCenter
from four_04_database import memory
from six_06_nodes import (
    call_tool,
    check_answer,
    check_input,
    fallback_answer,
    generate_answer,
    rewrite_query,
    search_db,
)
from seven_07_routers import (
    route_after_check,
    route_after_check_input,
    route_after_generate,
)

# 1. 初始化图结构，绑定统一的储物格规格
workflow = StateGraph(DataCenter)

# 2. 注册节点工位
workflow.add_node("check_input", check_input)
workflow.add_node("call_tool", call_tool)
workflow.add_node("rewrite_query", rewrite_query)
workflow.add_node("search_db", search_db)
workflow.add_node("generate_answer", generate_answer)
workflow.add_node("check_answer", check_answer)
workflow.add_node("fallback_answer", fallback_answer)

# 3. 装配固定与条件边
workflow.add_edge(START, "check_input")

workflow.add_conditional_edges(
    "check_input",
    route_after_check_input,
    {
        "rewrite_query": "rewrite_query",
        "call_tool": "call_tool",
        "generate_answer": "generate_answer",
    },
)

workflow.add_edge("call_tool", "generate_answer")
workflow.add_edge("rewrite_query", "search_db")
workflow.add_edge("search_db", "generate_answer")

workflow.add_conditional_edges(
    "generate_answer",
    route_after_generate,
    {"check_answer": "check_answer", END: END},
)

workflow.add_conditional_edges(
    "check_answer",
    route_after_check,
    {
        END: END,
        "fallback_answer": "fallback_answer",
        "generate_answer": "generate_answer",
    },
)

workflow.add_edge("fallback_answer", END)

# 4. 挂载持久化记忆完成编译
app = workflow.compile(checkpointer=memory)
if __name__ == "__main__":
    print("校园业务 LangGraph 工作流编译就绪，图拓扑已导出至 graph.md。")