"""
draw_graph.py
导出第 8 课（单智能体 Self-RAG）与第 10 课（Supervisor 多智能体协同）的 Mermaid 拓扑连线图
"""

from eight_08_workflow import app as single_agent_app
from ten_10_multi_agent import team_graph

if __name__ == "__main__":
    print("=== 1. 单智能体自省式 RAG 状态图 (eight_08_workflow.py) ===")
    print(single_agent_app.get_graph().draw_mermaid())

    print("\n=== 2. Supervisor 多智能体协同状态图 (ten_10_multi_agent.py) ===")
    # 直接对未挂载异步连接的图结构编译快照以导出纯拓扑，无需启动异步事件循环
    compiled_preview = team_graph.compile()
    print(compiled_preview.get_graph().draw_mermaid())
