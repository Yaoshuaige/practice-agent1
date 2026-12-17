"""
client.py
校园业务多智能体终端交互客户端（CLI）
支持：
1. SSE 流式工位事件（stage）实时打印与回复内容解析；
2. HITL 高危操作人工审批断点（interrupt）终端交互确认与自动恢复；
3. 会话隔离（session_id）与跨会话用户标识（user_id）。
"""

import requests

BASE_API_URL = "http://127.0.0.1:8000"
CHAT_URL = f"{BASE_API_URL}/chat"
APPROVE_URL = f"{BASE_API_URL}/approve"
SESSION_ID = "caiwen_cli_session_01"
USER_ID = "demo_stu_ycw"


def print_stage_event(stage_name: str, detail: str = "") -> None:
    """格式化打印多智能体流水线当前经过的工位事件"""
    tag = f"【工位流转】 -> [{stage_name}]"
    print(f"{tag:<30} {detail}")


def handle_cli_approval(prompt_text: str) -> None:
    """在终端捕获高危操作断点，交互式采集人工审批意见并调用 /approve 恢复执行"""
    print(f"\n\n{prompt_text}")
    decision = input("请输入主管审批意见（输入 '确认' 放行，其他任意键驳回）: ").strip() or "拒绝"
    res = requests.post(
        APPROVE_URL,
        json={"session_id": SESSION_ID, "user_id": USER_ID, "decision": decision},
        timeout=60,
    )
    res.raise_for_status()
    reply = res.json().get("reply", "")
    print(f"\n【审批恢复后最终回复】：\n{reply}")


def ask_agent(question: str) -> None:
    """向后端发送提问并以 SSE 标准流式接收工位状态、回复与审批事件"""
    payload = {"session_id": SESSION_ID, "user_id": USER_ID, "question": question}
    current_event = None
    pending_interrupt_prompt = None

    try:
        with requests.post(CHAT_URL, json=payload, stream=True, timeout=120) as response:
            response.raise_for_status()
            for raw_line in response.iter_lines():
                if not raw_line:
                    continue
                text = raw_line.decode("utf-8")
                if text.startswith("event:"):
                    current_event = text.replace("event:", "", 1).strip()
                elif text.startswith("data:"):
                    data = text.replace("data:", "", 1).lstrip().replace("\\n", "\n")
                    if current_event == "stage":
                        print_stage_event(data)
                    elif current_event == "message":
                        print(f"\n【总台答复】：\n{data}")
                    elif current_event == "interrupt":
                        pending_interrupt_prompt = data
                    elif current_event == "error":
                        print(f"\n【服务端异常】：{data}")

        if pending_interrupt_prompt is not None:
            handle_cli_approval(pending_interrupt_prompt)

        print("\n" + "-" * 56)
    except requests.exceptions.RequestException as exc:
        print(f"\n【网络异常】无法连接到后端服务 ({exc})，请确认 nine_09_api.py 已启动。")


if __name__ == "__main__":
    session_in = input("请输入会话工牌 ID (回车默认 caiwen_cli_session_01): ").strip()
    if session_in:
        SESSION_ID = session_in
    user_in = input("请输入用户 ID (回车默认 demo_stu_ycw): ").strip()
    if user_in:
        USER_ID = user_in

    print(f"校园多智能体终端客户端已就绪 [会话: {SESSION_ID} | 用户: {USER_ID}] (输入 'q' 退出)")
    try:
        while True:
            q = input("\n同学提问: ").strip()
            if q.lower() == "q":
                print("客户端已安全退出。")
                break
            if not q:
                continue
            ask_agent(q)
    except KeyboardInterrupt:
        print("\n\n检测到中断信号，客户端已安全退出。")
