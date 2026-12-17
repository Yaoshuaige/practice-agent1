import json
import logging
import importlib.util
from pathlib import Path
from langchain_core.messages import AIMessage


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
tools_module = _load_module("study_tools", "three_03_tools.py")
database_module = _load_module("study_database", "four_04_database.py")
helpers_module = _load_module("study_helpers", "five_05_helpers.py")

MODEL_NAME = config_module.MODEL_NAME
llm_client = config_module.llm_client
DataCenter = state_module.DataCenter
tool_map = tools_module.tool_map
tools_schema = tools_module.tools_schema
NO_DOC_MSG = database_module.NO_DOC_MSG
student_collection = database_module.student_collection
latest_user_question = helpers_module.latest_user_question
parse_json_object = helpers_module.parse_json_object

logger = logging.getLogger("campus_agent")

def check_input(state: DataCenter) -> dict:
    """意图分类节点：重置本轮状态并判断意图 (direct | rag | tool)"""
    question = latest_user_question(state["messages"])

    system_prompt = """你是一个智能分类助手。请根据用户的输入判断其意图：
1. 如果用户是日常打招呼、闲聊、或询问通用百科常识，分类为 "direct"。
2. 如果用户是在查询学生信息、选课或规章制度等需要查库的业务问题，分类为 "rag"。
3. 如果用户是要求计算成绩平均分、绩点(GPA)，或查询一卡通实时余额等需要调用工具的问题，分类为 "tool"。
4. 必须以纯 JSON 格式输出，格式为 {"decision": "direct"} 或 {"decision": "rag"} 或 {"decision": "tool"}，不要输出任何多余解释。"""

    response = llm_client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
        response_format={"type": "json_object"},
    )
    decision = parse_json_object(response.choices[0].message.content).get("decision", "direct")
    if decision not in {"direct", "rag", "tool"}:
        logger.warning("未知意图 %s，回退为 direct", decision)
        decision = "direct"

    logger.info("意图识别结果: %s", decision)
    return {
        "route": decision,
        "query_text": "",
        "docx": "",
        "tool_result": "",
        "answer": "",
        "check": None,
        "feedback": "",
        "retry_count": 0,
    }


def call_tool(state: DataCenter) -> dict:
    """工具调用节点：模型决定参数并在本地调用执行"""
    question = latest_user_question(state["messages"])
    # 组装完整历史上下文，让模型能从前文提取工具调用参数
    history_messages = [
        {"role": "user" if m.type == "human" else "assistant", "content": str(m.content)}
        for m in state["messages"]
    ]

    response = llm_client.chat.completions.create(
        model=MODEL_NAME,
        messages=history_messages,
        tools=tools_schema,  # type: ignore
        tool_choice="auto",
    )
    msg = response.choices[0].message

    if not msg.tool_calls:
        logger.info("模型未调用任何工具")
        return {"tool_result": ""}

    results = []
    for tool_call in msg.tool_calls:
        func_name = tool_call.function.name  # type: ignore
        func = tool_map.get(func_name)
        if func is None:
            results.append(f"系统不支持工具 {func_name}")
            continue
        try:
            args = json.loads(tool_call.function.arguments or "{}")  # type: ignore
            results.append(f"[{func_name}]: {func(**args)}")
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            results.append(f"[{func_name}] 执行失败: {exc}")

    final_res = "\n".join(results)
    logger.info("工具批量执行成功:\n%s", final_res)
    return {"tool_result": final_res}

def rewrite_query(state: DataCenter) -> dict:
    """查询改写节点：结合历史指代消解，形成独立检索词"""
    question = latest_user_question(state["messages"])
    history = state["messages"][:-1]

    if not history:
        return {"query_text": question}

    history_text = "\n".join(f"{m.type}: {m.content}" for m in history)
    prompt = f"""请根据以下历史对话背景，将用户的最新问题改写为一个语义完整、指代明确的独立查询句，便于数据库检索。
严禁回答问题，严禁添加多余解释，只输出改写后的一句话。

【历史对话】：
{history_text}
【最新问题】：
{question}"""

    response = llm_client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
    )
    rewritten = (response.choices[0].message.content or "").strip() or question
    logger.info("查询改写: '%s' -> '%s'", question, rewritten)
    return {"query_text": rewritten}


def search_db(state: DataCenter) -> dict:
    """在向量库中检索最相关的资料，增加相似度距离阈值过滤"""
    query = state.get("query_text") or latest_user_question(state["messages"])

    if student_collection.count() == 0:
        return {"docx": NO_DOC_MSG}

    result = student_collection.query(
        query_texts=[query],
        n_results=1,
        include=["documents", "distances"],
    )
    documents = result.get("documents") or []
    distances = result.get("distances") or []

    # 距离阈值卡尺：余弦/L2距离大于 1.0 说明完全不相关，直接认定未查到
    if documents and documents[0] and distances and distances[0]:
        if distances[0][0] <= 1.0:
            return {"docx": documents[0][0]}

    return {"docx": NO_DOC_MSG}

def generate_answer(state: DataCenter) -> dict:
    """回答生成工位：结合上下文或工具结果生成，若有质检反馈则修正"""
    question = latest_user_question(state["messages"])

    system_prompt = """你是一个专业的校园业务解答助手。
请结合【历史对话】、提供的【参考资料】或【工具计算结果】，自然、专业、准确地回答用户问题。
若用户询问前文提及的信息，请直接结合历史对话回答；若既无历史上下文也无参考资料，请如实说明，不要虚构事实。"""

    context_parts = []
    docx_content = state.get("docx", "")
    # 过滤空库占位符，避免无用提示干扰大模型决策
    if docx_content and "未检索到" not in docx_content:
        context_parts.append(f"【参考资料】：{docx_content}")
    if state.get("tool_result"):
        context_parts.append(f"【工具计算结果】：{state['tool_result']}")
    context = "\n".join(context_parts)

    user_prompt = f"{context}\n【用户问题】：{question}" if context else f"【用户问题】：{question}"
    feedback = state.get("feedback", "")
    if feedback:
        user_prompt += f"\n【上一轮质检整改意见】：{feedback}\n请根据整改意见修正回答，剔除未被资料支持的内容。"

    history_messages = []
    for msg in state["messages"][:-1]:
        role = "assistant" if msg.type == "ai" else "user"
        history_messages.append({"role": role, "content": msg.content})

    call_messages = [{"role": "system", "content": system_prompt}]
    call_messages.extend(history_messages)
    call_messages.append({"role": "user", "content": user_prompt})

    response = llm_client.chat.completions.create(
        model=MODEL_NAME,
        messages=call_messages,
    )
    answer = (response.choices[0].message.content or "").strip()
    return {"answer": answer, "messages": [AIMessage(content=answer)]}


def check_answer(state: DataCenter) -> dict:
    """事实质检工位：核对回答是否有幻觉或偏离文档"""
    logger.info("质检工位核验回答质量...")

    system_prompt = """你是一个严谨的事实质检员。请核对【最终回答】是否合理基于【参考资料】、【工具计算结果】或【历史对话】，有无胡编乱造。
1. 若回答符合参考资料、工具结果或历史对话上下文且未虚构，输出 {"check": true, "feedback": ""}
2. 若回答出现幻觉、捏造事实或严重偏离已知信息，输出 {"check": false, "feedback": "具体说明问题所在及修改建议"}
必须输出纯 JSON，不要包含任何额外文字。"""

    history_snippets = [
        f"{'助手' if m.type == 'ai' else '用户'}: {m.content}"
        for m in state.get("messages", [])[:-1]
    ]
    history_text = "\n".join(history_snippets) or "无"

    user_prompt = (
        f"【历史对话】：\n{history_text}\n\n"
        f"【参考资料】：{state.get('docx', '无')}\n"
        f"【工具计算结果】：{state.get('tool_result', '无')}\n"
        f"【最终回答】：{state.get('answer', '')}"
    )

    response = llm_client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
    )
    data = parse_json_object(response.choices[0].message.content)

    passed = data.get("check") is True
    if passed:
        feedback = ""
        retry_count = 0
    else:
        feedback = str(data.get("feedback", "")).strip() or "回答可能与参考资料不符，请严格依据资料作答。"
        retry_count = state.get("retry_count", 0) + 1

    logger.info("质检结果: %s, 当前重试次数: %s", "合格" if passed else "不合格", retry_count)
    return {"check": passed, "feedback": feedback, "retry_count": retry_count}

def fallback_answer(state: DataCenter) -> dict:
    """兜底防护节点：超限未能过检时回复标准话术"""
    safe_answer = "抱歉，暂时无法给出经过核实的回答，请您联系辅导员或教务处进一步确认。"
    logger.warning("达到最大重试次数，触发兜底回复")
    return {"answer": safe_answer, "messages": [AIMessage(content=safe_answer)]}