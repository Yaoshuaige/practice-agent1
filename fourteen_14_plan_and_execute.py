"""
第 14 课 —— Plan-and-Execute（全局规划 - 单步专注执行 - 动态重规划 Replanning）自主智能体架构
====================================================================================

一、为什么要学 Plan-and-Execute？
------------------------------------------------------------------------------------
前面课程里的 ReAct（Reasoning + Acting）范式是"边想边走"：模型每走一步就思考一次，
再决定下一步。它的优点是反应快、实现简单，但面对"复合型长任务"时有三个典型的工程痛点：

    1. 缺乏全局视野：每一步只看最近一条观察结果，看不到整体目标，走多了容易"迷航"
       ——做着做着就偏离了用户最初的总目标；
    2. 上下文窗口被历史轨迹污染：推理、工具调用、观察结果全部堆在一条对话里，
       步骤越多，上下文越长，模型越容易被早期冗余信息干扰；
    3. 步数不可控：没有"计划"作为进度标尺，容易陷入反复试探，步数失控甚至死循环。

Plan-and-Execute 架构（源自论文 "Plan-and-Solve Prompting" 与 LangChain 官方教程
"Plan-and-Execute Agents"）的核心思想是把"慢思考"与"快执行"彻底分离：

    * Planner（规划器）—— 慢思考：先通读总目标，一次性拆解出 3~4 个有序的原子步骤，
      形成"全局作战地图"；
    * Executor（执行器）—— 快执行：每一轮只盯着计划里的第 1 个步骤（plan[0]），
      心无旁骛地调用工具攻克它，不去操心整体目标；
    * Replanner（重规划器）—— 动态纠偏：每完成一步就回头审视"已完成账本 + 剩余计划"，
      判断目标是否达成、前置条件是否满足；若发现现实与计划冲突，就动态改写剩余计划。

二、架构数据流图解（ASCII）
------------------------------------------------------------------------------------

   ┌──────────────────────────────────────────────────────────────────────────┐
   │                        传统 ReAct：边想边走，缺乏全局视野                 │
   │                                                                          │
   │   目标 ─► 想 ─► 做 ─► 看 ─► 想 ─► 做 ─► 看 ─► 想 ─► 做 ─► …… ─► ?（可能迷航）│
   │            └──────── 全部混在同一条上下文里，越走越长 ────────┘            │
   └──────────────────────────────────────────────────────────────────────────┘

   ┌──────────────────────────────────────────────────────────────────────────┐
   │                Plan-and-Execute：慢思考规划 + 快执行 + 动态重规划           │
   │                                                                          │
   │                    ┌──────────────────────────────────┐                  │
   │                    │  [全局规划 Planner]  （慢思考）    │                  │
   │                    │  objective ─► [步骤1, 步骤2, 步骤3] │                  │
   │                    └───────────────┬──────────────────┘                  │
   │                                    │ plan                                │
   │                                    ▼                                     │
   │          ┌──────────────────────────────────────────┐                    │
   │          │  [单步执行 Executor]  （快执行）           │                    │
   │          │  只取 plan[0] 作为唯一焦点 + 工具调用回路   │                    │
   │          │  产出 (当前步骤, 步骤结果) 追加进账本        │                    │
   │          └───────────────┬──────────────────────────┘                    │
   │                          │ past_steps（只追加） / step_count + 1         │
   │                          ▼                                               │
   │          ┌──────────────────────────────────────────┐                    │
   │          │  [动态重规划 Replanner]  （纠偏）          │                    │
   │          │  审视：objective + past_steps + plan[1:]  │                    │
   │          └───────────────┬──────────────────────────┘                    │
   │                          │                                               │
   │                 ┌────────┴─────────┐                                     │
   │                 │ should_continue  │  条件路由                           │
   │                 └────────┬─────────┘                                     │
   │            未完成且有计划 │        │ 已完成 / 计划为空 / 达步数上限          │
   │                          ▼        ▼                                      │
   │                   回到 Executor    END ─► final_response（最终交付报告）    │
   └──────────────────────────────────────────────────────────────────────────┘

   状态流转（以本课"奖学金 + 实验室准入"为例）：

     初始：objective = "申请国家奖学金并办理 AI 实验室准入……"
           plan = []            past_steps = []           step_count = 0

     Planner 后：
           plan = ["查档案", "算绩点", "查政策", "拟定国奖申报计划"]

     Executor 执行 plan[0] 后：
           past_steps = [("查档案", "……成绩 [86,89,83,88]，校级一等奖……")]
           step_count = 1

     Replanner：任务未完 → continue，plan = 剩余 3 步

     Executor 执行"算绩点" 后：past_steps 追加 ("算绩点", "平均分 86.5，绩点 3.65")

     Replanner：对照政策发现 GPA 3.65 < 国奖门槛 3.80 —— 现实与计划冲突！
                → 动态重规划：把"拟定国奖申报计划"改写为
                  "改申校级一等奖学金 + 办理跨校区 AI 创新实验室准入"（打印纠偏日志）

     Replanner：所有核查完成 → finish，写入 final_response → END

三、本课的两个关键工程知识点
------------------------------------------------------------------------------------
1. 列表状态的 Reducer（operator.add）
   在 LangGraph 中，状态字段的默认更新语义是"覆盖"（节点返回什么，状态就变成什么）。
   但"已完成步骤账本"这种字段我们希望"只追加、不覆盖"，否则每个节点都得先读出旧列表
   再拼接返回，既啰嗦又容易出错。LangGraph 允许用 Annotated[list, operator.add]
   为字段声明一个 Reducer 函数：每次节点返回该字段的新值时，框架会自动执行
   "旧状态 + 新值"（对列表来说 operator.add 等价于列表拼接），从而把"追加"语义
   交给框架统一处理。本课 past_steps 就使用了这一机制。

2. Gemini 3 系列模型的工具调用回路与 thought_signature
   Gemini 3 在工具调用时会在返回的 assistant 消息上附带一个名为 thought_signature
   的隐藏扩展字段（模型内部的"思考签名"）。把带 tool_calls 的 assistant 消息回传给
   模型以继续对话时，必须把这个字段原样带回，否则 API 会报错或模型会丢失推理上下文。
   在 OpenAI SDK 兼容模式下，该字段保存在消息对象的扩展属性里（不是普通的
   content / tool_calls 字段），因此严禁把 assistant 消息手工拆解成字典再重组，
   而应该直接 call_messages.append(response.choices[0].message) 原样保留 SDK 对象。

四、运行方式
------------------------------------------------------------------------------------
    python fourteen_14_plan_and_execute.py
"""

import json
import operator
from typing import Annotated, TypedDict

from langgraph.graph import StateGraph, START, END

# 与第一课保持一致的配置导入方式：模型名与 OpenAI 兼容客户端均来自 one_01_config
from one_01_config import MODEL_NAME, llm_client

# ==============================================================================
# 一、安全阈值常量
# ==============================================================================

# 单个原子步骤内部允许的最大"模型 ↔ 工具"往返轮数（防止某一步陷入无限工具调用）
MAX_TOOL_ROUNDS = 6

# 整个 Plan-Execute 循环允许执行的最大步骤数（安全阀：防止 Replanner 反复重规划导致死循环）
MAX_STEPS = 6


# ==============================================================================
# 二、状态定义 PlanExecuteState
# ==============================================================================
class PlanExecuteState(TypedDict):
    """Plan-and-Execute 智能体的全局状态（贯穿整张状态图）。"""

    # 用户提出的复杂复合总目标（整条流水线自始至终保持不变，是规划与重规划的"北极星"）
    objective: str

    # 当前待执行的有序步骤列表；注意它是普通 list（无 Reducer），因此每次节点返回 plan
    # 都是"整体覆盖"——Planner 制定、Replanner 改写时直接返回新的完整计划即可
    plan: list[str]

    # 已完成步骤账本：每个元素是 (步骤描述, 步骤执行结果) 的元组。
    # Annotated[list[...], operator.add] 为该字段声明了 Reducer：
    #   节点返回 {'past_steps': [新增项]} 时，框架自动执行 旧列表 + 新列表（拼接），
    #   实现"只追加不覆盖"，无需任何节点手动读取旧值再拼接。
    past_steps: Annotated[list[tuple[str, str]], operator.add]

    # 已执行的原子步骤计数器（普通 int，由 Executor 返回"旧值 + 1"进行覆盖式更新），
    # Replanner 用它判断是否达到 MAX_STEPS 上限，作为防死循环的最后一道保险
    step_count: int

    # 收官交付的最终完整报告：初始为空字符串；Replanner 决定 finish 时写入；
    # should_continue 一旦发现它非空，就把流程路由到 END
    final_response: str


# ==============================================================================
# 三、纯本地确定性业务工具（校园综合业务）
# ==============================================================================

# 内置学生档案数据库（本地字典，确定性强，方便演示重规划的触发条件）
_STUDENT_RECORDS = {
    "2021001": {
        "student_id": "2021001",
        "name": "同学甲",
        "scores": [86, 89, 83, 88],
        "competitions": ["校级程序设计竞赛一等奖"],
        "national_award": False,
        "national_paper": False,
    },
    "2021002": {
        "student_id": "2021002",
        "name": "同学乙",
        "scores": [95, 96, 94, 97],
        "competitions": ["全国大学生数学建模竞赛国家级一等奖", "ACM-ICPC 国家级银奖"],
        "national_award": True,
        "national_paper": True,
    },
}

# 内置校园评优与实验室准入规则库
_POLICY_RULES = {
    "国家奖学金": {
        "category": "国家奖学金",
        "gpa_threshold": 3.80,
        "award_requirement": "必须有国家级奖项（竞赛或论文）",
        "note": "GPA 与国家级奖项两项必须同时满足",
    },
    "校级一等奖学金": {
        "category": "校级一等奖学金",
        "gpa_threshold": 3.50,
        "award_requirement": "必须有校级及以上竞赛奖",
        "note": "GPA 与竞赛奖两项必须同时满足",
    },
    "AI创新实验室": {
        "category": "跨校区AI创新实验室准入",
        "gpa_threshold": 3.40,
        "award_requirement": "无奖项要求",
        "note": "GPA 达到 3.40 即可申请办理准入手续",
    },
}


def query_student_academic_record(student_id: str) -> str:
    """
    工具 1：按学号查询学生的成绩与科研竞赛档案。
    返回 JSON 字符串（便于模型阅读，也便于确定性校验）。
    """
    record = _STUDENT_RECORDS.get(str(student_id).strip())
    if record is None:
        return json.dumps({"error": f"未找到学号 {student_id} 的档案"}, ensure_ascii=False)
    return json.dumps(record, ensure_ascii=False)


def calculate_gpa_detail(scores: list[float]) -> str:
    """
    工具 2：根据分数列表计算平均分与折合绩点。
    绩点公式：gpa = max((avg / 10) - 5, 0.0)
    例如学号 2021001：平均分 86.5 → 绩点 3.65
    """
    clean_scores = [float(s) for s in scores]
    if not clean_scores:
        return json.dumps({"error": "分数列表为空，无法计算"}, ensure_ascii=False)
    avg = sum(clean_scores) / len(clean_scores)
    gpa = max((avg / 10) - 5, 0.0)
    return json.dumps(
        {
            "scores": clean_scores,
            "average_score": round(avg, 2),
            "gpa": round(gpa, 2),
            "formula": "gpa = max((avg / 10) - 5, 0)",
        },
        ensure_ascii=False,
    )


def query_scholarship_and_lab_policy(category: str) -> str:
    """
    工具 3：查询校园评优与实验室准入规则。
    支持模糊匹配类别关键词（如"国家奖学金"、"校级一等奖学金"、"AI创新实验室"）。
    """
    key = str(category).strip()
    matched = None
    # 先尝试精确命中，再用包含关系做模糊匹配，提升模型传参容错性
    for rule_key in _POLICY_RULES:
        if key == rule_key:
            matched = rule_key
            break
    if matched is None:
        for rule_key in _POLICY_RULES:
            if key in rule_key or rule_key in key:
                matched = rule_key
                break
    if matched is None:
        return json.dumps(
            {
                "error": f"未找到类别 {category} 的政策，可用类别：{list(_POLICY_RULES.keys())}",
                "available_categories": list(_POLICY_RULES.keys()),
            },
            ensure_ascii=False,
        )
    return json.dumps(_POLICY_RULES[matched], ensure_ascii=False)


# OpenAI Function Calling 工具定义（JSON Schema），用于告诉模型有哪些工具可调用
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "query_student_academic_record",
            "description": "按学号查询学生的各科成绩、科研竞赛获奖记录与论文情况。",
            "parameters": {
                "type": "object",
                "properties": {
                    "student_id": {
                        "type": "string",
                        "description": "学生学号，例如 2021001",
                    }
                },
                "required": ["student_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_gpa_detail",
            "description": "根据分数列表计算平均分与折合绩点 GPA（公式 gpa = max((avg/10) - 5, 0)）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "scores": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "各科分数列表，例如 [86, 89, 83, 88]",
                    }
                },
                "required": ["scores"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_scholarship_and_lab_policy",
            "description": "查询校园评优与实验室准入规则，可选类别：国家奖学金、校级一等奖学金、AI创新实验室。",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "政策类别，例如 国家奖学金 / 校级一等奖学金 / AI创新实验室",
                    }
                },
                "required": ["category"],
            },
        },
    },
]

# 工具名 → 本地函数 的映射表，Executor 按模型给出的 tool_call 名字在此查表执行
tool_map = {
    "query_student_academic_record": query_student_academic_record,
    "calculate_gpa_detail": calculate_gpa_detail,
    "query_scholarship_and_lab_policy": query_scholarship_and_lab_policy,
}


# ==============================================================================
# 四、通用辅助函数
# ==============================================================================
def _parse_json(text: str) -> dict:
    """
    从模型输出中稳健地提取 JSON 对象：
    依次尝试 1) 直接解析  2) 去掉 ```json ... ``` 代码围栏后解析  3) 截取首个 { 到最后一个 } 。
    全部失败则抛出 RuntimeError，把原始文本暴露给用户排查。
    """
    if not text:
        raise RuntimeError("模型返回了空内容，无法解析 JSON")
    candidates = [text.strip()]
    stripped = text.strip()
    # 去掉 Markdown 代码围栏
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        candidates.append("\n".join(lines).strip())
    # 截取首个 { 到最后一个 } 之间的内容（容忍模型前后夹杂说明文字）
    first, last = text.find("{"), text.rfind("}")
    if first != -1 and last != -1 and last > first:
        candidates.append(text[first : last + 1])
    for candidate in candidates:
        try:
            result = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(result, dict):
            return result
    raise RuntimeError(f"无法从模型输出中解析 JSON，原始文本：\n{text}")


def _call_json_mode(system_prompt: str, user_prompt: str) -> dict:
    """
    以 JSON 模式调用一次模型并解析为 dict。
    优先使用 response_format={'type': 'json_object'}；若接口不支持该参数则自动降级为普通调用，
    两种情况都经由 _parse_json 做稳健解析。
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    try:
        response = llm_client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            response_format={"type": "json_object"},
        )
    except Exception:
        # 兼容不支持 response_format 的网关：退化为普通调用，仍靠提示词约束 JSON 输出
        response = llm_client.chat.completions.create(model=MODEL_NAME, messages=messages)
    return _parse_json(response.choices[0].message.content or "")


def _run_tool(tool_name: str, arguments_json: str) -> str:
    """
    按名字查表执行本地工具；参数解析失败或工具抛异常时，把错误信息以字符串回传给模型，
    让模型有机会在下一轮自行修正参数（而不是直接让整个流程崩溃）。
    """
    func = tool_map.get(tool_name)
    if func is None:
        return json.dumps({"error": f"未知工具：{tool_name}"}, ensure_ascii=False)
    try:
        arguments = json.loads(arguments_json) if arguments_json else {}
        return func(**arguments)
    except Exception as exc:  # noqa: BLE001 —— 业务演示中把一切异常都回传给模型
        return json.dumps({"error": f"工具 {tool_name} 执行失败：{exc}"}, ensure_ascii=False)


def _print_section(title: str, lines: list[str]) -> None:
    """统一的终端分段打印格式，方便观察每个工位的输入输出与计划演变。"""
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78)
    for line in lines:
        print(line)


def _format_step_history(past_steps: list[tuple[str, str]]) -> str:
    """把已完成步骤账本格式化为可读文本，供 Executor / Replanner 作为背景事实注入提示词。"""
    if not past_steps:
        return "（尚无已完成步骤）"
    return "\n".join(
        f"{idx}. 步骤：{step}\n   结果：{result}" for idx, (step, result) in enumerate(past_steps, start=1)
    )


# ==============================================================================
# 五、三个核心节点 + 条件路由
# ==============================================================================
PLANNER_SYSTEM_PROMPT = """你是一名严谨的任务规划专家。请把用户给出的复杂总目标拆解为 3~4 个有序、清晰、可独立执行的原子步骤。
每个步骤必须是一句简洁的中文祈使句（例如"查询学号 2021001 的成绩与竞赛档案"）。
可用工具能力包括：按学号查询成绩与竞赛档案、根据分数计算平均分与绩点、查询奖学金与实验室准入政策。
拆解原则：
1. 先"查事实"（档案、政策），再"做计算"（绩点），最后"做决策/拟方案"；
2. 步骤之间尽量不重复，后面的步骤可以引用前面步骤得到的事实；
3. 不要输出任何解释，只输出 JSON。
输出格式（严格 JSON 对象）：
{"plan": ["步骤1", "步骤2", "步骤3"]}"""

REPLANNER_SYSTEM_PROMPT = """你是一名动态重规划专家，负责在 Plan-and-Execute 流程中审视进度并纠偏。
你会收到：用户总目标、已完成步骤账本（含每步的执行结果）、以及当前剩余的原始计划。
请基于"已查明的事实"做决策，特别注意业务规则冲突：
- 国家奖学金要求 GPA >= 3.80 且拥有国家级奖项；
- 校级一等奖学金要求 GPA >= 3.50 且拥有校级及以上竞赛奖；
- 跨校区 AI 创新实验室准入要求 GPA >= 3.40。
若账本中的事实表明原计划的某个后续步骤已不可能达成（例如绩点未达国奖门槛），
你必须重写剩余计划：删除不可行的步骤，替换为最合适的替代方案步骤，并在 "reason" 中说明纠偏原因。
决策规则：
1. 若所有必要核查与方案拟定均已完成（剩余计划为空，或剩余步骤已无实际意义），输出 action = "finish"，
   并在 final_response 中给出结构清晰、面向学生的最终申办报告（包含：档案核查结论、绩点结论、
   达标情况对照、最终推荐的申办方案与办理步骤、备注）；
2. 若达到最大步数上限（系统会在输入中告知），也必须输出 action = "finish" 并给出最终报告；
3. 否则输出 action = "continue"，并在 new_plan 中给出"接下来仍需执行"的完整步骤列表
   （可以保留原剩余步骤，也可以替换/新增步骤；new_plan 不包含已完成的步骤）。
只输出 JSON 对象，格式如下：
{"action": "finish" 或 "continue", "reason": "决策原因", "new_plan": ["剩余或改写后的步骤"], "final_response": "仅 finish 时填写最终报告"}


"""


def planner_node(state: PlanExecuteState) -> dict:
    """
    【全局规划 Planner】（慢思考）
    读取总目标 objective，用 JSON 模式让模型一次性拆解出 3~4 个原子步骤。
    返回值将整体覆盖 plan，并重置 step_count 与 final_response（保证新一轮规划从干净状态开始）。
    """
    objective = state["objective"]
    print("\n" + "#" * 78)
    print("#  [全局规划 Planner] 开始拆解总目标")
    print("#" * 78)
    print(f"  总目标：{objective}")

    data = _call_json_mode(PLANNER_SYSTEM_PROMPT, f"总目标：{objective}")
    raw_plan = data.get("plan", [])
    # 容错：保证 plan 一定是"非空字符串列表"
    plan = [str(step).strip() for step in raw_plan if str(step).strip()] if isinstance(raw_plan, list) else []
    if not plan:
        raise RuntimeError(f"规划器未能生成有效计划，模型原始输出：{data}")

    print(f"  生成 {len(plan)} 个原子步骤：")
    for idx, step in enumerate(plan, start=1):
        print(f"    {idx}. {step}")

    # plan / step_count / final_response 均无 Reducer，此处返回的值直接覆盖旧状态
    return {"plan": plan, "step_count": 0, "final_response": ""}


def executor_node(state: PlanExecuteState) -> dict:
    """
    【单步执行 Executor】（快执行）
    只取 plan[0] 作为当前唯一焦点任务；把"已完成步骤账本"作为背景事实注入提示词，
    然后进入带 tools 的工具调用回路，直到模型不再请求调用工具为止。
    返回 {'past_steps': [(当前步骤, 结果)], 'step_count': 旧值 + 1}
    —— 其中 past_steps 受 operator.add Reducer 管理，框架会自动做"旧账本 + 新条目"的追加。
    """
    plan = state.get("plan", [])
    if not plan:
        # 理论上不会走到这里（should_continue 已保证 plan 非空才进入 executor），做防御性处理
        return {"past_steps": [("（无步骤）", "计划为空，无需执行")], "step_count": state.get("step_count", 0)}

    current_step = plan[0]
    past_steps = state.get("past_steps", [])
    print("\n" + "-" * 78)
    print(f"  [单步执行 Executor] 当前焦点步骤：{current_step}")
    print("-" * 78)

    system_prompt = (
        "你是 Plan-and-Execute 智能体中的执行器。你只负责完成「当前步骤」这一件事，不要去思考整体目标，"
        "也不要预测后续步骤。\n"
        "规则：\n"
        "1. 优先调用工具获取真实事实，严禁凭空编造成绩、绩点或政策内容；\n"
        "2. 需要的计算必须调用 calculate_gpa_detail 工具完成，不要心算；\n"
        "3. 当信息足够时，停止调用工具，用简洁中文总结「当前步骤」的执行结果"
        "（包含关键数字与事实，例如平均分、绩点、政策门槛等）。\n"
        "4. 「已完成步骤账本」中的事实可以直接引用，不要重复查询。"
    )
    user_prompt = (
        f"【当前步骤】{current_step}\n\n"
        f"【已完成步骤账本（背景事实）】\n{_format_step_history(past_steps)}"
    )

    # ---- 工具调用回路 ----
    # 关键点：call_messages 中的 assistant 消息必须原样保留 SDK 返回的消息对象，
    # 因为 Gemini 3 模型会在该对象上附加 thought_signature 扩展字段；
    # 若手工拆解成 {"role": "assistant", "content": ...} 字典，会丢失该字段导致后续请求出错。
    call_messages: list = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    step_result = "（执行器未返回任何内容）"
    for round_index in range(MAX_TOOL_ROUNDS):
        response = llm_client.chat.completions.create(
            model=MODEL_NAME,
            messages=call_messages,
            tools=TOOLS,
        )
        assistant_message = response.choices[0].message
        # 原样追加 SDK 消息对象（保留 content / tool_calls / thought_signature 等全部字段）
        call_messages.append(assistant_message)

        if not assistant_message.tool_calls:
            # 模型不再请求工具 → 本轮对话内容即为该步骤的执行结果
            step_result = (assistant_message.content or "").strip() or step_result
            break

        # 逐个执行模型请求的工具，并把结果以 role = "tool" 消息回填
        for tool_call in assistant_message.tool_calls:
            tool_name = tool_call.function.name
            arguments = tool_call.function.arguments or "{}"
            print(f"    -> 调用工具 {tool_name}({arguments})")
            tool_output = _run_tool(tool_name, arguments)
            print(f"       工具返回：{tool_output}")
            call_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": tool_output,
                }
            )
    else:
        # 工具轮数耗尽仍未见总结：不带工具再请求一次，强制模型给出文字结论
        final_response = llm_client.chat.completions.create(
            model=MODEL_NAME,
            messages=call_messages + [
                {
                    "role": "user",
                    "content": "工具调用轮数已用尽，请基于以上信息直接用中文总结当前步骤的执行结果。",
                }
            ],
        )
        step_result = (final_response.choices[0].message.content or "").strip() or step_result

    print(f"  步骤结果：{step_result}")

    # past_steps 受 operator.add Reducer 管理 → 只需返回"新增条目"，框架自动追加到旧账本
    return {
        "past_steps": [(current_step, step_result)],
        "step_count": state.get("step_count", 0) + 1,
    }


def replanner_node(state: PlanExecuteState) -> dict:
    """
    【动态重规划 Replanner】（纠偏）
    审视 objective、past_steps 与剩余原计划 plan[1:]，用 JSON 模式输出决策：
      - finish ：所有必要核查完成（或达到最大步数）→ 写入 final_response，清空 plan
      - continue：尚未完成或需调整路线 → 用 new_plan 覆盖剩余 plan（打印重规划日志）
    """
    objective = state["objective"]
    past_steps = state.get("past_steps", [])
    plan = state.get("plan", [])
    step_count = state.get("step_count", 0)
    remaining_plan = plan[1:]  # plan[0] 刚被 Executor 执行完，剩余计划从第 2 项开始

    print("\n" + "+" * 78)
    print("  [动态重规划 Replanner] 审视进度与剩余计划")
    print("+" * 78)
    print(f"  已完成步骤数：{step_count} / 上限 {MAX_STEPS}")
    print(f"  剩余原计划：{remaining_plan if remaining_plan else '（空）'}")

    reached_limit = step_count >= MAX_STEPS
    user_prompt = (
        f"【用户总目标】\n{objective}\n\n"
        f"【已完成步骤账本】\n{_format_step_history(past_steps)}\n\n"
        f"【当前剩余的原始计划】\n"
        f"{chr(10).join(f'- {s}' for s in remaining_plan) if remaining_plan else '（空）'}\n\n"
        f"【已执行步数】{step_count}，最大步数上限 {MAX_STEPS}，"
        f"{'已达到上限，必须 finish。' if reached_limit else '尚未达到上限。'}"
    )
    data = _call_json_mode(REPLANNER_SYSTEM_PROMPT, user_prompt)

    action = str(data.get("action", "")).strip().lower()
    new_plan_raw = data.get("new_plan", [])
    new_plan = (
        [str(s).strip() for s in new_plan_raw if str(s).strip()] if isinstance(new_plan_raw, list) else []
    )
    reason = str(data.get("reason", "")).strip()
    final_response = str(data.get("final_response", "")).strip()

    # 达到上限时强制收官：即使模型输出 continue，也必须生成报告结束，防止死循环
    force_finish = reached_limit and action != "finish"

    if action == "finish" or force_finish:
        if not final_response:
            # 模型未提供报告时的兜底：用账本事实拼装一份简报，保证 final_response 非空
            final_response = (
                "【最终申办报告（兜底生成）】\n"
                + "\n".join(f"- {step}：{result}" for step, result in past_steps)
                + ("\n\n（已达到最大步数上限，流程自动收官。）" if force_finish else "")
            )
        print(f"  决策：finish（{reason or '所有必要核查已完成'}）")
        return {"action": "finish", "plan": [], "final_response": final_response}

    # action == 'continue'：动态更新剩余计划
    if not new_plan:
        # 模型未给出新计划 → 沿用原剩余计划；若原剩余计划也为空，则视为完成并兜底生成报告
        if remaining_plan:
            new_plan = list(remaining_plan)
            print("  决策：continue（模型未给出新计划，沿用原剩余计划）")
        else:
            fallback = (
                "【最终申办报告（兜底生成）】\n"
                + "\n".join(f"- {step}：{result}" for step, result in past_steps)
            )
            print("  决策：finish（剩余计划为空，自动收官）")
            return {"action": "finish", "plan": [], "final_response": fallback}

    # 打印重规划日志：让用户在终端直观看到计划是如何被动态纠偏的
    print(f"  决策：continue —— {reason or '继续执行剩余计划'}")
    if new_plan != list(remaining_plan):
        print("  ★ 检测到计划被动态改写（Replanning）：")
        for idx, step in enumerate(remaining_plan, start=1):
            print(f"      原计划 {idx}. {step}")
        print("      -------------------------- 改写为 --------------------------")
        for idx, step in enumerate(new_plan, start=1):
            print(f"      新计划 {idx}. {step}")
    else:
        print("  计划保持不变，继续执行。")

    return {"action": "continue", "plan": new_plan}


def should_continue(state: PlanExecuteState) -> str:
    """
    条件路由：Replanner 之后判断走向。
      - final_response 非空（已生成最终报告）或 plan 为空 → END
      - 否则 → 回到 executor 继续攻克下一个步骤
    """
    if state.get("final_response") or not state.get("plan"):
        return END
    return "executor"


# ==============================================================================
# 六、图组装与编译
# ==============================================================================
def build_graph():
    """
    组装状态图：
        START -> planner -> executor -> replanner -> (should_continue) -> executor / END
    无需挂载外部数据库或检查点，开箱即运行。
    """
    graph = StateGraph(PlanExecuteState)
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("replanner", replanner_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "executor")
    graph.add_edge("executor", "replanner")
    graph.add_conditional_edges("replanner", should_continue, {"executor": "executor", END: END})
    return graph.compile()


# ==============================================================================
# 七、运行入口
# ==============================================================================
def main() -> None:
    """以"国家奖学金 + 跨校区 AI 实验室准入"的复合目标为例，完整跑一遍 Plan-and-Execute 流程。"""
    objective = (
        "我是学号 2021001 的学生，想申请国家奖学金并办理跨校区 AI 创新实验室准入，"
        "请帮我核查我的档案与绩点是否达标，若某项不达标请自动帮我调整为最合适的替代奖学金方案，"
        "最后给出完整申办指南。"
    )

    app = build_graph()

    # 初始状态：目标已给出，计划为空，账本为空，计数器归零，报告为空
    initial_state: PlanExecuteState = {
        "objective": objective,
        "plan": [],
        "past_steps": [],
        "step_count": 0,
        "final_response": "",
    }

    print("#" * 78)
    print("#  第 14 课：Plan-and-Execute 智能体启动")
    print(f"#  模型：{MODEL_NAME}")
    print(f"#  总目标：{objective}")
    print("#" * 78)

    # 本地镜像：用于在终端展示"当前计划"的演变轨迹（updates 模式下每次只拿到节点增量）
    plan_mirror: list[str] = []
    final_response = ""

    # stream_mode='updates'：每个节点执行完立即 yield {节点名: 该节点返回的状态增量}
    for update in app.stream(initial_state, stream_mode="updates"):
        for node_name, delta in update.items():
            _print_section(
                f"[状态图更新] 节点 {node_name} 返回增量",
                [f"{key}: {value}" for key, value in delta.items()],
            )

            if node_name == "planner" and "plan" in delta:
                plan_mirror = list(delta["plan"])
            elif node_name == "executor":
                if plan_mirror:
                    plan_mirror = plan_mirror[1:]  # 当前焦点步骤已被消化
            elif node_name == "replanner" and "plan" in delta:
                plan_mirror = list(delta["plan"])
                if delta.get("final_response"):
                    final_response = delta["final_response"]

            print(f"  >> 当前剩余计划轨迹：{plan_mirror if plan_mirror else '（空，即将收官）'}")

    _print_section(
        "最终交付报告",
        [
            final_response
            or "（未生成最终报告，请查看上方各工位日志排查。）"
        ],
    )


if __name__ == "__main__":
    main()
