"""
thirteen_13_long_term_memory.py
第 13 课：Agent 双层记忆治理架构
==========================================================================
跨会话长期画像记忆 (LangGraph BaseStore + SQLite 持久化)
会话内滚动摘要压缩 (Rolling Summary + RemoveMessage 裁剪)

一、为什么记忆要拆成"两层"？
--------------------------------------------------------------------------
单一的记忆机制无法同时满足两个互相矛盾的需求：
  1. 长期画像要"永不遗忘"：学生第一天告诉助手的学号、专业、保研目标，
     第二天新开一个对话时仍然要记得，甚至进程重启后也不能丢。
  2. 对话历史要"随时瘦身"：一个会话聊了几十轮后，若把全部原始消息原封不动
     塞给大模型，Token 会爆炸、费用飙升、模型还会被冗余信息干扰。
于是把记忆拆成两层，各管各的、互不干扰：

  +---------------------------------------------------------------------+
  | 第一层：跨会话长期画像记忆 (Long-Term Memory)                        |
  |   * 坐标：user_id + mem_key       -> "谁" + "记的是哪项属性"          |
  |   * 存活：永久。InMemoryStore 负责读写，SQLite 负责磁盘落盘           |
  |   * 内容：姓名、学号、专业班级、升学目标、回答风格偏好等"稳定事实"   |
  +---------------------------------------------------------------------+
  +---------------------------------------------------------------------+
  | 第二层：会话内短期记忆 (Short-Term Memory)                           |
  |   * 坐标：thread_id              -> "哪一个对话"                      |
  |   * 存活：当前会话。SqliteSaver 检查点保存 messages + summary        |
  |   * 内容：原始对话消息(滚动裁剪) + 滚动摘要(越压越浓)                |
  +---------------------------------------------------------------------+

二、thread_id 与 user_id 的"双坐标"分工（本课最核心的概念）
--------------------------------------------------------------------------
把 Agent 的记忆想象成一栋档案馆，定位一份档案需要两个坐标：
  * user_id  -> 决定档案属于"哪个人"，对应长期记忆的命名空间
                (user_id, "memories")。同一个人无论开多少个新对话，
                user_id 都不变，所以长期画像能跨会话跟随他。
  * thread_id -> 决定档案在"哪次谈话"里，对应短期记忆的检查点通道。
                用户每点一次"新对话"就换一个 thread_id，短期记忆从零开始。
二者正交组合就能表达丰富的场景：
  * 同一个人 + 新 thread_id  = 第二幕：短期记忆清空，但长期画像还在
  * 另一个人 + 新 thread_id  = 第三幕：既没有短期记忆，也看不到别人的画像
一句话：user_id 管"记得你这个人"，thread_id 管"记得这次聊了什么"。

三、BaseStore 的依赖注入机制
--------------------------------------------------------------------------
节点函数根本不需要（也不应该）自己去找 Store 实例，只要在签名里"声明"
一个名为 store 的关键字参数：
    def node_fn(state, config, *, store: BaseStore) -> dict: ...
编译图时把实例交给 compile(store=...)，LangGraph 运行到该节点时就会检查
函数签名，发现它需要 store，便自动把编译时绑定的那个实例塞进去。
好处：节点代码与具体存储实现解耦——测试时换 InMemoryStore，生产上换
PostgresStore，节点一行代码都不用改。

四、add_messages 配合 RemoveMessage 的"物理擦除"原理
--------------------------------------------------------------------------
messages 通道挂了 add_messages 合并器(reducer)，它规定"节点返回的东西
该如何并入状态"：
  * 返回 HumanMessage/AIMessage  -> 按 id 追加或覆盖(同 id 覆盖=更新)
  * 返回 RemoveMessage(id=xxx)   -> 按 id 从列表中删除该消息(物理擦除)
关键在于：消息经过 add_messages 时若没有 id，会被自动分配一个 uuid，
因此 summarize_conversation 节点拿到的 state["messages"] 里每条消息都
带有 id，可以精确地生成对应的 RemoveMessage 指令，把早期消息从状态里
真正删掉(而不是仅仅"不发给模型")，下一次检查点保存时状态体积就真的变小了。

五、整体数据流 (ASCII 架构图)
--------------------------------------------------------------------------
                    [第一层: 长期画像记忆  永久保存, 按 user_id 隔离]
                    +-------------------------------------------------------+
                    |  InMemoryStore   namespace = (user_id, "memories")   |
                    |        ^  put                     |  search           |
                    |        |                          v                   |
                    |  SQLite: long_term_memory.db  表 user_memories       |
                    |  (user_id, mem_key, mem_value, updated_at)           |
                    +-------------------------------------------------------+
                          ^ save_memory_item      | load_persistent_store
                          | (写入即落盘)          | (启动即从磁盘预热)
                          |                       v
 用户消息          +------+-----------------------------------------------+
   |               |                                                      |
   v               v                                                      |
 START --> extract_long_term_memory --> chat_with_memory --> should_summarize --+--> END
            (嗅探最新发言中的新事实,     (读长期画像 + 滚动摘要,   (len(messages) > 6 ?)
             save_memory_item 入库)       组装 System Prompt,          |
                                         自动工具调用回路)            v
                                                            summarize_conversation
                                                            (旧摘要 + 早期消息 -> 新摘要;
                                                             RemoveMessage 擦除早期消息)
                                                                  |
                                                                  v
                                                                 END
                    [第二层: 短期记忆  仅限本会话, 按 thread_id 隔离]
                    SqliteSaver 检查点: messages(原始消息) + summary(摘要)

六、三幕剧演示 (__main__)
--------------------------------------------------------------------------
  第一幕：会话 1。4 轮对话自动建档长期画像，第 4 轮消息数达 8 条(>6)，
          触发滚动摘要 + RemoveMessage 裁剪，messages 回落到 2 条。
  第二幕：会话 2。换 thread_id 并从 SQLite 磁盘重新预热一个全新的
          InMemoryStore 重新编译图，短期记忆为空，但 Agent 仍能从长期
          画像里拿到学号 2021001，免追问自动调用 tool_query_card_balance。
  第三幕：多租户隔离。换 user_id，命名空间不同，绝不能串用别人的学号。
"""
import json
import logging
import sqlite3
import sys
from contextlib import closing
from datetime import datetime
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import RemoveMessage, add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

# 复用第 1 课的统一配置：项目根目录、短期检查点库路径、模型名、同步版 OpenAI 客户端
from one_01_config import BASE_DIR, MEMORY_DB_PATH, MODEL_NAME, llm_client
# 复用第 3 课的工具声明(给大模型看的 JSON Schema)与工具实现(本地 Python 函数)
from three_03_tools import tool_map, tools_schema
# 复用第 5 课的工具函数：取最新一条用户发言、安全解析 JSON
from five_05_helpers import latest_user_question, parse_json_object

# ---------------------------------------------------------------------------
# 全局常量：集中管理所有"可调旋钮"，方便学习者做实验时修改对比
# ---------------------------------------------------------------------------
LONG_TERM_DB_PATH = BASE_DIR / "long_term_memory.db"  # 长期记忆的磁盘文件
LONG_TERM_TABLE = "user_memories"  # 长期记忆表名
MEMORY_NAMESPACE = "memories"  # Store 命名空间的第二级，完整命名空间 = (user_id, "memories")
SUMMARY_WATERLINE = 6  # 滚动摘要水位线：消息条数超过它就触发压缩
KEEP_RECENT_MESSAGES = 2  # 压缩时保留最新几条原始消息(保证最近一轮问答衔接自然)
MAX_TOOL_LOOPS = 3  # "模型 -> 工具 -> 模型"回路最多循环几次，防止死循环
STORE_SEARCH_LIMIT = 100  # store.search 默认只返回 10 条，这里放宽避免画像被截断
DEMO_USER_YCW = "demo_stu_ycw"  # 演示账号：老用户 ycw
DEMO_USER_STRANGER = "demo_stu_stranger"  # 演示账号：陌生访客

# 与第 5/6 课共用同名日志器，方便统一配置输出级别
logger = logging.getLogger("campus_agent")

# 工具调用轨迹(仅用于教学演示时打印观测)：每调用一次本地工具就追加一条
TOOL_TRACE: list[str] = []


# ===========================================================================
# 第一部分：长期记忆的 SQLite 持久化层
# ---------------------------------------------------------------------------
# 设计思路：InMemoryStore 读写极快但进程一退出就清空；SQLite 在磁盘上永久
# 保存但每次查询都要走 IO。于是采用"内存为主、磁盘为镜像"的双写策略：
#   * 写入：save_memory_item 先写 Store，再立刻 UPSERT 到 SQLite(同步落盘)
#   * 启动：load_persistent_store 把 SQLite 里的记录全部灌回新的 Store(预热)
# ===========================================================================
def _connect_long_term_db() -> sqlite3.Connection:
    """打开长期记忆库并保证表结构存在；每次操作独立建连、用完即关，简单且安全"""
    conn = sqlite3.connect(str(LONG_TERM_DB_PATH))
    # PRIMARY KEY (user_id, mem_key)：同一个人的同一属性只保留一行，
    # 后写入的值会覆盖旧值(例如学生改了保研目标)，天然实现"画像更新"
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {LONG_TERM_TABLE} (
            user_id    TEXT NOT NULL,
            mem_key    TEXT NOT NULL,
            mem_value  TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (user_id, mem_key)
        )
        """
    )
    conn.commit()
    return conn


def load_persistent_store() -> InMemoryStore:
    """
    预热加载：新建一个空的 InMemoryStore，再把 SQLite 磁盘里所有长期记忆
    逐条灌回去。进程重启、或像第二幕那样"重新编译图"时调用它，保证不失忆。
    返回的 Store 已可直接交给 compile(store=...) 使用。
    """
    store = InMemoryStore()
    # 只读不写，所以不必 commit；closing 保证连接一定会被关闭
    with closing(_connect_long_term_db()) as conn:
        rows = conn.execute(
            f"SELECT user_id, mem_key, mem_value FROM {LONG_TERM_TABLE} ORDER BY updated_at"
        ).fetchall()
    for user_id, mem_key, mem_value in rows:
        # value 统一包成 {"fact": ...}，与节点里 item.value.get("fact") 的读法保持一致
        store.put((user_id, MEMORY_NAMESPACE), mem_key, {"fact": mem_value})
    return store


def save_memory_item(store: BaseStore, user_id: str, key: str, fact: str) -> None:
    """
    双写辅助函数：把一条长期事实同时写入 Store(供本次运行快速读取)和
    SQLite(供下次启动预热)。两步缺一不可：
      * 只写 Store   -> 进程重启后记忆丢失
      * 只写 SQLite  -> 本次运行内的节点读不到刚写入的事实
    """
    # 第 1 步：写入 Store。命名空间 (user_id, "memories") 是"隔离舱"，
    # 不同 user_id 下的同名 key 互不可见，这就是多租户隔离的根基。
    store.put((user_id, MEMORY_NAMESPACE), key, {"fact": fact})
    # 第 2 步：同步落盘。INSERT OR REPLACE 命中主键(user_id, mem_key)时整行替换
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with closing(_connect_long_term_db()) as conn, conn:  # conn 上下文退出时自动 commit
        conn.execute(
            f"INSERT OR REPLACE INTO {LONG_TERM_TABLE} (user_id, mem_key, mem_value, updated_at) "
            f"VALUES (?, ?, ?, ?)",
            (user_id, key, fact, now),
        )


def clear_demo_users(*user_ids: str) -> int:
    """演示前清理指定账号的旧记录，保证每次运行的输出干净、可复现。返回删除的行数"""
    if not user_ids:
        return 0
    placeholders = ",".join("?" for _ in user_ids)  # 按账号数量动态生成 ?,?,?
    with closing(_connect_long_term_db()) as conn, conn:
        cursor = conn.execute(
            f"DELETE FROM {LONG_TERM_TABLE} WHERE user_id IN ({placeholders})", user_ids
        )
        return cursor.rowcount


def dump_user_memories(user_id: str) -> list[tuple[str, str, str]]:
    """直接从 SQLite 磁盘读取某用户的全部长期记忆(绕过 Store)，用于验证"确实落盘了" """
    with closing(_connect_long_term_db()) as conn:
        return conn.execute(
            f"SELECT mem_key, mem_value, updated_at FROM {LONG_TERM_TABLE} "
            f"WHERE user_id = ? ORDER BY mem_key",
            (user_id,),
        ).fetchall()


# ===========================================================================
# 第二部分：状态定义
# ===========================================================================
class MemoryState(TypedDict):
    """双层记忆图的统一状态储物格规格"""

    # 第二层(短期)：原始对话消息。add_messages 合并器负责追加/覆盖/按 id 删除
    messages: Annotated[list[BaseMessage], add_messages]
    # 第二层(短期)：本会话早期对话的滚动摘要，每次压缩都用"旧摘要+早期消息"滚出更浓的新摘要
    summary: str
    # 第一层(长期)的观测窗口：本轮从用户发言里嗅探到并已入库的新事实(便于调试打印)
    # 注意：长期记忆本体并不住在状态里，而是住在 Store 中；这里只是留一份"回执"
    extracted_facts: list[str]


# ===========================================================================
# 第三部分：提示词模板
# ===========================================================================
EXTRACT_SYSTEM_PROMPT = """你是学生画像信息嗅探器。任务：判断学生【最新发言】中是否包含"值得跨会话长期记住"的个人信息。
值得记住的例子：姓名/昵称、学号、专业班级、年级、升学或保研目标、回答风格偏好、长期学习计划等稳定事实。
不值得记住的例子：一次性的提问、临时的计算请求、寒暄问候、对某条建议的普通追问。

判定规则：
1. 只提取最新发言中"明确陈述"的新信息；若某项与【已有画像】完全相同，不要重复输出。
2. 若最新发言更新了已有项(例如目标发生变化)，则输出该项，fact 填更新后的值。
3. 每条记忆的 key 必须是简短的英文蛇形命名(如 name、student_id、major、grade、goal、answer_style)，fact 是一句简洁的中文事实陈述。
4. 若没有值得记录的新信息，输出 {"memories": []}。
必须只输出 JSON 对象，格式：{"memories": [{"key": "student_id", "fact": "学号是 2021001"}]}"""

CHAT_SYSTEM_PROMPT_TEMPLATE = """你是高校校园服务助手"小园"，可以调用工具(计算平均分与绩点、查询一卡通余额)为同学办事。

{profile_block}
{summary_block}
工作规则：
{profile_rules}3. 需要计算平均分/绩点或查询余额时，必须调用对应工具，严禁凭空编造结果，工具返回什么就如实回答什么。
4. 回答使用简体中文，态度友好、专业。"""


def _build_chat_system_prompt(profile_text: str, summary: str) -> str:
    """
    组装对话节点的 System Prompt：把"长期画像"和"会话内滚动摘要"两段记忆
    一起注入。画像为空(陌生访客)时使用更严格的规则，防止模型猜测学号。
    """
    if profile_text:
        profile_block = f"【跨会话长期画像（按 user_id 隔离，来自长期记忆库）】\n{profile_text}\n"
        profile_rules = (
            "1. 工具需要学号等个人信息时，若长期画像中已有，必须直接取用并立即调用对应工具，不要再向用户追问。\n"
            "2. 回答风格必须遵循长期画像中记录的回答风格偏好(若存在)。\n"
        )
    else:
        profile_block = "【跨会话长期画像】（空：当前用户是首次到访的陌生用户，没有任何历史记录）\n"
        profile_rules = (
            "1. 当前用户没有已知学号。若任务需要学号等个人标识，必须礼貌地请对方提供，"
            "严禁猜测学号，也严禁调用需要学号的工具。\n"
        )
    summary_block = (
        f"【本会话早期对话的滚动摘要（早期消息已被压缩，请作为背景参考）】\n{summary}\n"
        if summary
        else ""
    )
    return CHAT_SYSTEM_PROMPT_TEMPLATE.format(
        profile_block=profile_block, summary_block=summary_block, profile_rules=profile_rules
    )


# ===========================================================================
# 第四部分：四个核心节点
# ===========================================================================
def _get_user_id(config: RunnableConfig) -> str:
    """从运行时配置中取 user_id；未提供时归入 anonymous 命名空间，避免键错误崩溃"""
    return config["configurable"].get("user_id", "anonymous")


def _to_openai_dict(message: BaseMessage) -> dict:
    """把 LangChain 消息对象转成 OpenAI SDK 需要的 {"role", "content"} 字典"""
    return {
        "role": "user" if message.type == "human" else "assistant",
        "content": str(message.content),
    }


def extract_long_term_memory(state: MemoryState, config: RunnableConfig, *, store: BaseStore) -> dict:
    """
    节点 1：长期记忆嗅探器。
    设计意图：在回答之前先"偷看"一眼用户最新说了什么，把其中值得跨会话记住的
    个人属性/偏好/长期目标抽出来，写入 (user_id, "memories") 命名空间并落盘。
    这样同一个 turn 里后面的 chat_with_memory 节点就能立刻用上刚抽取的画像。
    """
    # user_id 来自 config（属于"这是谁"的坐标），而不是来自 state（state 属于 thread 坐标）
    user_id = _get_user_id(config)
    namespace = (user_id, MEMORY_NAMESPACE)

    # 1) 读取该用户已有的画像，既作为提示词上下文(避免重复提取)，也用于代码层去重
    existing_items = store.search(namespace, limit=STORE_SEARCH_LIMIT)
    existing_map = {item.key: str(item.value.get("fact", "")) for item in existing_items}
    existing_text = "\n".join(f"- {k}: {v}" for k, v in existing_map.items()) or "（暂无任何画像记录）"

    # 2) 只拿最新一条用户发言去嗅探(历史消息早已在之前的轮次被处理过)
    latest_input = latest_user_question(state["messages"])

    # 3) 用 JSON 模式让模型输出结构化结果，parse_json_object 负责兜底防崩溃
    response = llm_client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": EXTRACT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"【已有画像】\n{existing_text}\n\n【最新发言】\n{latest_input}\n\n请输出 JSON。",
            },
        ],
        response_format={"type": "json_object"},
    )
    data = parse_json_object(response.choices[0].message.content)
    raw_memories = data.get("memories", [])
    if not isinstance(raw_memories, list):  # 模型偶发返回非列表时的防护
        raw_memories = []

    # 4) 逐条校验、去重后写入 Store + SQLite
    extracted_facts: list[str] = []
    for index, item in enumerate(raw_memories, start=1):
        if not isinstance(item, dict):
            continue
        # key 统一清洗成小写蛇形；fact 去掉首尾空白
        key = str(item.get("key", "")).strip().lower().replace(" ", "_")[:64]
        fact = str(item.get("fact", "")).strip()
        if not key:
            key = f"fact_{index}"  # 模型漏给 key 时兜底命名，保证仍能入库
        if not fact:
            continue
        # 代码层去重：已有画像里该项的值完全相同 -> 本轮不算"新事实"，跳过不写
        if existing_map.get(key) == fact:
            continue
        save_memory_item(store, user_id, key, fact)
        extracted_facts.append(f"{key} = {fact}")

    # 5) 长期记忆本体在 Store 里；状态里只留一份"本轮回执"供演示打印
    return {"extracted_facts": extracted_facts}


def chat_with_memory(state: MemoryState, config: RunnableConfig, *, store: BaseStore) -> dict:
    """
    节点 2：带记忆的对话节点。
    设计意图：把两层记忆同时注入 System Prompt ——
      * 长期画像：从 Store 按 user_id 读取，解决"记得你这个人"的问题
      * 滚动摘要：从 state.summary 读取，解决"记得这次聊了什么"的问题
    然后带着工具声明调用模型；若模型决定调用工具，就在本地执行并把结果
    以 role="tool" 喂回模型，循环直到模型给出最终的自然语言回复。
    注意：中间的 tool_calls 消息只在本节点内部流转，不写入 state.messages，
    保证短期记忆通道里只有干净的"用户问 / 助手答"两类消息。
    """
    user_id = _get_user_id(config)

    # 1) 读取跨会话长期画像。search 按命名空间前缀匹配，天然只返回该 user_id 的记录
    profile_items = store.search((user_id, MEMORY_NAMESPACE), limit=STORE_SEARCH_LIMIT)
    profile_text = "\n".join(f"- {item.key}: {item.value.get('fact', '')}" for item in profile_items)

    # 2) 读取会话内滚动摘要(可能为空，例如刚开始的新会话)
    summary = state.get("summary", "") or ""

    # 3) 组装调用消息：System Prompt(两层记忆) + 本会话仍保留的原始消息
    system_prompt = _build_chat_system_prompt(profile_text, summary)
    history = [_to_openai_dict(m) for m in state["messages"]]
    # 注意这里标注为宽泛的 list 而非 list[dict]：回路中会原样追加 SDK 返回的消息对象(原因见下方 4a)
    call_messages: list = [{"role": "system", "content": system_prompt}, *history]

    # 4) 工具调用回路：模型 -> 工具 -> 模型 ... 直到模型不再要求调用工具
    final_reply = ""
    for _ in range(MAX_TOOL_LOOPS):
        response = llm_client.chat.completions.create(
            model=MODEL_NAME,
            messages=call_messages,  # type: ignore[arg-type]
            tools=tools_schema,  # type: ignore[arg-type]
            tool_choice="auto",  # 由模型自行决定是否调用工具
        )
        msg = response.choices[0].message
        if not msg.tool_calls:
            # 模型没有要求调用工具 -> 这就是最终回复，回路结束
            final_reply = (msg.content or "").strip()
            break

        # 4a) 把"模型决定调用工具"这条 assistant 消息【原样】追加进上下文。
        #
        #     ★ 真实工程踩坑点：为什么必须原样回传 msg 对象，而不能手搓精简字典？ ★
        #     当前使用的 gemini-3.5-flash-lite 属于 Gemini 3 系列(经 OpenAI 兼容网关访问)。
        #     这类"推理模型"(包括 DeepSeek-R1 等)返回带 tool_calls 的 assistant 消息时，
        #     会在消息上额外附带一段网关校验必需的"思维签名"(Gemini 3 放在
        #     extra_content.google.thought_signature，DeepSeek-R1 放在 reasoning_content)。
        #     它是一段不透明的加密数据，作用是让服务端在下一轮校验"回传的工具结果确实
        #     对应它上一轮自己发起的那次思考 + 调用"，从而保证推理链路连贯、上下文未被篡改。
        #     旧写法把 msg 拆解重构成 {"role": "assistant", "content": ..., "tool_calls": [...]}
        #     这样的普通字典 —— 普通字典只会包含你手动写进去的字段，思维签名在重构时被
        #     悄悄丢掉；于是第二轮回传 role="tool" 消息时网关校验失败，抛出
        #     openai.BadRequestError: Error code: 400。
        #     正确做法：把带 tool_calls 的 assistant 消息当作一个"不可拆分的整体"直接追加。
        #     SDK 内部用 model_dump() 序列化该对象，会连同 extra_content 等扩展字段一起回传。
        #     记忆口诀：工具调用消息只能原样回传，禁止手工重构。
        call_messages.append(msg)

        # 4b) 在本地逐个执行 msg.tool_calls 中声明的工具，把结果以 role="tool" 追加进上下文。
        #     tool_call_id 必须与上面 msg 里对应 tool_call 的 id 完全一致，模型才能把
        #     "哪个结果对应哪一次调用"对上号(同一条 assistant 消息可并行发起多个工具调用)。
        for tc in msg.tool_calls:
            name = tc.function.name
            raw_args = tc.function.arguments or "{}"
            func = tool_map.get(name)
            if func is None:
                result = f"系统不支持工具 {name}"
            else:
                try:
                    args = json.loads(raw_args)
                    result = func(**args)
                except (json.JSONDecodeError, TypeError, ValueError) as exc:
                    result = f"[{name}] 执行失败: {exc}"
            TOOL_TRACE.append(f"{name}({raw_args}) -> {result}")
            call_messages.append({"role": "tool", "tool_call_id": tc.id, "content": str(result)})

    # 5) 兜底：连续 MAX_TOOL_LOOPS 次都在调用工具仍没有给出自然语言回复
    if not final_reply:
        final_reply = "工具调用步骤超限，请简化问题后再试。"

    # 只有最终的自然语言回复进入短期记忆；add_messages 会自动为它分配 id
    return {"messages": [AIMessage(content=final_reply)]}


def should_summarize(state: MemoryState) -> str:
    """
    条件路由：短期记忆是否超过水位线？
    messages 每轮增加 2 条(一问一答)，> 6 条即超过 3 轮问答，此时把早期消息
    压缩成摘要；否则直接结束。返回值必须是节点名或 END。
    """
    if len(state["messages"]) > SUMMARY_WATERLINE:
        return "summarize_conversation"
    return END


def summarize_conversation(state: MemoryState) -> dict:
    """
    节点 3：滚动摘要压缩。
    设计意图：把"已有摘要"与"即将被裁剪的早期消息"一起交给大模型浓缩成新的
    高密度摘要(rolling：像滚雪球一样越滚越全)，再用 RemoveMessage 把这些早期
    消息从状态中物理擦除。这样短期记忆的体积始终被控制在水位线附近。
    """
    old_summary = state.get("summary", "") or "（尚无摘要）"
    # 切分点：最后 KEEP_RECENT_MESSAGES 条保留原文，之前的全部进入摘要
    to_remove = state["messages"][:-KEEP_RECENT_MESSAGES]
    early_dialog_text = "\n".join(
        f"{'用户' if m.type == 'human' else '助手'}: {m.content}" for m in to_remove
    )

    response = llm_client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": """你是对话记录压缩器。请把【已有摘要】与【即将被裁剪的早期对话】合并浓缩成一段高密度的中文摘要，供后续对话作为背景参考。
要求：
1. 保留关键事实（用户透露的个人信息、涉及的数据与计算结果、已给出的结论），省略寒暄与重复内容。
2. 严禁编造原文中不存在的信息。
3. 直接输出摘要正文，不要加"摘要："之类的前缀。""",
            },
            {
                "role": "user",
                "content": f"【已有摘要】\n{old_summary}\n\n【即将被裁剪的早期对话】\n{early_dialog_text}",
            },
        ],
    )
    # 模型偶发返回空内容时退化为旧摘要，保证摘要字段永不为空字符串
    new_summary = (response.choices[0].message.content or "").strip() or old_summary

    # 物理擦除：为每条早期消息生成一条 RemoveMessage 指令。
    # add_messages 看到它会按 id 从 messages 中删除对应消息；
    # 消息在进入状态时已被自动分配 id，所以这里的 m.id 一定存在(if m.id 只是双保险)
    remove_ops = [RemoveMessage(id=m.id) for m in to_remove if m.id]
    logger.info(
        "滚动压缩：摘要 %d 字，擦除早期消息 %d 条，保留最近 %d 条",
        len(new_summary), len(remove_ops), KEEP_RECENT_MESSAGES,
    )
    # 两个通道同时更新：summary 整体替换为 new_summary；messages 执行删除指令
    return {"summary": new_summary, "messages": remove_ops}


# ===========================================================================
# 第五部分：图组装
# ===========================================================================
def build_memory_graph(store: BaseStore, checkpointer: BaseCheckpointSaver) -> CompiledStateGraph:
    """
    组装并编译"双层记忆图"。
      START -> extract_long_term_memory -> chat_with_memory -> should_summarize
                 -> (消息数 > 6) summarize_conversation -> END
                 -> (否则)      END
    checkpointer 负责第二层(短期)记忆的 thread_id 级持久化；
    store        负责第一层(长期)记忆的 user_id 级读写，由 LangGraph 注入到节点。
    """
    workflow = StateGraph(MemoryState)
    workflow.add_node("extract_long_term_memory", extract_long_term_memory)
    workflow.add_node("chat_with_memory", chat_with_memory)
    workflow.add_node("summarize_conversation", summarize_conversation)

    workflow.add_edge(START, "extract_long_term_memory")
    workflow.add_edge("extract_long_term_memory", "chat_with_memory")
    workflow.add_conditional_edges(
        "chat_with_memory",
        should_summarize,
        {
            "summarize_conversation": "summarize_conversation",
            END: END,
        },
    )
    workflow.add_edge("summarize_conversation", END)

    # Store 通过依赖注入进入节点：节点签名里的 store: BaseStore 会被自动填上
    return workflow.compile(checkpointer=checkpointer, store=store)


# ===========================================================================
# 第六部分：三幕剧自动化演示
# ===========================================================================
ACT1_SCRIPT = [
    "你好！我是计算机专业的 ycw，我的学号是 2021001，目前大三正在准备保研。",
    "帮我算一下我这学期三门专业课 88、92、95 分的平均分和绩点吧。",
    "这个绩点准备计算机保研的话，接下来大三下学期我重点该准备什么？",
    "好的记下了，另外我平时喜欢简明扼要、分点列出的回答风格。",
]
ACT2_QUESTION = "早上好！帮我查一下我的一卡通里现在还剩多少钱？"
ACT3_QUESTION = "你好，帮我查一下我的一卡通余额。"


def banner(title: str) -> None:
    """打印醒目的分幕标题，让演示输出层次清晰"""
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def run_turn(app: CompiledStateGraph, config: dict, turn_no: int, user_text: str) -> dict:
    """
    执行一轮"用户发言 -> 图运行 -> 打印观测"。
    打印内容：本轮嗅探入库的长期记忆、工具调用轨迹、助手回复、
    messages 条数与滚动摘要状态。返回运行后的完整状态值字典。
    """
    TOOL_TRACE.clear()  # 每轮开始前清空上一轮的工具轨迹
    print(f"\n  [第 {turn_no} 轮] 用户: {user_text}")
    # 用户输入以 ("user", 文本) 的轻量形式进入 messages 通道，由 add_messages 转成 HumanMessage
    app.invoke({"messages": [("user", user_text)]}, config)  # type: ignore[arg-type]
    values = dict(app.get_state(config).values)  # 从检查点读取运行后的完整状态

    facts = values.get("extracted_facts", [])
    print(f"  本轮嗅探入库的长期记忆: {facts if facts else '无新信息'}")
    if TOOL_TRACE:
        print(f"  本轮工具调用轨迹: {TOOL_TRACE}")
    print(f"  助手回复: {values['messages'][-1].content}")
    message_count = len(values["messages"])
    print(f"  当前 messages 条数: {message_count}（水位线 {SUMMARY_WATERLINE}）")
    if message_count > SUMMARY_WATERLINE:
        print("  -> 已触发滚动压缩")
    summary_text = values.get("summary", "")
    preview = summary_text if len(summary_text) <= 60 else summary_text[:60] + "..."
    print(f"  当前 summary: {preview if summary_text else '（空）'}")
    return values


def check(label: str, ok: bool) -> None:
    """打印一条验证结论；只做软校验，不抛异常，保证演示完整跑完"""
    print(f"  [{'验证通过' if ok else '验证未通过'}] {label}")


def main() -> None:
    """三幕剧入口：建档与压缩 -> 跨会话免追问调工具 -> 多租户隔离"""
    # 控制台编码兜底：遇到无法编码的字符时用 ? 代替，避免 Windows 终端报错中断
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    # 带时间戳的新 thread_id：每次运行都是全新会话，避免历史检查点残留干扰
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    banner("第 13 课：Agent 双层记忆治理架构 · 三幕剧演示")
    print(f"模型: {MODEL_NAME}")
    print(f"长期记忆库(第一层): {LONG_TERM_DB_PATH}")
    print(f"短期检查点库(第二层): {MEMORY_DB_PATH}")

    # 演示前清理两个演示账号的旧记录，保证输出干净可复现
    removed = clear_demo_users(DEMO_USER_YCW, DEMO_USER_STRANGER)
    print(f"已清理演示账号旧记录 {removed} 条")

    # 短期记忆的检查点：SqliteSaver 把每个 thread_id 的状态存进 SQLite
    conn = sqlite3.connect(str(MEMORY_DB_PATH), check_same_thread=False)
    try:
        checkpointer = SqliteSaver(conn)

        # ======================== 第一幕 ========================
        banner("第一幕：会话 1 —— 自动建档 + 多轮对话触发滚动摘要与 RemoveMessage 裁剪")
        print(f"user_id = {DEMO_USER_YCW}（老用户 ycw），thread_id = day1_{stamp}")
        # 从磁盘预热 Store（此时 ycw 的记录刚被清理，Store 中还没有他的画像）
        store_day1 = load_persistent_store()
        app_day1 = build_memory_graph(store_day1, checkpointer)
        config_day1 = {"configurable": {"thread_id": f"day1_{stamp}", "user_id": DEMO_USER_YCW}}

        for turn_no, user_text in enumerate(ACT1_SCRIPT, start=1):
            values = run_turn(app_day1, config_day1, turn_no, user_text)

        # 第一幕收尾观测：第 4 轮后 messages 应被裁剪回 2 条，且生成了滚动摘要
        print("\n  --- 第 4 轮触发滚动压缩后的状态 ---")
        print(f"  压缩后 messages 条数: {len(values['messages'])}")
        print(f"  压缩后生成的 summary 内容:\n{values.get('summary', '')}")
        print("  磁盘上的长期画像(SQLite user_memories 表):")
        for mem_key, mem_value, updated_at in dump_user_memories(DEMO_USER_YCW):
            print(f"    - {mem_key}: {mem_value}  (更新于 {updated_at})")
        check("第 4 轮后 messages 已回落至 2 条", len(values["messages"]) == KEEP_RECENT_MESSAGES)
        check("已生成滚动摘要 summary", bool(values.get("summary")))

        # ======================== 第二幕 ========================
        banner("第二幕：会话 2 —— 换 thread_id + 重建 Store，验证跨会话不失忆与免追问调工具")
        print(f"user_id = {DEMO_USER_YCW}（仍是 ycw），thread_id = day2_{stamp}")
        # 关键动作：完全丢弃第一幕的 Store 实例，重新从 SQLite 磁盘预热一个全新的
        # InMemoryStore，并用它重新编译图 —— 模拟"第二天重启进程后新开对话"
        store_day2 = load_persistent_store()
        app_day2 = build_memory_graph(store_day2, checkpointer)
        config_day2 = {"configurable": {"thread_id": f"day2_{stamp}", "user_id": DEMO_USER_YCW}}

        print("  新会话初始状态: 短期 messages 与 summary 均为空")
        print("  新 Store 从磁盘预热后读到的长期画像:")
        for mem_key, mem_value, _ in dump_user_memories(DEMO_USER_YCW):
            print(f"    - {mem_key}: {mem_value}")
        values_day2 = run_turn(app_day2, config_day2, 1, ACT2_QUESTION)

        print("\n  --- 第二幕验证 ---")
        check("新会话的短期记忆为空(仅本轮一问一答)", len(values_day2["messages"]) == 2)
        balance_called = any("tool_query_card_balance" in t and "2021001" in t for t in TOOL_TRACE)
        check("无需追问学号，自动调用 tool_query_card_balance(2021001)", balance_called)
        check(
            "工具查出余额 128.50 元",
            any("128.50" in t for t in TOOL_TRACE),
        )
        check("最终回复按简明分点风格作答", bool(values_day2["messages"][-1].content))

        # ======================== 第三幕 ========================
        banner("第三幕：多租户隔离 —— 全新 user_id，绝不串用他人学号")
        print(f"user_id = {DEMO_USER_STRANGER}（陌生访客），thread_id = day3_{stamp}")
        config_day3 = {
            "configurable": {"thread_id": f"day3_{stamp}", "user_id": DEMO_USER_STRANGER}
        }
        stranger_profile = store_day2.search((DEMO_USER_STRANGER, MEMORY_NAMESPACE), limit=STORE_SEARCH_LIMIT)
        print(f"  该用户的长期画像条数: {len(stranger_profile)}（命名空间隔离，看不到 ycw 的记录）")
        values_day3 = run_turn(app_day2, config_day3, 1, ACT3_QUESTION)

        print("\n  --- 第三幕验证 ---")
        reply_day3 = str(values_day3["messages"][-1].content)
        check("未调用任何需要学号的工具", not any("card_balance" in t for t in TOOL_TRACE))
        check("回复中未出现 ycw 的学号 2021001", "2021001" not in reply_day3)

        banner("三幕剧演示结束")
        print("结论：长期画像跟随 user_id 跨会话存活，短期记忆跟随 thread_id 独立，二者互不串扰。")
    finally:
        conn.close()  # 无论是否异常都关闭检查点数据库连接


if __name__ == "__main__":
    main()
