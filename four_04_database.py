"""
four_04_database.py
第 4 课：双引擎数据持久化底座
1. ChromaDB 本地持久化向量知识库（供 RAG 检索学生档案与校园规章）
2. SQLite 会话状态检查点持久化（同步 SqliteSaver + 异步 AsyncSqliteSaver 生命周期管理）
"""

import sqlite3
import aiosqlite
import chromadb
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from one_01_config import BASE_DIR, CHROMA_PATH, MEMORY_DB_PATH

NO_DOC_MSG = "未检索到本地相关规章"

# ============================================================
# 1. ChromaDB 向量数据库持久化客户端与种子数据初始化
# ============================================================
chroma_client = chromadb.PersistentClient(path=str(CHROMA_PATH))
student_collection = chroma_client.get_or_create_collection(name="Student")

# 首次启动若库为空则写入校园业务种子档案，保证开箱即可检索测试
if student_collection.count() == 0:
    student_collection.add(
        documents=[
            "Name:ycw, StudentID:2021001, Class:计算机科学与技术, Score:90, Honor:校级程序设计一等奖",
            "Name:张三, StudentID:2021002, Class:计算机科学与技术, Score:96, Honor:全国高校计算机能力挑战赛国一",
            "高校奖学金评定规章：国家奖学金要求学年平均绩点(GPA)不低于 3.80 且具备国家级竞赛奖项；校级一等奖学金要求 GPA 不低于 3.50；跨校区 AI 创新实验室准入要求 GPA 不低于 3.40 且一卡通账户状态正常。",
            "校园一卡通管理条例：一卡通支持食堂消费、门禁通行与图书借阅。卡片遗失需提供本人学号办理紧急挂失冻结（高危写操作，需触发人工二次审批放行）。",
        ],
        ids=["stu_001", "stu_002", "policy_scholarship_001", "policy_card_001"],
    )

# ============================================================
# 2. 同步版对话记忆检查点（供第 8 课单智能体同步工作流使用）
# ============================================================
sqlite_conn = sqlite3.connect(str(MEMORY_DB_PATH), check_same_thread=False)
memory = SqliteSaver(sqlite_conn)

# ============================================================
# 3. 异步版对话记忆检查点（供第 9/10 课异步多智能体与 FastAPI 网关使用）
# ============================================================
# 关键工程细节：
# aiosqlite.connect() 返回的是连接协程对象，必须在运行中的事件循环内显式 await，
# 才能真正启动底层 SQLite 工作线程并完成连接初始化；结束时需 await close() 防止进程挂起。
_async_sqlite_conn: aiosqlite.Connection | None = None
_async_memory: AsyncSqliteSaver | None = None


async def get_async_memory() -> AsyncSqliteSaver:
    """异步懒加载 SQLite 检查点档案柜，并自动初始化检查点表结构"""
    global _async_sqlite_conn, _async_memory
    if _async_memory is None:
        _async_sqlite_conn = await aiosqlite.connect(str(MEMORY_DB_PATH))
        _async_memory = AsyncSqliteSaver(_async_sqlite_conn)
        await _async_memory.setup()
    return _async_memory


async def close_async_memory() -> None:
    """优雅关闭异步 SQLite 连接线程，供脚本退出或 FastAPI lifespan 停机钩子调用"""
    global _async_sqlite_conn, _async_memory
    if _async_sqlite_conn is not None:
        await _async_sqlite_conn.close()
        _async_sqlite_conn = None
        _async_memory = None
