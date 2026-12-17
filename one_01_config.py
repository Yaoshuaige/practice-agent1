"""
one_01_config.py
第 1 课：全局环境配置与同步/异步双客户端底座
- 自动兼容项目目录下的 .env 与 .env.txt 配置文件，也支持直接从 Docker 容器环境变量注入；
- 同时实例化同步 OpenAI 客户端（供单线程节点学习与批处理脚本使用）与异步 AsyncOpenAI 客户端（供高并发多智能体与 FastAPI SSE 网关使用）。
"""

import os
from pathlib import Path
from dotenv import load_dotenv  #type:ignore
from openai import AsyncOpenAI, OpenAI #type:ignore

BASE_DIR = Path(__file__).resolve().parent
for env_path in (BASE_DIR / ".env", BASE_DIR / ".env.txt"):
    if env_path.exists():
        load_dotenv(env_path)
        break

# 若处于离线单元测试模式（AGENT_OFFLINE_TEST=1），允许无真实密钥导入模块以便在 CI 环境跑通确定性单测
_OFFLINE_TEST = os.getenv("AGENT_OFFLINE_TEST") == "1"

API_KEY = os.getenv("API_KEY") or ("offline-test-key" if _OFFLINE_TEST else None)
BASE_URL = os.getenv("BASE_URL") or ("https://api-maas.teleai.com.cn/v1/chat/completions" if _OFFLINE_TEST else None)
MODEL_NAME = os.getenv("LLMname", "Xing4.1-Preview")

CHROMA_PATH = BASE_DIR / "chroma_data"
MEMORY_DB_PATH = BASE_DIR / "memory.db"
MAX_RETRIES = 2

if not API_KEY:
    raise RuntimeError("未读取到 API_KEY，请复制 .env.example 为 .env 并填入真实密钥！")
if not BASE_URL:
    raise RuntimeError("未读取到 BASE_URL，请检查 .env 中的网关地址配置！")

llm_client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
async_llm_client = AsyncOpenAI(
    api_key=llm_client.api_key,
    base_url=llm_client.base_url,
)
