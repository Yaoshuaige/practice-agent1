FROM python:3.12-slim

LABEL maintainer="Yao Caiwen"
LABEL description="Campus Multi-Agent Collaboration Platform (LangGraph + MCP + Self-RAG + HITL + FastAPI SSE)"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8000

WORKDIR /app

# 先单独拷贝依赖清单，充分利用 Docker 层缓存加速二次构建
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# 拷贝项目核心代码与静态前端
COPY . .

EXPOSE 8000

# 内置零额外依赖的容器健康检查探针
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["python", "nine_09_api.py"]
