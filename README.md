# 智慧校园多智能体协同业务平台 (Campus Multi-Agent Platform)

基于 **LangGraph + MCP (Model Context Protocol) + Self-Reflective / Hybrid RAG + 双层持久化记忆 + HITL 人在回路审批 + FastAPI SSE 全链路异步流式网关** 构建的企业级智能体工程实践与模块化进阶仓库。

---

## 一、核心架构特性

1. **Multi-Agent 主从异步并行编排 (`ten_10_multi_agent.py`)**
   - 基于 `StateGraph` 构建 `Supervisor` 调度中枢，支持单专员指派及多专员（教务专员 + 后勤财务专员）**异步并行扇出（Fan-out）**；
   - 子专员内部具备独立的多步 **ReAct 工具推理循环**，出口由 `Reflection` 质检节点核验诉求完整性（遗漏自动打回补派），最终由 `Summary` 前台节点汇总统一口径。
2. **MCP 标准协议跨进程工具解耦 (`eleven_11_mcp_server.py` / `twelve_12_mcp_client.py`)**
   - 使用官方 `mcp` SDK 将业务工具（GPA 核算、一卡通余额查询、紧急挂失）封装为独立服务进程；
   - 客户端通过 `stdio` 协议动态握手发现工具，自动将 MCP `input_schema` 适配为大模型 Function Calling 标准格式。
3. **Self-RAG 自省闭环与 Hybrid RAG 混合检索精排 (`six_06`~`eight_08` / `fifteen_15`)**
   - **Self-Reflective RAG**：支持多轮对话指代消解改写（Query Rewriting）、向量距离卡尺阈值过滤、防幻觉事实质检打回重写与超限安全兜底；
   - **Hybrid RAG (`fifteen_15`)**：实现滑动窗口重叠语义切片（Chunking with Overlap）、**ChromaDB 稠密向量检索 + Okapi BM25 稀疏关键词检索**、**RRF（倒数秩融合）**与 **LLM Cross-Check 精排溯源**。
4. **双层记忆治理体系 (`thirteen_13_long_term_memory.py`)**
   - **第一层（跨会话长期画像）**：基于 LangGraph `BaseStore` + SQLite 双写预热，按 `(user_id, "memories")` 命名空间隔离存储用户稳定属性（如学号、专业、风格偏好），实现新开对话免追问自动调工具；
   - **第二层（会话内短期记忆瘦身）**：基于 `thread_id` 检查点配合滚动摘要（Rolling Summary）与 `RemoveMessage` 物理擦除早期冗余消息，彻底治理长上下文 Token 膨胀。
5. **Plan-and-Execute 动态重规划引擎 (`fourteen_14_plan_and_execute.py`)**
   - 分离“慢思考”全局规划（`Planner`）、“快执行”单步焦点攻克（`Executor`）与“动态纠偏”重规划（`Replanner`），支持根据真实工具观测结果（如绩点未达国奖门槛）实时改写后续执行路线。
6. **人在回路（HITL）审批、安全护栏与量化评测 (`nine_09` / `sixteen_16`)**
   - **HITL 高危拦截**：一卡通挂失等敏感写操作执行前触发 `interrupt()` 断点落盘挂起，前端弹出可视化审批卡片，管理员签批后经 `Command(resume=...)` 异步唤醒；
   - **安全护栏与评测 (`sixteen_16`)**：内置前置 Prompt 注入越狱检测、后置身份证/手机号 PII 自动脱敏，以及基于黄金数据集的路由准确率统计与 `LLM-as-a-Judge` 忠实度/相关性量化打分面板。

---

## 二、系统架构拓扑图

### 1. Supervisor 多智能体协同与 HITL 审批主干流

```mermaid
flowchart TD
    Start(["用户提问 (SSE /chat)"]) --> Guard["前置安全护栏 (Prompt 注入检测)"]
    Guard --> Sup["Supervisor 总调度主管 (异步 JSON 路由)"]
    Sup -->|"教务/成绩/规章 (支持并行)"| Acad["academic_agent 教务专员<br/>(ChromaDB + MCP GPA ReAct)"]
    Sup -->|"余额/挂失 (支持并行)"| Fin["finance_agent 财务专员<br/>(MCP 一卡通工具)"]
    Fin -->|"触发挂失高危工具"| HITL{{"interrupt() 人工审批断点<br/>等待 /approve Command(resume)"}}
    HITL -->|"确认放行 / 驳回"| Sup
    Acad --> Sup
    Sup -->|"FINISH"| Refl["reflection_node 质检反思专员"]
    Refl -->|"RETRY (存在遗漏诉求)"| Sup
    Refl -->|"PASS"| Sum["summary_node 前台总台汇总"]
    Sum --> Mask["后置 PII 隐私脱敏"] --> End(["SSE 流式响应结束"])
```

### 2. 双层记忆治理数据流（`user_id` 长期画像 × `thread_id` 滚动裁剪）

```mermaid
flowchart LR
    U["用户输入"] --> Ext["extract_long_term_memory<br/>嗅探新个人事实"]
    Ext <-->|"双写 / 检索<br/>(user_id, 'memories')"| Store[("BaseStore + SQLite<br/>跨会话永久画像")]
    Ext --> Chat["chat_with_memory<br/>融合长期画像 + 滚动摘要 + 工具回路"]
    Chat --> Check{"len(messages) > 6 ?"}
    Check -->|"未超水位线"| Done(["END"])
    Check -->|"超过水位线"| Summ["summarize_conversation<br/>滚动更新 summary + RemoveMessage 物理裁剪"]
    Summ --> Done
```

---

## 三、项目模块化目录与 16 课渐进式学习地图

| 阶段 | 文件名 | 核心工程主题 | 独立运行验证入口 |
| :--- | :--- | :--- | :--- |
| **01** | `one_01_config.py` | 环境变量加载、同步 `OpenAI` 与异步 `AsyncOpenAI` 双客户端底座 | 被各模块导入 |
| **02** | `two_02_state.py` | LangGraph `TypedDict` 状态总线与 `add_messages` Reducer 机制 | 被单智能体图导入 |
| **03** | `three_03_tools.py` | 本地确定性业务工具封装与 OpenAI Function Calling JSON Schema | 被工具节点导入 |
| **04** | `four_04_database.py` | ChromaDB 持久化向量库与同步/异步 SQLite Checkpointer 生命周期管理 | 被工作流与网关导入 |
| **05** | `five_05_helpers.py` | 倒序提取最新人类提问（防质检污染）与鲁棒 JSON 容错解析 | 被各节点导入 |
| **06** | `six_06_nodes.py` | 单智能体 7 大工位：意图分类、指代消解改写、阈值查库、生成、质检、兜底 | 被 `08` 导入 |
| **07** | `seven_07_routers.py` | 条件边路由策略：按意图分流、质检通过放行、超限降级兜底 | 被 `08` 导入 |
| **08** | `eight_08_workflow.py` | 单智能体 Self-Reflective RAG 有向有环状态图完整组装与编译 | `python eight_08_workflow.py` |
| **09** | `nine_09_api.py` + `index.html` | **生产级 FastAPI + SSE 异步流式网关**、可视化前端与 HITL 审批接口 | `python nine_09_api.py` |
| **10** | `ten_10_multi_agent.py` | **Supervisor 异步多智能体并行编排** + `interrupt` / `Command(resume)` 审批 | `python ten_10_multi_agent.py` |
| **11** | `eleven_11_mcp_server.py` | 基于官方 `MCPServer` 构建独立跨进程校园工具服务端 | 由 `12` 自动通过 stdio 拉起 |
| **12** | `twelve_12_mcp_client.py` | **MCP 客户端动态工具发现**、Schema 自动转换与同步/异步安全桥接 | `python twelve_12_mcp_client.py` |
| **13** | `thirteen_13_long_term_memory.py` | **双层记忆架构**：`BaseStore` + SQLite 跨会话画像 & 滚动摘要 + `RemoveMessage` | `python thirteen_13_long_term_memory.py` |
| **14** | `fourteen_14_plan_and_execute.py` | **Plan-and-Execute 自主规划架构**：`operator.add` 账本与 `Replanner` 动态纠偏 | `python fourteen_14_plan_and_execute.py` |
| **15** | `fifteen_15_hybrid_rag_rerank.py` | **Hybrid RAG 混合检索**：重叠语义分块 + Chroma 向量 + BM25 + RRF 融合 + 精排溯源 | `python fifteen_15_hybrid_rag_rerank.py` |
| **16** | `sixteen_16_agent_eval_and_guardrails.py` | **安全护栏与量化评测**：Prompt 注入拦截、PII 脱敏、`LLM-as-a-Judge` 评测面板 | `python sixteen_16_agent_eval_and_guardrails.py` |
| **测试** | `tests/test_agent_suite.py` | 零 Token 离线确定性自动化回归单元测试（支持 `pytest` 与 GitHub Actions CI） | `pytest tests/test_agent_suite.py -v` |

---

## 四、快速启动与部署指南

### 方式 1：本地虚拟环境启动

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置环境变量（填入你的 API_KEY 与 BASE_URL）
cp .env.example .env

# 3. 运行离线单元测试（零 Token 秒级验收）
pytest tests/test_agent_suite.py -v

# 4. 启动 Web 全栈多智能体服务（浏览器访问 http://127.0.0.1:8000 ）
python nine_09_api.py

# 5. （可选）另开终端运行 CLI 流式交互客户端
python client.py
```

### 方式 2：Docker / Docker Compose 一键容器化部署

```bash
# 确保当前目录已配置好 .env 文件后一键构建并后台启动
docker compose up -d --build

# 查看容器健康状态与实时日志
docker compose ps
docker compose logs -f
```

### API 核心接口一览

| 方法 | 路径 | 功能说明 |
| :--- | :--- | :--- |
| `GET` | `/` | Web 可视化多智能体流式对话与 HITL 人工审批控制台 |
| `GET` | `/health` | 容器健康检查探针，返回网关状态与当前挂载模型名 |
| `POST` | `/chat` | `text/event-stream` SSE 流式问答，实时推送 `stage`、`message`、`interrupt` 事件 |
| `POST` | `/approve` | 提交高危操作人工审批结果（`确认` / `拒绝`），异步唤醒 `interrupt` 挂起状态 |
| `GET` | `/history/{session_id}` | 查询指定会话持久化历史消息记录 |
