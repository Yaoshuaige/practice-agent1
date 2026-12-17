"""
fifteen_15_hybrid_rag_rerank.py
第 15 课：生产级混合检索增强（Hybrid RAG = 语义重叠分块 + 稠密向量检索 + BM25 稀疏检索 + RRF 融合 + 重排溯源）
====================================================================================================

一、为什么单纯用 ChromaDB 向量检索（第 4/6 课）在生产环境不够用？
----------------------------------------------------------------------------------------------------
1. 稠密向量检索（Dense Vector Search）的短板：
   擅长捕捉“语义相近”（例如“饭卡丢了”能匹配“一卡通遗失”），但对**精确编号、专有术语、学号、条款号**
   （如“校政发〔2026〕12号”、“第 4.2 条”、“GPA 3.80”）极其迟钝，容易被大段泛泛而谈的文本稀释。
2. 稀疏关键词检索（BM25 Sparse Search）的短板：
   对精确词频和罕见编号（高 IDF 词）命中极准，但遇到同义改写（用户说“保研加分”，原文写“推免综合测评”）就会漏检。

生产级标准解法 —— **Hybrid Search（双路混合召回）+ RRF（倒数秩融合）+ Rerank（精排与引用溯源）**：

    原始长规章文档 ──► [1. 滑动窗口语义分块 Chunker (chunk_size + overlap)]
                              │
                ┌─────────────┴─────────────┐
                ▼                           ▼
     [2A. ChromaDB 向量库]          [2B. Okapi BM25 倒排索引]
       擅长：同义词与语义理解          擅长：条款号/学号/精确关键词
                │ Top-K                     │ Top-K
                └─────────────┬─────────────┘
                              ▼
             [3. RRF 倒数秩融合 (Reciprocal Rank Fusion)]
                 公式: Score(d) = Σ 1 / (k + rank_i(d))
                 无需纠结两路分数量纲不同，按名次稳健融合！
                              │ Candidate Top-N
                              ▼
             [4. LLM Cross-Check 精排过滤 + 强制带 [来源ID] 作答]

二、运行方式
----------------------------------------------------------------------------------------------------
    python fifteen_15_hybrid_rag_rerank.py
"""

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import TypedDict
import chromadb
from langgraph.graph import END, START, StateGraph
from one_01_config import CHROMA_PATH, MODEL_NAME, llm_client
from five_05_helpers import parse_json_object


# ============================================================
# 一、文档结构化重叠分块器（Sliding-Window Semantic Chunker）
# ============================================================
@dataclass(frozen=True)
class DocChunk:
    """单个检索切片数据结构，保留来源标题与条款元信息以便最终引用溯源"""
    chunk_id: str
    source_title: str
    content: str


def split_markdown_chunks(
    raw_text: str,
    source_title: str,
    chunk_size: int = 180,
    chunk_overlap: int = 35,
) -> list[DocChunk]:
    """
    先按自然段落切分，再按 chunk_size 聚合，并在相邻切片之间保留 chunk_overlap 字重叠区，
    防止跨段落的关键条件（如“满足以下条件：”与下一段的具体分数线）在切分边界处断裂。
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap 必须小于 chunk_size")

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", raw_text.strip()) if p.strip()]
    chunks: list[DocChunk] = []
    buffer = ""
    idx = 1

    for para in paragraphs:
        candidate = f"{buffer}\n{para}".strip() if buffer else para
        if len(candidate) <= chunk_size:
            buffer = candidate
        else:
            if buffer:
                chunks.append(
                    DocChunk(
                        chunk_id=f"{source_title}#C{idx:02d}",
                        source_title=source_title,
                        content=buffer,
                    )
                )
                idx += 1
                # 取上一块的尾部 overlap 字符作为下一块的上下文衔接前缀
                tail = buffer[-chunk_overlap:] if chunk_overlap > 0 else ""
                buffer = f"{tail}\n{para}".strip()
            else:
                # 单个超长段落直接按步长硬切
                step = chunk_size - chunk_overlap
                for start in range(0, len(para), step):
                    piece = para[start : start + chunk_size]
                    if piece:
                        chunks.append(
                            DocChunk(
                                chunk_id=f"{source_title}#C{idx:02d}",
                                source_title=source_title,
                                content=piece,
                            )
                        )
                        idx += 1
                buffer = ""

    if buffer:
        chunks.append(
            DocChunk(
                chunk_id=f"{source_title}#C{idx:02d}",
                source_title=source_title,
                content=buffer,
            )
        )
    return chunks


# ============================================================
# 二、纯 Python 轻量级中英混合分词与 Okapi BM25 稀疏检索引擎
# ============================================================
def tokenize_mixed(text: str) -> list[str]:
    """
    中英文混合分词器（零第三方重依赖）：
    - 英文/数字/条款编号（如 3.80、2026、4.2、CET-4）保持完整 Token；
    - 中文连续文本同时提取单字与双字二元组（Bigram，如“国家奖学金” -> 国/家/奖/学/金 + 国家/家奖/奖学/学金），
      在无需外挂大型词典的情况下显著提升中文专有名词匹配精度。
    """
    lowered = text.lower()
    ascii_tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+|-[a-z0-9]+)*", lowered)
    chinese_Runs = re.findall(r"[\u4e00-\u9fff]+", lowered)
    zh_tokens: list[str] = []
    for seg in chinese_Runs:
        zh_tokens.extend(list(seg))
        if len(seg) >= 2:
            zh_tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))
    return ascii_tokens + zh_tokens


class BM25Index:
    """
    经典 Okapi BM25 稀疏关键词索引
    核心公式：
        Score(Q, D) = Σ_{q ∈ Q} IDF(q) * [ f(q, D) * (k1 + 1) ] / [ f(q, D) + k1 * (1 - b + b * |D| / avgdl) ]
    参数物理含义：
        - k1 (默认 1.5)：控制词频饱和度，防止某个词重复出现 100 次把得分无限刷高；
        - b  (默认 0.75)：控制文档长度惩罚，避免长文档仅因字数多而天然占便宜。
    """

    def __init__(self, chunks: list[DocChunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize_mixed(c.content) for c in chunks]
        self.doc_freqs = [Counter(toks) for toks in self.doc_tokens]
        self.doc_lens = [len(toks) for toks in self.doc_tokens]
        self.avgdl = (sum(self.doc_lens) / len(self.doc_lens)) if self.doc_lens else 1.0

        # 计算每个词项的逆文档频率 IDF（罕见条款号/学号的 IDF 极高，区分度极强）
        n_docs = len(chunks)
        df_counter: Counter[str] = Counter()
        for freq in self.doc_freqs:
            for term in freq.keys():
                df_counter[term] += 1

        self.idf: dict[str, float] = {}
        for term, df in df_counter.items():
            self.idf[term] = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int = 4) -> list[tuple[DocChunk, float]]:
        """返回按 BM25 相关性得分降序排列的 (DocChunk, score) 列表"""
        q_terms = tokenize_mixed(query)
        scored: list[tuple[DocChunk, float]] = []

        for idx, chunk in enumerate(self.chunks):
            dl = self.doc_lens[idx]
            freq = self.doc_freqs[idx]
            score = 0.0
            for term in q_terms:
                if term not in freq:
                    continue
                tf = freq[term]
                idf_val = self.idf.get(term, 0.0)
                numerator = tf * (self.k1 + 1.0)
                denominator = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                score += idf_val * (numerator / denominator)
            if score > 0:
                scored.append((chunk, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


# ============================================================
# 三、RRF（Reciprocal Rank Fusion）倒数秩多路融合算法
# ============================================================
def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    k: int = 60,
    top_n: int = 4,
) -> list[tuple[str, float]]:
    """
    RRF 倒数秩融合：
    ChromaDB 返回的是向量距离（越小越近），BM25 返回的是无上限正数（越大越近），
    直接相加会因量纲不同导致某一路完全霸榜。RRF 只利用“各自榜单上的排名名次 rank（从 1 开始）”：
        RRF_Score(doc_id) = Σ_{list_i} 1 / (k + rank_i(doc_id))
    既被向量检索排在前列、又被 BM25 排在前列的切片会获得双倍叠加高分！
    """
    rrf_scores: dict[str, float] = {}
    for rank_list in ranked_lists:
        for rank_idx, doc_id in enumerate(rank_list, start=1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank_idx)

    merged = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return merged[:top_n]


# ============================================================
# 四、校园规章知识库构建与 Hybrid RAG LangGraph 工作流
# ============================================================
CAMPUS_POLICY_CORPUS = [
    (
        "奖学金评定手册",
        """【校政发〔2026〕12号 · 第1.1条 国家奖学金】奖励标准为每人每年 8000 元。申请人学年平均绩点(GPA)须不低于 3.80，单科无挂科记录，且在读期间至少获得一项国家级学科竞赛三等奖及以上荣誉。

【校政发〔2026〕12号 · 第1.2条 校级一等奖学金】奖励标准为每人每年 3000 元。申请人学年平均绩点(GPA)须不低于 3.50，且获得省级或校级学科竞赛二等奖及以上奖项。

【校政发〔2026〕12号 · 第2.4条 破格竞赛专项奖】若学生 GPA 处于 3.30 至 3.50 之间，但在“网鼎杯”全国半决赛或全国高校计算机能力挑战赛决赛中获奖，可凭竞赛证书申请专项破格评审。""",
    ),
    (
        "实验室与门禁条例",
        """【实管字〔2026〕08号 · 第3.1条 跨校区AI创新实验室准入】面向本科生开放 GPU 算力集群申请。申请人 GPA 须达到 3.40 及以上，并完成实验室安全线上考核（满分 100 分需达 90 分）。

【实管字〔2026〕08号 · 第4.2条 校园一卡通应急条例】实验室门禁与校园一卡通绑定。若卡片遗失，必须先通过后勤财务通道完成紧急挂失冻结（需人工审批确认），补卡后 2 小时内自动同步新门禁权限。""",
    ),
]


def build_hybrid_knowledge_base():
    """初始化分块切片、Chroma 稠密集合与 BM25 内存倒排索引"""
    all_chunks: list[DocChunk] = []
    for title, doc_text in CAMPUS_POLICY_CORPUS:
        all_chunks.extend(split_markdown_chunks(doc_text, source_title=title, chunk_size=160, chunk_overlap=30))

    chunk_map = {c.chunk_id: c for c in all_chunks}
    bm25_index = BM25Index(all_chunks)

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    collection = client.get_or_create_collection(name="CampusPolicyHybridV1")
    if collection.count() != len(all_chunks):
        existing = collection.get()
        if existing and existing.get("ids"):
            collection.delete(ids=existing["ids"])
        collection.add(
            ids=[c.chunk_id for c in all_chunks],
            documents=[c.content for c in all_chunks],
            metadatas=[{"source": c.source_title} for c in all_chunks],
        )
    return chunk_map, bm25_index, collection


CHUNK_MAP, BM25_ENGINE, DENSE_COLLECTION = build_hybrid_knowledge_base()


class HybridRAGState(TypedDict):
    question: str
    dense_hits: list[str]
    sparse_hits: list[str]
    fused_ids: list[str]
    reranked_chunks: list[str]
    answer: str


def hybrid_retrieve_node(state: HybridRAGState) -> dict:
    """节点 1：稠密向量 + BM25 稀疏双路召回，并通过 RRF 倒数秩融合"""
    q = state["question"]

    # 路 A：ChromaDB 稠密向量检索
    dense_res = DENSE_COLLECTION.query(query_texts=[q], n_results=3)
    dense_ids = (dense_res.get("ids") or [[]])[0]

    # 路 B：Okapi BM25 稀疏关键词检索
    sparse_pairs = BM25_ENGINE.search(q, top_k=3)
    sparse_ids = [chunk.chunk_id for chunk, _ in sparse_pairs]

    # RRF 融合排序
    fused = reciprocal_rank_fusion([dense_ids, sparse_ids], k=60, top_n=4)
    fused_ids = [doc_id for doc_id, _ in fused]

    return {
        "dense_hits": dense_ids,
        "sparse_hits": sparse_ids,
        "fused_ids": fused_ids,
    }


def llm_rerank_node(state: HybridRAGState) -> dict:
    """节点 2：LLM 精排器（Cross-Check Reranker）—— 剔除伪相关干扰块，只保留真正支撑答案的证据切片"""
    q = state["question"]
    candidates = [CHUNK_MAP[cid] for cid in state["fused_ids"] if cid in CHUNK_MAP]
    if not candidates:
        return {"reranked_chunks": []}

    formatted = "\n\n".join(f"ID: {c.chunk_id}\n内容: {c.content}" for c in candidates)
    prompt = (
        "你是检索精排器(Reranker)。请根据【用户问题】，从候选文档切片中挑出真正包含答案依据的切片 ID，"
        "按相关性从高到低排列，剔除无关切片。\n"
        '必须只输出纯 JSON：{"selected_ids": ["奖学金评定手册#C01"]}'
    )
    res = llm_client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": f"【用户问题】：{q}\n\n【候选切片】：\n{formatted}"},
        ],
        response_format={"type": "json_object"},
    )
    selected = parse_json_object(res.choices[0].message.content).get("selected_ids", [])
    valid_ids = [cid for cid in selected if cid in CHUNK_MAP] or state["fused_ids"][:2]
    reranked_texts = [f"[{cid}] {CHUNK_MAP[cid].content}" for cid in valid_ids]
    return {"reranked_chunks": reranked_texts}


def grounded_answer_node(state: HybridRAGState) -> dict:
    """节点 3：强制证据溯源生成节点（Citation-Grounded Generation）"""
    evidence = "\n\n".join(state["reranked_chunks"]) or "无可用规章切片"
    prompt = (
        "你是严谨的高校规章顾问。请严格依据下方【精排证据切片】回答问题，"
        "并在引用具体条款或数据时附上对应的切片编号（如 [奖学金评定手册#C03]），严禁编造未提及的数字。"
    )
    res = llm_client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": f"【精排证据切片】：\n{evidence}\n\n【用户问题】：{state['question']}"},
        ],
    )
    return {"answer": (res.choices[0].message.content or "").strip()}


hybrid_graph = StateGraph(HybridRAGState)
hybrid_graph.add_node("hybrid_retrieve", hybrid_retrieve_node)
hybrid_graph.add_node("llm_rerank", llm_rerank_node)
hybrid_graph.add_node("grounded_answer", grounded_answer_node)

hybrid_graph.add_edge(START, "hybrid_retrieve")
hybrid_graph.add_edge("hybrid_retrieve", "llm_rerank")
hybrid_graph.add_edge("llm_rerank", "grounded_answer")
hybrid_graph.add_edge("grounded_answer", END)

hybrid_rag_app = hybrid_graph.compile()


if __name__ == "__main__":
    test_queries = [
        "请问校政发〔2026〕12号文件第2.4条里，GPA 3.45 拿过网鼎杯奖项能申请奖学金吗？",
        "我的饭卡不小心弄丢了，会影响跨校区 AI 实验室的门禁吗？怎么恢复？",
    ]
    print("=" * 76)
    print("第 15 课：Hybrid RAG（稠密向量 + BM25 稀疏检索 + RRF 融合 + LLM 精排溯源）演示")
    print("=" * 76)
    for idx, q_text in enumerate(test_queries, start=1):
        print(f"\n[测试 {idx}] 提问: {q_text}")
        out = hybrid_rag_app.invoke(
            {
                "question": q_text,
                "dense_hits": [],
                "sparse_hits": [],
                "fused_ids": [],
                "reranked_chunks": [],
                "answer": "",
            }
        )
        print(f"  ├─ Chroma 稠密向量召回 Top-3 : {out['dense_hits']}")
        print(f"  ├─ BM25 稀疏关键词召回 Top-3 : {out['sparse_hits']}")
        print(f"  ├─ RRF 倒数秩融合候选队列    : {out['fused_ids']}")
        print(f"  └─ 带溯源引用的最终回答      :\n{out['answer']}\n")
