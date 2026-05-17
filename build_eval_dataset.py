import os
import re
import json
import time
import random
from typing import List, Dict, Any, Optional

from dotenv import load_dotenv
import dashscope
from chromadb import PersistentClient


# =========================
# 配置区
# =========================
PERSIST_DIR = "chroma_db"
OUTPUT_FILE = "rag_eval_dataset_single_hop.json"
TOTAL_TARGET = 100              # 先跑 10 / 20 测试，稳定后再放大
RANDOM_SEED = 42
MODEL_NAME = "qwen-plus"       # 可换成 qwen-max
SLEEP_SEC = 1.2

MIN_CHUNK_LEN = 180
MAX_CONTEXT_CHARS = 2200
PRINT_RAW_RESPONSE = True      # 调试时建议 True，批量跑可改 False

SYSTEM_INSTRUCTION = (
    "你是一个严谨的学术评测数据构建助手。"
    "你的任务是基于给定证据，为RAG系统构造高质量中文测试样本。"
    "必须严格依据提供的证据，不允许编造。"
    "输出必须为合法 JSON。"
)

ALLOWED_QUESTION_TYPES = [
    "定义类", "原因类", "流程类", "应用类", "列举类", "简单比较类"
]
ALLOWED_DIFFICULTIES = ["easy", "medium"]


# =========================
# 基础工具
# =========================
def load_api_key():
    load_dotenv()
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise ValueError("请在 .env 文件中设置 DASHSCOPE_API_KEY")
    dashscope.api_key = api_key


def normalize_text(text: str) -> str:
    if text is None:
        return ""
    text = str(text).replace("\u3000", " ").replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def safe_str(x) -> str:
    return "" if x is None else str(x)


def try_parse_json(text: str) -> Optional[Dict[str, Any]]:
    text = text.strip()

    # 兼容 ```json ... ```
    code_block = re.search(r"```json\s*(.*?)\s*```", text, re.S)
    if code_block:
        text = code_block.group(1).strip()
    else:
        code_block = re.search(r"```\s*(.*?)\s*```", text, re.S)
        if code_block:
            text = code_block.group(1).strip()

    try:
        return json.loads(text)
    except Exception:
        return None


def normalize_question_type(qtype: str) -> str:
    q = normalize_text(qtype).lower()

    mapping = {
        "定义类": "定义类",
        "definition类": "定义类",
        "definition_class": "定义类",
        "definition": "定义类",

        "原因类": "原因类",
        "reason类": "原因类",
        "reason_class": "原因类",
        "reason": "原因类",

        "流程类": "流程类",
        "procedure类": "流程类",
        "process类": "流程类",
        "workflow类": "流程类",

        "应用类": "应用类",
        "application类": "应用类",
        "application_class": "应用类",
        "application": "应用类",

        "列举类": "列举类",
        "listing类": "列举类",
        "listing_class": "列举类",
        "enumeration类": "列举类",
        "list类": "列举类",

        "简单比较类": "简单比较类",
        "比较类": "简单比较类",
        "comparison类": "简单比较类",
        "compare类": "简单比较类",
    }

    return mapping.get(q, "定义类")


def normalize_difficulty(diff: str) -> str:
    d = normalize_text(diff).lower()
    if d in ["easy", "简单"]:
        return "easy"
    if d in ["medium", "中等", "一般"]:
        return "medium"
    if d in ["hard", "困难"]:
        # single-hop 先不保留 hard，统一压到 medium
        return "medium"
    return "medium"


def infer_quality_flag(record: Dict[str, Any]) -> str:
    """
    简单自动打标：
    - pass: 默认质量较稳
    - review: 有轻微风险，建议人工复核
    """
    q = record["question"]
    a = record["reference_answer"]
    qtype = record["question_type"]

    review_patterns = [
        "哪些工作",
        "代表性",
        "分别说明",
        "各自特点",
        "作者团队",
        "有哪些模型",
        "有哪些方法"
    ]

    if len(q) > 80:
        return "review"
    if len(a) > 160:
        return "review"
    if qtype == "列举类" and len(record["supporting_chunks"]) == 1 and any(p in q for p in review_patterns):
        return "review"

    return "pass"


# =========================
# 读取向量库
# =========================
def fetch_all_chunks(persist_dir: str = PERSIST_DIR) -> List[Dict[str, Any]]:
    print("📦 正在读取 Chroma 向量库...")
    client = PersistentClient(path=persist_dir)
    collections = client.list_collections()

    all_chunks = []

    for c in collections:
        collection = client.get_collection(c.name)
        data = collection.get(include=["documents", "metadatas"])

        documents = data.get("documents", []) or []
        metadatas = data.get("metadatas", []) or []
        ids = data.get("ids", []) or []

        for idx, doc in enumerate(documents):
            if not doc:
                continue

            text = normalize_text(doc)
            if len(text) < MIN_CHUNK_LEN:
                continue

            meta = metadatas[idx] if idx < len(metadatas) and metadatas[idx] else {}
            doc_id = ids[idx] if idx < len(ids) else f"{c.name}_{idx}"

            source = safe_str(meta.get("source", c.name))
            page = meta.get("page", None)
            element_id = safe_str(meta.get("element_id", f"unk-{idx}"))
            chunk_uid = f"{c.name}::{doc_id}"

            all_chunks.append({
                "collection_name": c.name,
                "doc_id": doc_id,
                "text": text[:MAX_CONTEXT_CHARS],
                "source": source,
                "page": page,
                "element_id": element_id,
                "chunk_uid": chunk_uid,
                "metadata": meta
            })

    print(f"✅ 共读取到 {len(all_chunks)} 个有效 chunk")
    return all_chunks


# =========================
# LLM 调用
# =========================
def call_qwen(messages: List[Dict[str, str]], temperature: float = 0.5) -> Optional[str]:
    try:
        response = dashscope.Generation.call(
            model=MODEL_NAME,
            messages=messages,
            result_format="message",
            temperature=temperature
        )
        if response.status_code == 200:
            return response.output.choices[0].message.content.strip()

        print(f"⚠️ API失败: {getattr(response, 'message', 'unknown error')}")
        return None
    except Exception as e:
        print(f"⚠️ 请求异常: {e}")
        return None


# =========================
# Prompt 构造
# =========================
def build_single_prompt(chunk: Dict[str, Any]) -> List[Dict[str, str]]:
    context = (
        f"[证据1]\n"
        f"source={chunk['source']}\n"
        f"page={chunk['page']}\n"
        f"element_id={chunk['element_id']}\n"
        f"text={chunk['text']}\n"
    )

    user_prompt = f"""
请基于下面给出的单个学术证据片段，生成 1 条适合 RAG 系统评测的 single-hop 中文测试样本。

严格要求：
1. 问题必须能仅依据这一个证据片段直接且完整回答。
2. 禁止生成需要跨论文、跨方法、跨多个研究对象进行归纳或比较的问题。
3. 如果证据主要是参考文献列表、方法名称列表、标题列表，只能生成“列举/识别”类问题，不能要求总结详细技术特征。
4. 问题、答案、关键词必须全部使用中文。
5. 问题要自然、专业，不能直接照抄原文。
6. 参考答案必须严格依据证据，不允许补充证据中没有明确写出的信息。
7. 参考答案长度控制在 40~140 字。
8. question_type 只能从以下集合中选择一个：{ALLOWED_QUESTION_TYPES}
9. difficulty 只能填写：easy 或 medium
10. keywords 给出 3~6 个中文关键词。
11. 输出必须为严格 JSON，不要加任何解释。

输出 JSON 格式：
{{
  "question": "...",
  "question_type": "...",
  "difficulty": "easy 或 medium",
  "reference_answer": "...",
  "keywords": ["...", "..."],
  "is_answerable": true
}}

证据如下：
{context}
"""
    return [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {"role": "user", "content": user_prompt}
    ]


# =========================
# 样本生成与校验
# =========================
def validate_record_fields(obj: Dict[str, Any]) -> bool:
    required = ["question", "question_type", "difficulty", "reference_answer", "keywords", "is_answerable"]
    for k in required:
        if k not in obj:
            return False

    if not isinstance(obj["keywords"], list) or len(obj["keywords"]) == 0:
        return False

    if not isinstance(obj["is_answerable"], bool):
        return False

    if len(normalize_text(obj["question"])) < 6:
        return False

    if len(normalize_text(obj["reference_answer"])) < 8:
        return False

    return True


def is_low_quality_question(question: str, answer: str) -> bool:
    q = normalize_text(question)
    a = normalize_text(answer)

    bad_patterns = [
        "根据提供的材料",
        "根据以上内容",
        "请问这段内容",
        "上述材料",
        "结合多个片段",
        "综合以上",
        "参考资料中提到",
        "文中提到的内容是什么"
    ]
    if any(p in q for p in bad_patterns):
        return True

    # single-hop 不允许问得太泛
    too_broad_patterns = [
        "有哪些研究工作",
        "列举其技术特征",
        "分别说明它们的优势",
        "多篇论文",
        "多个方法",
        "作者团队",
        "有哪些代表性工作",
        "请总结这些工作",
        "综合比较"
    ]
    if any(p in q for p in too_broad_patterns):
        return True

    # 问题太长通常质量差
    if len(q) > 120:
        return True

    # 答案太短没信息量
    if len(a) < 20:
        return True

    return False


def make_eval_record(
    sample_id: int,
    sample_kind: str,
    llm_obj: Dict[str, Any],
    evidence_chunks: List[Dict[str, Any]]
) -> Dict[str, Any]:
    record = {
        "id": sample_id,
        "sample_kind": sample_kind,
        "question": normalize_text(llm_obj["question"]),
        "question_type": normalize_question_type(llm_obj["question_type"]),
        "difficulty": normalize_difficulty(llm_obj["difficulty"]),
        "is_answerable": llm_obj["is_answerable"],
        "reference_answer": normalize_text(llm_obj["reference_answer"]),
        "keywords": [normalize_text(k) for k in llm_obj["keywords"] if normalize_text(k)],
        "supporting_chunks": [
            {
                "collection_name": ch["collection_name"],
                "doc_id": ch["doc_id"],
                "source": ch["source"],
                "page": ch["page"],
                "element_id": ch["element_id"],
                "chunk_uid": ch["chunk_uid"],
                "text": ch["text"]
            }
            for ch in evidence_chunks
        ]
    }
    record["quality_flag"] = infer_quality_flag(record)
    return record


def generate_one_record(sample_id: int, candidate_chunks: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    messages = build_single_prompt(candidate_chunks[0])

    raw = call_qwen(messages)
    if not raw:
        print("❌ 模型没有返回内容")
        return None

    if PRINT_RAW_RESPONSE:
        print("\n========== 模型原始输出 ==========")
        print(raw[:1200])
        print("=================================\n")

    obj = try_parse_json(raw)
    if not obj:
        print("❌ JSON 解析失败")
        return None

    if not validate_record_fields(obj):
        print("❌ 字段缺失或格式不合法")
        print(obj)
        return None

    obj["question_type"] = normalize_question_type(obj["question_type"])
    obj["difficulty"] = normalize_difficulty(obj["difficulty"])

    if is_low_quality_question(obj["question"], obj["reference_answer"]):
        print("❌ 质量过滤未通过")
        print(obj)
        return None

    return make_eval_record(sample_id, "single_hop", obj, candidate_chunks)


# =========================
# 采样策略
# =========================
def sample_single(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [random.choice(chunks)]


# =========================
# 主流程
# =========================
def main():
    random.seed(RANDOM_SEED)
    load_api_key()

    all_chunks = fetch_all_chunks(PERSIST_DIR)
    if len(all_chunks) < 10:
        print("❌ 向量库有效 chunk 太少，无法构建评测集。")
        return

    dataset = []
    if os.path.exists(OUTPUT_FILE):
        try:
            with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
                dataset = json.load(f)
            print(f"📂 检测到已有 {len(dataset)} 条，将继续追加。")
        except Exception:
            print("⚠️ 已有文件解析失败，将重新开始。")
            dataset = []

    count_single = sum(1 for x in dataset if x.get("sample_kind") == "single_hop")
    next_id = max([x.get("id", 0) for x in dataset], default=0) + 1

    print(f"🎯 当前只生成 single_hop，目标数量：{TOTAL_TARGET}")
    print(f"📊 当前已有：single={count_single}")

    while count_single < TOTAL_TARGET:
        candidates = sample_single(all_chunks)
        print(f"⏳ 正在生成第 {count_single + 1}/{TOTAL_TARGET} 条：single_hop", end="\r")

        record = generate_one_record(next_id, candidates)
        if record:
            dataset.append(record)
            next_id += 1
            count_single += 1

            with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
                json.dump(dataset, f, ensure_ascii=False, indent=2)

            print(f"\n✅ 已保存 {count_single}/{TOTAL_TARGET} | quality={record['quality_flag']}")
        else:
            print("\n⚠️ 本次生成失败或质量不达标，跳过。")

        time.sleep(SLEEP_SEC)

    print(f"\n🎉 single_hop 评测集构建完成：{OUTPUT_FILE}")


if __name__ == "__main__":
    main()