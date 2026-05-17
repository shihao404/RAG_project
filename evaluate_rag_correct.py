import os
import json
import time
import re
from statistics import mean
from typing import Dict, Any, List, Tuple

from chromadb import PersistentClient
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_community.embeddings import HuggingFaceEmbeddings

from utils import rerank_with_bge_m3

# =========================
# 配置区
# =========================
DATASET_FILE = "rag_eval_dataset_single_hop.json"
CHROMA_DIR = "chroma_db"
EMBED_MODEL_PATH = "models/bge-m3"
OUTPUT_JSON = "rag_eval_retrieval_results.json"
OUTPUT_SUMMARY = "rag_eval_retrieval_summary.json"
MAX_SAMPLES = 10      # 先试 10 条可改成 10
VECTOR_K = 20          # 对齐你们 create_multi_vector_retriever
BM25_K = 20            # 对齐你们 create_multi_vector_retriever
RERANK_TOP_N = 5       # 对齐你们 app 里的 top_n=5
USE_QUERY_REWRITE = False  # 先关闭；只测检索时建议 False
SAVE_EVERY = 5


# =========================
# 工具函数
# =========================
def normalize_text(text: str) -> str:
    if text is None:
        return ""
    text = str(text).replace("\u3000", " ").replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def custom_bm25_preprocess(text: str):
    clean_text = re.sub(r"[^\w\s]", " ", text)
    return clean_text.lower().split()


def load_dataset(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if MAX_SAMPLES is not None:
        data = data[:MAX_SAMPLES]
    return data


def load_collection_docs(client: PersistentClient, collection_name: str) -> List[Document]:
    collection = client.get_collection(collection_name)
    data = collection.get(include=["documents", "metadatas"])

    documents = data.get("documents", []) or []
    metadatas = data.get("metadatas", []) or []

    docs = []
    for idx, text in enumerate(documents):
        if not text:
            continue
        meta = metadatas[idx] if idx < len(metadatas) and metadatas[idx] else {}
        docs.append(Document(page_content=text, metadata=meta))
    return docs


def build_retrievers(collection_name: str, all_docs: List[Document], embeddings):
    vectorstore = Chroma(
        collection_name=collection_name,
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )
    chroma_retriever = vectorstore.as_retriever(search_kwargs={"k": VECTOR_K})

    bm25_retriever = BM25Retriever.from_documents(
        all_docs,
        preprocess_func=custom_bm25_preprocess,
    )
    bm25_retriever.k = BM25_K
    return bm25_retriever, chroma_retriever


def unique_merge_docs(docs: List[Document]) -> List[Document]:
    seen = set()
    unique_docs = []
    for d in docs:
        content = normalize_text(d.page_content)
        if content and content not in seen:
            unique_docs.append(d)
            seen.add(content)
    return unique_docs


def doc_key_from_metadata(meta: Dict[str, Any]) -> Tuple[str, str, str]:
    source = str(meta.get("source", ""))
    page = str(meta.get("page", ""))
    element_id = str(meta.get("element_id", ""))
    return source, page, element_id


def gold_keys(sample: Dict[str, Any]) -> set:
    keys = set()
    for ch in sample.get("supporting_chunks", []):
        keys.add((str(ch.get("source", "")), str(ch.get("page", "")), str(ch.get("element_id", ""))))
    return keys


def reciprocal_rank(retrieved_docs: List[Document], gold: set) -> float:
    for idx, doc in enumerate(retrieved_docs, start=1):
        if doc_key_from_metadata(doc.metadata) in gold:
            return 1.0 / idx
    return 0.0


def hit_at_k(retrieved_docs: List[Document], gold: set, k: int) -> int:
    for doc in retrieved_docs[:k]:
        if doc_key_from_metadata(doc.metadata) in gold:
            return 1
    return 0


def maybe_rewrite_queries(question: str) -> Tuple[str, str]:
    # 先保持轻量，默认直接返回原问题。
    # 如果你后面想严格对齐 app.py 的双轨重写，可以再把那段逻辑接进来。
    return question, question


def evaluate_one(sample: Dict[str, Any], client: PersistentClient, embeddings) -> Dict[str, Any]:
    question = sample["question"]
    collection_name = sample["supporting_chunks"][0]["collection_name"]
    gold = gold_keys(sample)

    all_docs = load_collection_docs(client, collection_name)
    bm25_r, chroma_r = build_retrievers(collection_name, all_docs, embeddings)

    sparse_query, dense_query = maybe_rewrite_queries(question)

    t0 = time.time()
    bm25_docs = bm25_r.get_relevant_documents(sparse_query)
    chroma_docs = chroma_r.get_relevant_documents(dense_query)
    merged_docs = unique_merge_docs(bm25_docs + chroma_docs)
    retrieval_time = time.time() - t0

    t1 = time.time()
    reranked_docs = rerank_with_bge_m3(dense_query, merged_docs, top_n=RERANK_TOP_N)
    rerank_time = time.time() - t1

    result = {
        "id": sample["id"],
        "question": question,
        "collection_name": collection_name,
        "question_type": sample.get("question_type", ""),
        "difficulty": sample.get("difficulty", ""),
        "gold_chunks": [
            {
                "source": ch.get("source", ""),
                "page": ch.get("page", ""),
                "element_id": ch.get("element_id", ""),
            }
            for ch in sample.get("supporting_chunks", [])
        ],
        "bm25_candidates": len(bm25_docs),
        "chroma_candidates": len(chroma_docs),
        "merged_candidates": len(merged_docs),
        "reranked_candidates": len(reranked_docs),
        "retrieval_time_sec": round(retrieval_time, 4),
        "rerank_time_sec": round(rerank_time, 4),
        "top_docs": [
            {
                "rank": i + 1,
                "source": d.metadata.get("source", ""),
                "page": d.metadata.get("page", ""),
                "element_id": d.metadata.get("element_id", ""),
                "preview": normalize_text(d.page_content)[:120],
            }
            for i, d in enumerate(reranked_docs)
        ],
    }

    result["hit@1"] = hit_at_k(reranked_docs, gold, 1)
    result["hit@3"] = hit_at_k(reranked_docs, gold, 3)
    result["hit@5"] = hit_at_k(reranked_docs, gold, 5)
    result["mrr"] = round(reciprocal_rank(reranked_docs, gold), 4)
    return result


def summarize(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not results:
        return {}

    summary = {
        "num_samples": len(results),
        "avg_hit@1": round(mean(r["hit@1"] for r in results), 4),
        "avg_hit@3": round(mean(r["hit@3"] for r in results), 4),
        "avg_hit@5": round(mean(r["hit@5"] for r in results), 4),
        "avg_mrr": round(mean(r["mrr"] for r in results), 4),
        "avg_bm25_candidates": round(mean(r["bm25_candidates"] for r in results), 2),
        "avg_chroma_candidates": round(mean(r["chroma_candidates"] for r in results), 2),
        "avg_merged_candidates": round(mean(r["merged_candidates"] for r in results), 2),
        "avg_retrieval_time_sec": round(mean(r["retrieval_time_sec"] for r in results), 4),
        "avg_rerank_time_sec": round(mean(r["rerank_time_sec"] for r in results), 4),
    }

    by_type = {}
    all_types = sorted(set(r.get("question_type", "") for r in results if r.get("question_type", "")))
    for qtype in all_types:
        subset = [r for r in results if r.get("question_type", "") == qtype]
        by_type[qtype] = {
            "count": len(subset),
            "hit@1": round(mean(r["hit@1"] for r in subset), 4),
            "hit@3": round(mean(r["hit@3"] for r in subset), 4),
            "hit@5": round(mean(r["hit@5"] for r in subset), 4),
            "mrr": round(mean(r["mrr"] for r in subset), 4),
        }
    summary["by_question_type"] = by_type
    return summary


def main():
    if not os.path.exists(DATASET_FILE):
        raise FileNotFoundError(f"找不到测试集文件: {DATASET_FILE}")

    dataset = load_dataset(DATASET_FILE)
    if not dataset:
        raise ValueError("测试集为空")

    print(f"📘 测试集样本数: {len(dataset)}")
    print(f"⚙️ 评测流程: 当前PDF(collection)内 BM25 Top-{BM25_K} + Chroma Top-{VECTOR_K} -> 合并去重 -> BGE rerank Top-{RERANK_TOP_N}")

    client = PersistentClient(path=CHROMA_DIR)
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL_PATH,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    results = []
    start = time.time()

    for idx, sample in enumerate(dataset, start=1):
        print("\n" + "=" * 80)
        print(f"🚀 正在评测 {idx}/{len(dataset)} | id={sample['id']} | type={sample.get('question_type','')}")
        print(f"问题: {sample['question']}")
        try:
            result = evaluate_one(sample, client, embeddings)
            results.append(result)
            print(
                f"✅ hit@1={result['hit@1']} | hit@3={result['hit@3']} | hit@5={result['hit@5']} | "
                f"mrr={result['mrr']} | merged={result['merged_candidates']}"
            )
        except Exception as e:
            print(f"❌ 本题评测失败: {e}")
            results.append({
                "id": sample["id"],
                "question": sample["question"],
                "error": str(e),
            })

        if idx % SAVE_EVERY == 0:
            with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"💾 已阶段性保存到 {OUTPUT_JSON}")

    total_time = time.time() - start
    summary = summarize([r for r in results if "error" not in r])
    summary["total_eval_time_sec"] = round(total_time, 2)

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    with open(OUTPUT_SUMMARY, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "#" * 80)
    print("🎉 评测完成")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"📄 详细结果: {OUTPUT_JSON}")
    print(f"📄 汇总结果: {OUTPUT_SUMMARY}")


if __name__ == "__main__":
    main()
