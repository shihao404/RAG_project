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


# =========================
# 配置区
# =========================
DATASET_FILE = "rag_eval_dataset_single_hop.json"
CHROMA_DIR = "chroma_db"
EMBED_MODEL_PATH = "models/bge-m3"

# 输出文件名单独区分，避免覆盖旧结果
OUTPUT_JSON = "rag_eval_score_fusion_results_82.json"
OUTPUT_SUMMARY = "rag_eval_score_fusion_summary_82.json"

MAX_SAMPLES = 10
VECTOR_K = 20
BM25_K = 20
USE_QUERY_REWRITE = False
SAVE_EVERY = 5

# 分数融合权重
VECTOR_WEIGHT = 0.2
BM25_WEIGHT = 0.8

# 可选：BM25 保送前 N 条（默认关闭）
BM25_FORCE_KEEP_TOP_N = 0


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

    bm25_retriever = BM25Retriever.from_documents(
        all_docs,
        preprocess_func=custom_bm25_preprocess,
    )
    bm25_retriever.k = BM25_K
    return bm25_retriever, vectorstore


def doc_key_from_metadata(meta: Dict[str, Any]) -> Tuple[str, str, str]:
    source = str(meta.get("source", ""))
    page = str(meta.get("page", ""))
    element_id = str(meta.get("element_id", ""))
    return source, page, element_id


def doc_identity(doc: Document) -> Tuple[str, str, str]:
    meta_key = doc_key_from_metadata(doc.metadata)
    if any(meta_key):
        return meta_key
    # 元数据缺失时退化到内容去重
    return ("__content__", normalize_text(doc.page_content), "")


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
    return question, question


def min_max_normalize(score_map):
    if not score_map:
        return {}

    values = list(score_map.values())
    min_v = min(values)
    max_v = max(values)

    # 全部一样，没有排序信息
    if max_v - min_v < 1e-12:
        # 全 0 或近似全 0：全部置 0
        if abs(max_v) < 1e-12 and abs(min_v) < 1e-12:
            return {k: 0.0 for k in score_map}
        # 非零常数分数：统一置 1
        return {k: 1.0 for k in score_map}

    normalized = {}
    for k, v in score_map.items():
        nv = (v - min_v) / (max_v - min_v)
        # 防一下浮点误差
        if nv < 0:
            nv = 0.0
        elif nv > 1:
            nv = 1.0
        normalized[k] = nv
    return normalized


def get_bm25_docs_with_scores(bm25_retriever: BM25Retriever, query: str) -> List[Tuple[Document, float]]:
    tokens = bm25_retriever.preprocess_func(query)
    raw_scores = bm25_retriever.vectorizer.get_scores(tokens)

    scored = list(zip(bm25_retriever.docs, raw_scores))
    scored.sort(key=lambda x: x[1], reverse=True)

    top_scored = [(doc, float(score)) for doc, score in scored[:BM25_K] if float(score) > 0]
    if not top_scored:
        # 极端情况下没有正分，仍保留前 BM25_K 条，避免空结果
        top_scored = [(doc, float(score)) for doc, score in scored[:BM25_K]]
    return top_scored


def get_vector_docs_with_scores(vectorstore: Chroma, query: str) -> List[Tuple[Document, float]]:
    # 返回的是 distance，越小越好；这里先转成 raw_similarity = -distance，后面统一做 min-max
    docs_with_distance = vectorstore.similarity_search_with_score(query, k=VECTOR_K)
    return [(doc, float(-distance)) for doc, distance in docs_with_distance]


def fuse_results(
    bm25_docs_scored: List[Tuple[Document, float]],
    vector_docs_scored: List[Tuple[Document, float]],
) -> List[Dict[str, Any]]:
    all_doc_map: Dict[Tuple[str, str, str], Document] = {}
    bm25_raw_map: Dict[Tuple[str, str, str], float] = {}
    vector_raw_map: Dict[Tuple[str, str, str], float] = {}

    for doc, score in bm25_docs_scored:
        key = doc_identity(doc)
        all_doc_map[key] = doc
        bm25_raw_map[key] = max(score, bm25_raw_map.get(key, float("-inf")))

    for doc, score in vector_docs_scored:
        key = doc_identity(doc)
        all_doc_map[key] = doc
        vector_raw_map[key] = max(score, vector_raw_map.get(key, float("-inf")))

    bm25_norm_map = min_max_normalize(bm25_raw_map)
    vector_norm_map = min_max_normalize(vector_raw_map)

    fused = []
    for key, doc in all_doc_map.items():
        bm25_norm = bm25_norm_map.get(key, 0.0)
        vector_norm = vector_norm_map.get(key, 0.0)
        final_score = BM25_WEIGHT * bm25_norm + VECTOR_WEIGHT * vector_norm

        fused.append({
            "doc": doc,
            "key": key,
            "bm25_raw_score": bm25_raw_map.get(key),
            "vector_raw_score": vector_raw_map.get(key),
            "bm25_norm_score": round(bm25_norm, 6),
            "vector_norm_score": round(vector_norm, 6),
            "final_score": round(final_score, 6),
            "from_bm25": key in bm25_raw_map,
            "from_vector": key in vector_raw_map,
        })

    fused.sort(key=lambda x: x["final_score"], reverse=True)

    # 可选 BM25 保送：把 BM25 前 N 名放到最前面，再补剩余融合排序结果
    if BM25_FORCE_KEEP_TOP_N > 0:
        bm25_top_keys = []
        for doc, _ in bm25_docs_scored[:BM25_FORCE_KEEP_TOP_N]:
            key = doc_identity(doc)
            if key not in bm25_top_keys:
                bm25_top_keys.append(key)

        priority = []
        rest = []
        for item in fused:
            if item["key"] in bm25_top_keys:
                priority.append(item)
            else:
                rest.append(item)

        priority.sort(key=lambda x: x["bm25_norm_score"], reverse=True)
        fused = priority + rest

    return fused


def evaluate_one(sample: Dict[str, Any], client: PersistentClient, embeddings) -> Dict[str, Any]:
    question = sample["question"]
    collection_name = sample["supporting_chunks"][0]["collection_name"]
    gold = gold_keys(sample)

    all_docs = load_collection_docs(client, collection_name)
    bm25_r, vectorstore = build_retrievers(collection_name, all_docs, embeddings)

    sparse_query, dense_query = maybe_rewrite_queries(question)

    t0 = time.time()
    bm25_docs_scored = get_bm25_docs_with_scores(bm25_r, sparse_query)
    vector_docs_scored = get_vector_docs_with_scores(vectorstore, dense_query)
    fused_items = fuse_results(bm25_docs_scored, vector_docs_scored)
    retrieval_time = time.time() - t0

    final_docs = [item["doc"] for item in fused_items]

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
        "bm25_candidates": len(bm25_docs_scored),
        "chroma_candidates": len(vector_docs_scored),
        "merged_candidates": len(fused_items),
        "final_candidates": len(final_docs),
        "retrieval_time_sec": round(retrieval_time, 4),
        "rerank_time_sec": 0.0,
        "fusion_weights": {
            "bm25_weight": BM25_WEIGHT,
            "vector_weight": VECTOR_WEIGHT,
            "bm25_force_keep_top_n": BM25_FORCE_KEEP_TOP_N,
        },
        "top_docs": [
            {
                "rank": i + 1,
                "source": item["doc"].metadata.get("source", ""),
                "page": item["doc"].metadata.get("page", ""),
                "element_id": item["doc"].metadata.get("element_id", ""),
                "bm25_raw_score": item["bm25_raw_score"],
                "vector_raw_score": item["vector_raw_score"],
                "bm25_norm_score": item["bm25_norm_score"],
                "vector_norm_score": item["vector_norm_score"],
                "final_score": item["final_score"],
                "from_bm25": item["from_bm25"],
                "from_vector": item["from_vector"],
                "preview": normalize_text(item["doc"].page_content)[:120],
            }
            for i, item in enumerate(fused_items)
        ],
    }

    result["hit@1"] = hit_at_k(final_docs, gold, 1)
    result["hit@3"] = hit_at_k(final_docs, gold, 3)
    result["hit@5"] = hit_at_k(final_docs, gold, 5)
    result["mrr"] = round(reciprocal_rank(final_docs, gold), 4)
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
        "fusion_config": {
            "bm25_weight": BM25_WEIGHT,
            "vector_weight": VECTOR_WEIGHT,
            "bm25_force_keep_top_n": BM25_FORCE_KEEP_TOP_N,
        },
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
    print(
        f"⚙️ 评测流程: 当前PDF(collection)内 BM25 Top-{BM25_K} + Chroma Top-{VECTOR_K} "
        f"-> 分数归一化 -> 加权融合排序"
    )
    print(
        f"⚖️ 融合权重: bm25={BM25_WEIGHT}, vector={VECTOR_WEIGHT}, "
        f"bm25_force_keep_top_n={BM25_FORCE_KEEP_TOP_N}"
    )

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
