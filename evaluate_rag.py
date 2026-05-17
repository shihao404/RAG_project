import os
import re
import csv
import json
import time
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Tuple, Optional

# 防止部分环境线程冲突
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


# =========================
# 配置区
# =========================
DATASET_FILE = "rag_eval_dataset_single_hop.json"
OUTPUT_JSON = "rag_eval_results.json"
OUTPUT_CSV = "rag_eval_results.csv"
SUMMARY_JSON = "rag_eval_summary.json"
TOP_K_LIST = [1, 3, 5]
MAX_SAMPLES = 10          # None = 全量；调试时可设成 10
RUN_GENERATION = False       # True: 生成回答并评测；False: 只测检索
USE_CURRENT_PDF_ONLY = False  # 评测整库时建议 False
SLEEP_BETWEEN_SAMPLES = 0.0


# =========================
# 数据结构
# =========================
@dataclass
class EvalRow:
    sample_id: int
    question: str
    question_type: str
    difficulty: str
    gold_chunk_uids: str
    retrieved_chunk_uids: str
    hit_at_1: int
    hit_at_3: int
    hit_at_5: int
    mrr: float
    retrieval_time_sec: float
    generation_time_sec: float
    total_time_sec: float
    generated_answer: str
    reference_answer: str
    answer_overlap_f1: float
    answer_exact_match: int
    notes: str


# =========================
# 通用工具
# =========================
def normalize_text(text: Any) -> str:
    if text is None:
        return ""
    text = str(text).replace("\u3000", " ").replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_for_match(text: Any) -> str:
    text = normalize_text(text).lower()
    # 保留中文、英文、数字
    text = re.sub(r"[^\w\u4e00-\u9fff]", "", text)
    return text


def token_set(text: str) -> List[str]:
    text = normalize_text(text)
    # 英文按词切，中文按单字+连续英文数字块的粗粒度切分
    zh_chars = re.findall(r"[\u4e00-\u9fff]", text)
    en_words = re.findall(r"[A-Za-z0-9_]+", text.lower())
    return zh_chars + en_words


def simple_f1(pred: str, gold: str) -> float:
    p = token_set(pred)
    g = token_set(gold)
    if not p or not g:
        return 0.0
    from collections import Counter
    pc = Counter(p)
    gc = Counter(g)
    common = sum((pc & gc).values())
    if common == 0:
        return 0.0
    precision = common / len(p)
    recall = common / len(g)
    return 2 * precision * recall / (precision + recall)


def exact_match(pred: str, gold: str) -> int:
    return int(normalize_for_match(pred) == normalize_for_match(gold))


def chunk_uid_from_meta(meta: Dict[str, Any]) -> str:
    collection_name = normalize_text(meta.get("collection_name") or meta.get("source") or "")
    doc_id = normalize_text(meta.get("doc_id") or "")
    if collection_name and doc_id:
        return f"{collection_name}::{doc_id}"

    source = normalize_text(meta.get("source") or "")
    page = normalize_text(meta.get("page") or "")
    element_id = normalize_text(meta.get("element_id") or "")
    return f"{source}::p{page}::{element_id}"


def fallback_match_key(meta: Dict[str, Any]) -> Tuple[str, str, str]:
    return (
        normalize_text(meta.get("source") or ""),
        normalize_text(meta.get("page") or ""),
        normalize_text(meta.get("element_id") or ""),
    )


# =========================
# 载入项目函数
# =========================
def load_project_components():
    from utils import build_global_topk_retriever
    from app import multi_modal_rag_chain
    return build_global_topk_retriever, multi_modal_rag_chain


# =========================
# 数据集读取
# =========================
def load_dataset(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if MAX_SAMPLES is not None:
        data = data[:MAX_SAMPLES]
    return data


# =========================
# 检索评测
# =========================
def get_gold_ids_and_keys(sample: Dict[str, Any]) -> Tuple[List[str], List[Tuple[str, str, str]]]:
    gold_ids = []
    gold_keys = []
    for ch in sample.get("supporting_chunks", []):
        uid = normalize_text(ch.get("chunk_uid"))
        if uid:
            gold_ids.append(uid)
        gold_keys.append(
            (
                normalize_text(ch.get("source")),
                normalize_text(ch.get("page")),
                normalize_text(ch.get("element_id")),
            )
        )
    return gold_ids, gold_keys


def retrieve_docs(retriever, question: str):
    docs = retriever.get_relevant_documents(question)
    return docs


def evaluate_retrieval_for_sample(sample: Dict[str, Any], docs: List[Any]) -> Dict[str, Any]:
    gold_ids, gold_keys = get_gold_ids_and_keys(sample)

    retrieved_ids = []
    ranks = []

    for rank, doc in enumerate(docs, start=1):
        meta = getattr(doc, "metadata", {}) or {}
        rid = chunk_uid_from_meta(meta)
        retrieved_ids.append(rid)

        # 优先 uid 匹配，兜底 source/page/element_id 匹配
        uid_hit = rid in gold_ids if gold_ids else False
        key_hit = fallback_match_key(meta) in gold_keys
        if uid_hit or key_hit:
            ranks.append(rank)

    first_rank = min(ranks) if ranks else None
    metrics = {
        "retrieved_chunk_uids": retrieved_ids,
        "hit_at_1": int(first_rank is not None and first_rank <= 1),
        "hit_at_3": int(first_rank is not None and first_rank <= 3),
        "hit_at_5": int(first_rank is not None and first_rank <= 5),
        "mrr": (1.0 / first_rank) if first_rank else 0.0,
    }
    return metrics


# =========================
# 生成评测
# =========================
def evaluate_generation_for_sample(question: str, retriever, multi_modal_rag_chain, use_current_pdf_only: bool) -> Tuple[str, float]:
    start = time.perf_counter()
    answer = multi_modal_rag_chain(
        question,
        retriever,
        use_finetuned=False,
        use_current_pdf_only=use_current_pdf_only,
    )
    elapsed = time.perf_counter() - start
    return normalize_text(answer), elapsed


# =========================
# 汇总
# =========================
def summarize(rows: List[EvalRow]) -> Dict[str, Any]:
    if not rows:
        return {}

    n = len(rows)
    summary = {
        "num_samples": n,
        "retrieval": {
            "hit_at_1": sum(r.hit_at_1 for r in rows) / n,
            "hit_at_3": sum(r.hit_at_3 for r in rows) / n,
            "hit_at_5": sum(r.hit_at_5 for r in rows) / n,
            "mrr": sum(r.mrr for r in rows) / n,
            "avg_retrieval_time_sec": sum(r.retrieval_time_sec for r in rows) / n,
        },
        "generation": {
            "enabled": RUN_GENERATION,
            "avg_generation_time_sec": sum(r.generation_time_sec for r in rows) / n,
            "avg_total_time_sec": sum(r.total_time_sec for r in rows) / n,
            "avg_answer_overlap_f1": sum(r.answer_overlap_f1 for r in rows) / n,
            "exact_match_rate": sum(r.answer_exact_match for r in rows) / n,
        },
        "by_question_type": {},
    }

    bucket: Dict[str, List[EvalRow]] = {}
    for r in rows:
        bucket.setdefault(r.question_type, []).append(r)
    for qtype, group in bucket.items():
        m = len(group)
        summary["by_question_type"][qtype] = {
            "count": m,
            "hit_at_5": sum(x.hit_at_5 for x in group) / m,
            "mrr": sum(x.mrr for x in group) / m,
            "avg_answer_overlap_f1": sum(x.answer_overlap_f1 for x in group) / m,
        }

    return summary


# =========================
# 保存结果
# =========================
def save_results(rows: List[EvalRow], summary: Dict[str, Any]):
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in rows], f, ensure_ascii=False, indent=2)

    with open(OUTPUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()) if rows else [])
        if rows:
            writer.writeheader()
            for row in rows:
                writer.writerow(asdict(row))

    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


# =========================
# 主流程
# =========================
def main():
    dataset = load_dataset(DATASET_FILE)
    if not dataset:
        raise ValueError(f"数据集为空：{DATASET_FILE}")

    build_global_topk_retriever, multi_modal_rag_chain = load_project_components()

    print("🚀 正在构建全局检索器...")
    retriever = build_global_topk_retriever()

    rows: List[EvalRow] = []
    print(f"📊 开始评测，共 {len(dataset)} 条样本 | RUN_GENERATION={RUN_GENERATION}")

    for i, sample in enumerate(dataset, start=1):
        question = normalize_text(sample.get("question"))
        reference_answer = normalize_text(sample.get("reference_answer"))
        question_type = normalize_text(sample.get("question_type"))
        difficulty = normalize_text(sample.get("difficulty"))
        gold_ids, _ = get_gold_ids_and_keys(sample)

        print(f"\n[{i}/{len(dataset)}] {question[:80]}")

        # 1) 检索
        t0 = time.perf_counter()
        docs = retrieve_docs(retriever, question)
        retrieval_time = time.perf_counter() - t0
        retrieval_metrics = evaluate_retrieval_for_sample(sample, docs)

        # 2) 生成
        generated_answer = ""
        generation_time = 0.0
        overlap_f1 = 0.0
        em = 0
        notes = ""

        if RUN_GENERATION:
            try:
                generated_answer, generation_time = evaluate_generation_for_sample(
                    question, retriever, multi_modal_rag_chain, USE_CURRENT_PDF_ONLY
                )
                overlap_f1 = simple_f1(generated_answer, reference_answer)
                em = exact_match(generated_answer, reference_answer)
            except Exception as e:
                notes = f"generation_failed: {e}"

        total_time = retrieval_time + generation_time

        row = EvalRow(
            sample_id=int(sample.get("id", i)),
            question=question,
            question_type=question_type,
            difficulty=difficulty,
            gold_chunk_uids=" | ".join(gold_ids),
            retrieved_chunk_uids=" | ".join(retrieval_metrics["retrieved_chunk_uids"]),
            hit_at_1=retrieval_metrics["hit_at_1"],
            hit_at_3=retrieval_metrics["hit_at_3"],
            hit_at_5=retrieval_metrics["hit_at_5"],
            mrr=round(retrieval_metrics["mrr"], 6),
            retrieval_time_sec=round(retrieval_time, 4),
            generation_time_sec=round(generation_time, 4),
            total_time_sec=round(total_time, 4),
            generated_answer=generated_answer,
            reference_answer=reference_answer,
            answer_overlap_f1=round(overlap_f1, 6),
            answer_exact_match=em,
            notes=notes,
        )
        rows.append(row)

        print(
            f"  hit@1={row.hit_at_1} hit@3={row.hit_at_3} hit@5={row.hit_at_5} "
            f"mrr={row.mrr:.3f} ret={row.retrieval_time_sec:.2f}s gen={row.generation_time_sec:.2f}s"
        )

        if SLEEP_BETWEEN_SAMPLES > 0:
            time.sleep(SLEEP_BETWEEN_SAMPLES)

    summary = summarize(rows)
    save_results(rows, summary)

    print("\n✅ 评测完成")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n结果文件：{OUTPUT_JSON}, {OUTPUT_CSV}, {SUMMARY_JSON}")


if __name__ == "__main__":
    main()
