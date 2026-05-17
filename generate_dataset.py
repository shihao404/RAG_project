import os
import json
import random
import time
from dotenv import load_dotenv
import dashscope
from chromadb import PersistentClient

# ================= 配置区 =================
TOTAL_TARGET = 1000  # 最终你想生成的数据量（建议先改成 10 测试一下）
OUTPUT_FILE = "rag_dataset.json"
MODEL_NAME = "qwen-plus"  # 请出阿里最强旗舰模型做“老师”
# ==========================================

load_dotenv()
api_key = os.getenv("DASHSCOPE_API_KEY")
if not api_key:
    raise ValueError("请在 .env 文件中设置 DASHSCOPE_API_KEY")
dashscope.api_key = api_key

# 统一的系统指令 (微调和推理时必须保持一致)
SYSTEM_INSTRUCTION = "你是一个严谨的学术问答助手。请严格根据以下检索到的参考资料回答问题。如果参考资料中未提供足够信息，请明确表示无法回答，绝不能编造内容。"


def fetch_all_chunks(persist_dir="chroma_db"):
    """把库里所有的文档片段全部捞出来备用"""
    print("📦 正在读取 Chroma 向量库中的所有学术片段...")
    client = PersistentClient(path=persist_dir)
    collections = client.list_collections()

    all_chunks = []
    for c in collections:
        collection = client.get_collection(c.name)
        data = collection.get(include=["documents"])
        if data and data['documents']:
            # 过滤掉太短的废话片段
            valid_docs = [doc for doc in data['documents'] if len(doc) > 150]
            all_chunks.extend(valid_docs)

    print(f"✅ 共提取到 {len(all_chunks)} 条有效学术片段！")
    return all_chunks


def call_qwen_max(prompt, temperature=0.7):
    """呼叫 qwen-max 老师出题"""
    try:
        response = dashscope.Generation.call(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            result_format='message',
            temperature=temperature
        )
        if response.status_code == 200:
            return response.output.choices[0].message.content.strip()
        else:
            print(f"API 失败: {response.message}")
            return None
    except Exception as e:
        print(f"请求异常: {e}")
        return None


def generate_qa_pair(five_chunks, sample_type="positive"):
    """
    核心逻辑：喂给模型 5 个片段，让它在噪声中生成问答对
    """
    # 把 5 个片段拼装成模拟检索结果
    context_text = ""
    for idx, chunk in enumerate(five_chunks):
        context_text += f"[片段 {idx + 1}]\n{chunk}\n\n"

    if sample_type == "positive":
        # === 正样本：在 5 段中找 1 段提问，考验抗干扰 ===
        prompt = f"""
你是一名严谨的计算机科学教授。以下是系统检索出的 5 段学术文献片段（其中包含噪声）。
任务：
1. 请从这 5 个片段中，挑选出具有明确核心学术观点的 1-2 个片段。
2. 针对你挑选的片段，提出一个具体的、有深度的计算机专业问题（如关于NLP、大模型、RAG等）。
3. 严格且仅基于这 5 个片段的内容，给出一个严谨、学术、详实的解答（控制在 200 字以内）。

输出格式必须严格如下（包含标识符）：
【问题】：[你生成的问题]
【回答】：[你生成的解答]

【检索到的 5 个片段】：
{context_text}
"""
    else:
        # === 负样本：喂 5 段材料，但问一个毫不相干的计算机问题，强制拒答 ===
        prompt = f"""
你是一名严谨的计算机科学教授。以下是系统检索出的 5 段学术文献片段。
任务：
1. 请提出一个具体的、看似专业的计算机科学问题，但**这个问题必须完全无法用下面的 5 个片段解答**（你可以问一个这 5 个片段完全没提到的算法、指标或机制）。
2. 【回答】部分必须严格输出这句拒答标准话术，一字不差：“抱歉，基于提供的参考资料无法回答该问题。”

输出格式必须严格如下（包含标识符）：
【问题】：[你生成的无法解答的问题]
【回答】：抱歉，基于提供的参考资料无法回答该问题。

【检索到的 5 个片段】：
{context_text}
"""

    result = call_qwen_max(prompt)
    if not result:
        return None, None, None

    try:
        # 简单粗暴的解析逻辑
        lines = result.split('\n')
        question, answer = "", ""
        for line in lines:
            if "【问题】" in line:
                question = line.split("：", 1)[-1].strip() if "：" in line else line.replace("【问题】", "").strip()
            elif "【回答】" in line:
                answer = line.split("：", 1)[-1].strip() if "：" in line else line.replace("【回答】", "").strip()

        if question and answer:
            return context_text, question, answer
        return None, None, None
    except Exception as e:
        print(f"解析大模型返回失败: {e}")
        return None, None, None


def main():
    all_chunks = fetch_all_chunks()
    if len(all_chunks) < 5:
        print("❌ 库里的文档片段太少了，不足以凑齐 5 个！请先跑爬虫多下几篇论文。")
        return

    # === 🌟 新增：断点续传逻辑 ===
    dataset = []
    if os.path.exists(OUTPUT_FILE):
        try:
            with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
                dataset = json.load(f)
            print(f"📂 检测到本地已有 {len(dataset)} 条进度，将在此基础上继续生成...")
        except:
            print("⚠️ 本地文件解析失败，将重新开始。")

    pos_target = int(TOTAL_TARGET * 0.7)
    neg_target = TOTAL_TARGET - pos_target

    # 统计已有数据
    pos_count = sum(1 for item in dataset if "抱歉，基于提供的参考资料无法回答" not in item["output"])
    neg_count = len(dataset) - pos_count

    print(f"🚀 开始生成“5选1”高难度数据集，目标: {TOTAL_TARGET} 条 (正: {pos_target}, 负: {neg_target})")
    print(f"当前进度 -> 正样本: {pos_count}/{pos_target}, 负样本: {neg_count}/{neg_target}")

    while (pos_count + neg_count) < TOTAL_TARGET:
        five_chunks = random.sample(all_chunks, 5)

        # 决定当前缺什么就生成什么
        if pos_count < pos_target and (random.random() < 0.7 or neg_count >= neg_target):
            sample_type = "positive"
        else:
            sample_type = "negative"

        print(f"⏳ 正在呼叫大模型生成第 {pos_count + neg_count + 1} 条数据 ({sample_type})...", end="\r")

        context, q, a = generate_qa_pair(five_chunks, sample_type)

        if q and a:
            formatted_input = f"【参考资料】\n{context}\n【用户问题】：{q}"
            dataset.append({
                "instruction": SYSTEM_INSTRUCTION,
                "input": formatted_input,
                "output": a
            })

            if sample_type == "positive":
                pos_count += 1
            else:
                neg_count += 1

            # === 🌟 核心保命机制：每生成一条，立刻覆盖保存一次 ===
            with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
                json.dump(dataset, f, ensure_ascii=False, indent=2)

            # 换行打印成功信息，避免和上面覆盖打印冲突
            print(f"\n✅ 成功保存！当前进度: {len(dataset)}/{TOTAL_TARGET} (正:{pos_count} 负:{neg_count})")
        else:
            # 如果因为网络问题返回了 None，给个明确的失败提示并继续
            print(f"\n⚠️ 本次请求超时或解析失败，正在重试...")

        time.sleep(1.5)  # 稍微延长一点休眠，对 API 友好，减少被强行断开的概率

    print(f"\n🎉 数据集生成完毕！共 {len(dataset)} 条！")


if __name__ == "__main__":
    main()