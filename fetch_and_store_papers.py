import os
import time
import arxiv
from app import process_pdf  # 直接复用你现成的核心入库函数

# 配置参数
PAPER_COUNT = 50  # 目标下载数量
DOWNLOAD_DIR = "downloaded_papers"
# 精准定向计算机科学下的自然语言处理和人工智能分类，并包含相关关键词
SEARCH_QUERY = 'cat:cs.CL OR cat:cs.AI AND (all:"Retrieval-Augmented Generation" OR all:"Large Language Models" OR all:"Natural Language Processing")'


def dummy_progress(msg, progress):
    """一个简单的进度回调打印函数，用于适配你的 process_pdf 接口"""
    print(f"  [处理进度 {progress * 100:.0f}%] {msg}")


def fetch_and_store():
    # 1. 创建存放 PDF 的临时目录
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)

    print(f"🔍 正在连接 arXiv API，检索 {PAPER_COUNT} 篇相关学术论文...")

    # 2. 构建 arXiv 查询客户端
    client = arxiv.Client()
    search = arxiv.Search(
        query=SEARCH_QUERY,
        max_results=PAPER_COUNT,
        sort_by=arxiv.SortCriterion.SubmittedDate,  # 获取最新的论文
        sort_order=arxiv.SortOrder.Descending
    )

    results = list(client.results(search))
    print(f"✅ 成功检索到 {len(results)} 篇论文。开始下载并灌入向量库...")

    success_count = 0

    # 3. 循环下载并入库
    for i, paper in enumerate(results):
        print(f"\n[{i + 1}/{len(results)}] 正在处理: {paper.title}")

        # 清理文件名中的非法字符
        safe_title = "".join([c if c.isalnum() else "_" for c in paper.title])[:50]
        pdf_filename = f"{safe_title}.pdf"
        pdf_path = os.path.join(DOWNLOAD_DIR, pdf_filename)

        try:
            # 下载 PDF
            if not os.path.exists(pdf_path):
                print(f"  ⬇️ 正在下载 PDF...")
                paper.download_pdf(dirpath=DOWNLOAD_DIR, filename=pdf_filename)
            else:
                print(f"  ⏭️ PDF 已存在，跳过下载。")

            # 4. 核心：调用你 app.py 里的流水线函数，直接送入 Chroma
            print(f"  🧠 开始进行文档切分与向量化入库...")
            retriever = process_pdf(pdf_path, progress_callback=dummy_progress)

            if retriever:
                success_count += 1
                print(f"  🎉 成功入库！(当前已成功 {success_count} 篇)")
            else:
                print(f"  ⚠️ 入库失败，跳过该篇。")

        except Exception as e:
            print(f"  ❌ 处理该论文时发生严重错误: {e}")

        # 礼貌性延时，防止触发 arXiv 或本地系统的并发限制
        time.sleep(2)

    print(f"\n=====================================")
    print(f"🏆 任务完成！共成功下载并向量化入库 {success_count}/{len(results)} 篇论文。")
    print(f"你的 Chroma 数据库现在已经弹药充足！")
    print(f"=====================================")


if __name__ == "__main__":
    fetch_and_store()