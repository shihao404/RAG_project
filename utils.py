import os
import base64
import io
import re
import sys
import time
import fitz  # pip install PyMuPDF
from typing import Dict, List, Tuple, Any
from langchain_core.documents import Document
from langchain.embeddings import DashScopeEmbeddings
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever
try:
    from langchain_community.embeddings import DashScopeEmbeddings
except ImportError:
    DashScopeEmbeddings = None


# 记录启动时间
_start_time = time.time()

# 基本日志
# 用于防止循环导入的标志和变量
QwenLLM = None  # 将在_ensure_models_loaded()中动态获取
QwenVLLM = None  # 将在_ensure_models_loaded()中动态获取
HumanMessage = None  # 全局变量，避免循环导入

# 全局变量声明 - 用于懒加载
Image = None
st = None
AIMessage = None
DashScopeEmbeddings = None
StrOutputParser = None
RunnableLambda = None
PromptTemplate = None
Document = None
load_dotenv = None
Chroma = None
PyPDFLoader = None
glob = None
np = None
pd = None

# 模块加载状态标志
_modules_loaded = False
_models_loaded = False
_basic_modules_loaded = False

# 错误收集
_loading_errors = []

# 用于在模块级别维护一个简单的内存缓存
_module_cache = {}

# 导入环境变量
try:
    from dotenv import load_dotenv
    load_dotenv()
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        print("警告：未找到DASHSCOPE_API_KEY")
except ImportError:
    print("无法导入dotenv，环境变量可能未正确加载")
    pass

# 尝试加载需要的外部依赖
try:
    if "DASHSCOPE_API_KEY" in os.environ:
        import dashscope
        dashscope.api_key = os.environ["DASHSCOPE_API_KEY"]
except ImportError:
    print("无法导入dashscope，请确保已安装: pip install dashscope")
except Exception as e:
    print(f"设置DashScope API密钥时出错: {e}")

# 懒加载函数，避免过早导入模块
def _lazy_import(module_path, attr=None):
    """
    懒加载模块或模块中的属性
    module_path: 模块路径
    attr: 要导入的属性
    """
    cache_key = f"{module_path}.{attr}" if attr else module_path
    
    if cache_key in _module_cache:
        return _module_cache[cache_key]
    
    try:
        print(f"导入模块: {module_path}{' -> ' + attr if attr else ''}")
        mod = __import__(module_path, fromlist=[attr] if attr else [])
        result = getattr(mod, attr) if attr else mod
        _module_cache[cache_key] = result
        return result
    except ImportError as e:
        print(f"无法导入 {module_path}{' -> ' + attr if attr else ''}: {e}")
        return None

# 懒加载Document类，避免循环引用
def get_document_class():
    """获取Document类，懒加载方式"""
    if 'Document' in _module_cache:
        return _module_cache['Document']
    
    try:
        from langchain_core.documents import Document
        _module_cache['Document'] = Document
        return Document
    except ImportError:
        print("无法导入Document类")
        return None

def sanitize_collection_name(filename: str, max_length: int = 63) -> str:
    """
    将任意PDF文件名或字符串转换为合法的Chroma collection_name

    参数：
    - filename: 原始文件名或字符串（推荐使用无后缀的PDF名）
    - max_length: 最大长度（Chroma限制为63）

    返回：
    - 合法、简洁、具有语义的 collection_name
    """
    # 去掉路径和文件后缀（如 .pdf）
    name = re.sub(r'[^/\\]+[\\/]', '', filename)  # 去除路径
    name = re.sub(r'\.[^.\\/:]*$', '', name)      # 去除后缀

    # 替换空格和非法字符为下划线，只保留字母、数字、_和-
    name = re.sub(r'[^a-zA-Z0-9_\-]+', '_', name)

    # 压缩连续下划线
    name = re.sub(r'_+', '_', name)

    # 去除开头结尾的下划线或连字符
    name = re.sub(r'^[_\-]+', '', name)
    name = re.sub(r'[_\-]+$', '', name)

    # 如果超过长度限制，尝试保留有意义的前缀+后缀
    if len(name) > max_length:
        # 截取前40 + 后20（可调节策略）
        name = f"{name[:40].rstrip('_')}_{name[-20:].lstrip('_')}"
        name = name[:max_length]  # 再次裁剪保证总长不超限

    return name

def extract_pdf_title(pdf_path):
    """
    改进版：从PDF第一页提取标题，过滤掉典型的 arXiv ID、DOI、分类号等大字。
    """
    try:
        doc = fitz.open(pdf_path)
        page = doc.load_page(0)
        blocks = page.get_text("dict")["blocks"]

        candidates = []
        for block in blocks:
            if "lines" in block:
                for line in block["lines"]:
                    for span in line["spans"]:
                        text = span["text"].strip()
                        size = span["size"]
                        if len(text) > 10 and size > 8:
                            # 排除典型非标题词
                            lower_text = text.lower()
                            if any(kw in lower_text for kw in ["arxiv", "doi", "v1", "v2", "cs", "math.", "stat.", "license"]):
                                continue
                            candidates.append((text, size, span["bbox"][1]))  # 加入 y 坐标（越小越靠上）

        if not candidates:
            return None

        # 按 Y 坐标靠上 + 字体大小排序（Y越小越靠上）
        candidates.sort(key=lambda x: (x[2], -x[1]))
        return candidates[0][0]
    except Exception as e:
        print(f"⚠️ 提取PDF标题失败: {e}")
        return None

def get_collection_name_from_pdf(pdf_path):
    """
    根据PDF内容或文件名自动生成合法的collection name
    """
    # 1. 优先尝试从PDF内容中提取标题
    title = extract_pdf_title(pdf_path)

    if title:
        print(f"📌 提取到标题: {title}")
        return sanitize_collection_name(title)

    # 2. fallback：用文件名生成
    filename = os.path.basename(pdf_path)
    print(f"⚠️ 未能提取标题，使用文件名代替: {filename}")
    return sanitize_collection_name(filename)


def _log_time(message):
    """记录带时间戳的消息"""
    elapsed = time.time() - _start_time
    print(f"[{elapsed:.2f}s] {message}")

def _load_basic_modules():
    """加载基本且轻量级的模块"""
    global _basic_modules_loaded, HumanMessage, Document, glob
    if not _basic_modules_loaded:
        try:
            # 仅加载最基本且轻量的模块
            from langchain_core.messages import HumanMessage
            from langchain_core.documents import Document
            import glob
            
            _basic_modules_loaded = True
            return True
        except ImportError as e:
            error_msg = f"基本模块加载失败: {e}"
            _loading_errors.append(error_msg)
            _log_time(error_msg)
            return False
    return True

# 初始化时立即加载基本模块
_basic_modules_loaded = _load_basic_modules()

def _ensure_models_loaded():
    """确保模型类已加载，但不立即导入，避免循环依赖"""
    global QwenLLM, QwenVLLM, _models_loaded
    
    if not _models_loaded:
        try:
            _log_time("尝试加载模型类...")
            from app import QwenLLM as AppQwenLLM
            from app import QwenVLLM as AppQwenVLLM
            
            QwenLLM = AppQwenLLM
            QwenVLLM = AppQwenVLLM
            _models_loaded = True
            _log_time("模型类加载成功")
            return True
        except Exception as e:
            error_msg = f"模型类加载失败: {e}"
            _loading_errors.append(error_msg)
            _log_time(error_msg)
            return False
    return True

def lazy_import(only_essentials=False):
    """
    懒加载其他较重的模块，仅在实际需要时导入
    only_essentials: 如果为True，只导入最基本的模块加快启动
    """
    global Image, st, AIMessage, DashScopeEmbeddings
    global StrOutputParser, RunnableLambda, PromptTemplate
    global load_dotenv, Chroma, PyPDFLoader, np, pd
    
    try:
        # 优先导入最必要的模块
        _log_time("懒加载基础模块...")
        from PIL import Image
        import streamlit as st
        from dotenv import load_dotenv
        
        # 确保PyPDFLoader可用，即使在only_essentials模式下也加载
        _log_time("确保PDF处理模块可用...")
        try:
            from langchain_community.document_loaders.pdf import PyPDFLoader as _PyPDFLoader
            PyPDFLoader = _PyPDFLoader
            _log_time("成功加载PyPDFLoader")
        except ImportError as e:
            _loading_errors.append(f"无法加载PyPDFLoader: {e}")
            _log_time(f"无法加载PyPDFLoader: {e}")
        
        # 如果只需要基本模块，直接返回
        if only_essentials:
            _log_time("完成基础模块加载")
            # 加载环境变量
            try:
                load_dotenv()
                _log_time("环境变量加载完成")
            except Exception as e:
                _loading_errors.append(f"环境变量加载失败: {e}")
            return True
            
        # 按需分批导入以减少一次性加载的模块数量
        _log_time("懒加载核心模块...")
        from langchain_core.messages import AIMessage
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.runnables import RunnableLambda
        from langchain_core.prompts import PromptTemplate
        
        _log_time("懒加载向量存储模块...")
        from langchain_community.embeddings import DashScopeEmbeddings
        from langchain_community.vectorstores import Chroma
        
        _log_time("懒加载数据处理模块...")
        import numpy as np
        import pandas as pd
        
        # 加载环境变量
        load_dotenv()
        _log_time("完成加载所有utils.py依赖模块")
        return True
    except ImportError as e:
        error_msg = f"导入模块失败: {e}"
        _loading_errors.append(error_msg)
        _log_time(error_msg)
        return False

def ensure_modules_loaded(only_essentials=False):
    """
    确保所需的模块已加载
    only_essentials: 如果为True，只加载最基本的模块
    """
    global _modules_loaded, _basic_modules_loaded
    
    # 先确保基本模块已加载
    if not _basic_modules_loaded:
        _basic_modules_loaded = _load_basic_modules()
    
    # 如果主要模块尚未加载，则进行懒加载
    if not _modules_loaded:
        _modules_loaded = lazy_import(only_essentials)
    
    return _modules_loaded and _basic_modules_loaded

def get_loading_errors():
    """获取模块加载过程中的错误信息"""
    return _loading_errors

def is_image_data(element):
    """检查元素是否是图像数据"""
    # 基本检查，不需要加载额外模块
    if hasattr(element, 'metadata') and 'type' in element.metadata:
        return 'image' in element.metadata['type'].lower()
    if hasattr(element, 'page_content') and element.page_content.startswith('/9j/'):
        return True
    return False

# Categorize elements by type
def categorize_elements(elements):
    """将元素分类为图像和文本"""
    # 此函数不需要额外导入，可以直接使用
    image_elements = []
    text_elements = []
    
    for element in elements:
        try:
            if is_image_data(element):
                image_elements.append(element)
            else:
                # 检查元素是否有文本内容
                if hasattr(element, "page_content") and len(element.page_content.strip()) > 0:
                    text_elements.append(element)
                elif hasattr(element, "text") and len(element.text.strip()) > 0:
                    # 转换为Document格式
                    if not _basic_modules_loaded:
                        _load_basic_modules()
                    
                    if Document is not None:
                        doc = Document(page_content=element.text)
                        text_elements.append(doc)
                    else:
                        text_elements.append(element)
        except Exception as e:
            print(f"处理元素时出错: {e}")
            continue
                
    return image_elements, text_elements

# Generate summaries of text elements
def generate_text_summaries(text_elements, image_elements=None, summarize_texts=True):
    """
    生成文本元素的摘要
    text_elements: 文本元素列表
    image_elements: 图像元素列表
    summarize_texts: 是否对文本进行摘要
    """
    # 确保依赖模块已加载
    if not ensure_modules_loaded():
        print("加载依赖模块失败，将返回原始文本")
        return text_elements, image_elements
        
    # 确保模型已加载
    if not _ensure_models_loaded():
        print("加载模型失败，将返回原始文本")
        return text_elements, image_elements
    
    # 创建文本摘要模型
    try:
        llm = QwenLLM(
            model="qwen-turbo",
            temperature=0,
            max_tokens=1024
        )
    except Exception as e:
        print(f"创建LLM实例失败: {e}")
        return text_elements, image_elements
    
    # 摘要文本
    text_summaries = []
    if summarize_texts and text_elements:
        print(f"开始生成 {len(text_elements)} 个文本摘要...")
        # 限制摘要数量以节省API调用
        text_to_summarize = text_elements[:20] if len(text_elements) > 20 else text_elements
        
        for i, text in enumerate(text_to_summarize):
            try:
                # 获取文本内容
                text_content = text.page_content if hasattr(text, "page_content") else str(text)
                
                # 如果文本过短，直接使用原文
                if len(text_content) < 200:
                    text_summaries.append(text)
                    continue
                
                summary_prompt = (
                    "下面是研究论文的文本摘录。请用3-5句话总结其中的要点、方法或发现。"
                    "使用中性、事实的语气。\n\n"
                    f"{text_content}"
                )
                
                # 调用LLM生成摘要
                summary = llm._call(prompt=summary_prompt)
                
                # 创建摘要文档
                summary_doc = Document(
                    page_content=summary,
                    metadata=text.metadata if hasattr(text, "metadata") else {}
                )
                text_summaries.append(summary_doc)
                print(f"已完成第 {i+1}/{len(text_to_summarize)} 个文本摘要")
            except Exception as e:
                print(f"生成文本摘要失败: {e}")
                text_summaries.append(text)
    else:
        text_summaries = text_elements
    
    # 图像不需要摘要，直接返回
    return text_summaries, image_elements

# 生成图像摘要
def generate_img_summaries(image_elements):
    """
    使用视觉语言模型生成图像摘要
    image_elements: 图像元素列表
    """
    # 确保必要模块已加载
    if not ensure_modules_loaded():
        print("加载依赖模块失败，将返回原始图像")
        return [], image_elements
        
    # 确保模型已加载
    if not _ensure_models_loaded():
        print("加载模型失败，将返回原始图像")
        return [], image_elements
    
    if not image_elements:
        return [], []
    
    # 创建图像摘要模型
    try:
        img_llm = QwenVLLM(
            model="qwen-vl-plus",
            temperature=0,
            max_tokens=512
        )
    except Exception as e:
        print(f"创建图像LLM实例失败: {e}")
        return [], image_elements
    
    img_summaries = []
    img_base64_list = []
    
    print(f"开始生成 {len(image_elements)} 个图像摘要...")
    # 限制处理数量以节省API调用
    images_to_process = image_elements[:5] if len(image_elements) > 5 else image_elements
    
    for i, img_doc in enumerate(images_to_process):
        try:
            print(f"处理第 {i+1}/{len(images_to_process)} 个图像...")
            
            # 获取图像内容
            img_base64 = img_doc.page_content if hasattr(img_doc, "page_content") else ""
            if not img_base64 or not isinstance(img_base64, str) or not img_base64.startswith('/9j/'):
                print(f"跳过无效图像 {i+1}")
                continue
            
            # 构建包含图像的提示
            img_tag = f'<img src="data:image/jpeg;base64,{img_base64}">'
            prompt = f"{img_tag}\n\n请详细分析并描述这张图像，包括它可能是什么类型的图表、表格或图形，以及其中包含的主要信息。"
            
            # 调用视觉语言模型分析图像
            summary = img_llm._call(prompt=prompt)
            
            # 创建摘要文档
            summary_doc = Document(
                page_content=summary,
                metadata=img_doc.metadata if hasattr(img_doc, "metadata") else {"type": "image_summary"}
            )
            
            img_summaries.append(summary_doc)
            img_base64_list.append(img_base64)
            print(f"已完成第 {i+1}/{len(images_to_process)} 个图像摘要")
        except Exception as e:
            print(f"生成图像摘要失败: {e}")
            continue
    
    return img_summaries, img_base64_list

BM25_WEIGHT = 0.7
VECTOR_WEIGHT = 0.3
RETRIEVAL_TOP_K = 5
BM25_K = 20
VECTOR_K = 20

def doc_key_from_metadata(meta: Dict[str, Any]) -> Tuple[str, str, str]:
    source = str(meta.get("source", ""))
    page = str(meta.get("page", ""))
    element_id = str(meta.get("element_id", ""))
    return source, page, element_id


def doc_identity(doc: Document) -> Tuple[str, str, str]:
    meta_key = doc_key_from_metadata(doc.metadata)
    if any(meta_key):
        return meta_key
    return ("__content__", doc.page_content.strip(), "")


def min_max_normalize(score_map: Dict[Tuple[str, str, str], float]) -> Dict[Tuple[str, str, str], float]:
    if not score_map:
        return {}

    values = list(score_map.values())
    min_v = min(values)
    max_v = max(values)

    # 全部一样
    if max_v - min_v < 1e-12:
        # 如果全是 0 或接近 0，说明 BM25/向量这一路没有提供有效区分度
        if abs(max_v) < 1e-12 and abs(min_v) < 1e-12:
            return {k: 0.0 for k in score_map}
        # 非零常数分数：统一给 1
        return {k: 1.0 for k in score_map}

    normalized = {}
    for k, v in score_map.items():
        nv = (v - min_v) / (max_v - min_v)
        if nv < 0:
            nv = 0.0
        elif nv > 1:
            nv = 1.0
        normalized[k] = nv
    return normalized


def get_bm25_docs_with_scores(bm25_retriever, query: str, top_k: int = BM25_K):
    tokens = bm25_retriever.preprocess_func(query)
    raw_scores = bm25_retriever.vectorizer.get_scores(tokens)

    scored = list(zip(bm25_retriever.docs, raw_scores))
    scored.sort(key=lambda x: x[1], reverse=True)

    top_scored = [(doc, float(score)) for doc, score in scored[:top_k]]
    return top_scored


def get_vector_docs_with_scores(vectorstore, query: str, top_k: int = VECTOR_K):
    # Chroma 返回 distance，越小越好；这里取负数，后面统一做 min-max
    docs_with_distance = vectorstore.similarity_search_with_score(query, k=top_k)
    return [(doc, float(-distance)) for doc, distance in docs_with_distance]


def fuse_retrieval_results(
    bm25_docs_scored,
    vector_docs_scored,
    bm25_weight: float = BM25_WEIGHT,
    vector_weight: float = VECTOR_WEIGHT,
):
    all_doc_map = {}
    bm25_raw_map = {}
    vector_raw_map = {}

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

        final_score = bm25_weight * bm25_norm + vector_weight * vector_norm

        fused.append({
            "doc": doc,
            "key": key,
            "bm25_raw_score": bm25_raw_map.get(key),
            "vector_raw_score": vector_raw_map.get(key),
            "bm25_norm_score": bm25_norm,
            "vector_norm_score": vector_norm,
            "final_score": final_score,
        })

    fused.sort(key=lambda x: x["final_score"], reverse=True)
    return fused
def create_multi_vector_retriever(docs, collection_name=None):
    """
    创建或加载多向量检索器：
    - 如果collection已存在，则直接加载
    - 如果不存在，则插入新文档构建
    """

    from chromadb import PersistentClient
    from langchain_community.vectorstores import Chroma
    from langchain_community.retrievers import BM25Retriever

    class FusionRetriever:
        def __init__(self, bm25_retriever, vectorstore, top_k=5, bm25_weight=0.7, vector_weight=0.3):
            self.bm25_retriever = bm25_retriever
            self.vectorstore = vectorstore
            self.top_k = top_k
            self.bm25_weight = bm25_weight
            self.vector_weight = vector_weight

        def get_relevant_documents(self, query, sparse_query=None, dense_query=None):
            sparse_query = sparse_query or query
            dense_query = dense_query or query

            bm25_docs_scored = get_bm25_docs_with_scores(self.bm25_retriever, sparse_query, top_k=BM25_K)
            vector_docs_scored = get_vector_docs_with_scores(self.vectorstore, dense_query, top_k=VECTOR_K)

            fused = fuse_retrieval_results(
                bm25_docs_scored,
                vector_docs_scored,
                bm25_weight=self.bm25_weight,
                vector_weight=self.vector_weight,
            )

            return [item["doc"] for item in fused[:self.top_k]]

    if not docs or len(docs) == 0:
        print("❌ 无文档，无法创建检索器")
        return None

    # === 🚀 彻底本地化：加载本地 BGE-m3 向量模型 ===
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        print("⚙️ 正在从本地文件夹加载 BGE-m3 向量模型...")
        embeddings = HuggingFaceEmbeddings(
            model_name="models/bge-m3",  # 👉 指向本地文件夹
            model_kwargs={'device': 'cpu'},  # 用 4060 显卡加速
            encode_kwargs={'normalize_embeddings': True}
        )
    except Exception as e:
        print(f"❌ 加载本地向量模型失败: {e}")
        raise e  # 抛出异常，防止后面引用空变量

    if not collection_name:
        collection_name = "default"
    else:
        # 清理非法字符
        import re
        collection_name = re.sub(r'[^\w\-_]', '_', collection_name)

    client = PersistentClient(path="chroma_db")
    existing_names = [c.name for c in client.list_collections()]

    if collection_name in existing_names:
        print(f"📦 已存在 collection: {collection_name}，直接加载 Chroma")
        vectorstore = Chroma(
            collection_name=collection_name,
            persist_directory="chroma_db",
            embedding_function=embeddings
        )
        chroma_retriever = vectorstore.as_retriever(search_kwargs={"k": 20})
    else:
        # 过滤合法文本段落
        valid_docs = []
        for doc in docs:
            text = doc.page_content.strip() if hasattr(doc, "page_content") else ""
            if 1 <= len(text) <= 2048:
                valid_docs.append(doc)
            else:
                print(f"⚠️ 跳过长度不合法的段落，长度={len(text)}")

        print(f"⚙️ 创建新向量库: {collection_name}，共 {len(valid_docs)} 条段落")
        vectorstore = Chroma.from_documents(
            documents=valid_docs,
            embedding=embeddings,
            collection_name=collection_name,
            persist_directory="chroma_db"
        )
        chroma_retriever = vectorstore.as_retriever(search_kwargs={"k": 20})

    # 💡 无论 Chroma 是新建还是加载缓存，都必须现场用 docs 重建一次 BM25！
    valid_docs_for_bm25 = []
    for doc in docs:
        text = doc.page_content.strip() if hasattr(doc, "page_content") else ""
        if 1 <= len(text) <= 2048:
            valid_docs_for_bm25.append(doc)

    print(f"⚙️ 正在构建 BM25 关键词检索器，文档数: {len(valid_docs_for_bm25)}")

    def custom_bm25_preprocess(text):
        import re
        # 将非字母数字的字符全部替换为空格，完美解决中英混排与标点粘连问题
        clean_text = re.sub(r'[^\w\s]', ' ', text)
        return clean_text.lower().split()

    bm25_retriever = BM25Retriever.from_documents(
        valid_docs_for_bm25,
        preprocess_func=custom_bm25_preprocess
    )
    bm25_retriever.k = 20  # BM25 也捞 20 个

    # 融合检索器
    print("🚀 启用混合检索 (BM25 + Chroma)...")
    return FusionRetriever(
        bm25_retriever=bm25_retriever,
        vectorstore=vectorstore,
        top_k=5,
        bm25_weight=0.7,
        vector_weight=0.3,
    )

####
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

import traceback
def refine_context_with_qwen(context_text, model_name="qwen-plus", temperature=0.3):
    """
    使用Qwen模型优化和润色背景材料，自动去除重复段落、格式错误等问题

    参数：
    - context_text: 原始背景材料（未经清洗）
    - model_name: 使用的模型名称（默认qwen-plus）
    - temperature: 生成温度

    返回：
    - 优化后的背景材料字符串
    """
    try:
        from app import QwenLLM
        # 构造提示词
        prompt = f"""你是一名学术写作助手。以下是用户提供的背景材料，它可能包含重复段落、无效内容、编号或格式混乱。请你清洗并优化这段材料，使其：
- 表达清晰、逻辑通顺
- 去除重复段落或冗余信息
- 删除无意义编号或乱码
- 保持原始事实内容不变
- 简洁概括
请输出优化后的背景材料内容，不要添加额外解释。

【原始材料】
{context_text}

【优化后的材料】：
"""

        # 调用模型（Qwen）
        llm = QwenLLM(model=model_name, temperature=temperature, max_tokens=1024)
        cleaned = llm._call(prompt=prompt)

        return cleaned.strip()
    except Exception as e:
        print(f"❌ 调用Qwen优化材料失败: {e}")
        traceback.print_exc()
        return context_text  # fallback 返回原始材料


class MultiVectorRetrieverTopK:
    def __init__(self, collection_names, embedding_fn, persist_dir="chroma_db", top_k=5, per_store_k=3, score_threshold=0.5):
        self.top_k = top_k
        self.per_store_k = per_store_k
        self.score_threshold = score_threshold
        self.collection_names = collection_names
        self.persist_dir = persist_dir
        self.embedding_fn = embedding_fn

        self.vectorstores = [
            Chroma(
                collection_name=name,
                persist_directory=persist_dir,
                embedding_function=embedding_fn
            )
            for name in collection_names
        ]

    def get_relevant_documents(self, query):
        query_embedding = self.embedding_fn.embed_query(query)
        doc_scores = []

        for vs, name in zip(self.vectorstores, self.collection_names):
            try:
                results = vs._collection.query(
                    query_embeddings=[query_embedding],
                    n_results=self.per_store_k,
                    include=["documents", "distances", "metadatas"]
                )
                num_hits = len(results["documents"][0])
                print(f"🔍 {name} 命中 {num_hits} 条（未过滤）")
                for doc, score, meta in zip(results["documents"][0], results["distances"][0], results["metadatas"][0]):
                    print(f"    - 距离值 raw: {score!r}, 类型: {type(score)}")  # ✅ 就加在这里！

                    try:
                        score_val = float(score)
                        doc_scores.append({
                            "page_content": doc,
                            "score": score_val,
                            "source": name,
                            "metadata": meta
                        })
                    except Exception as e:
                        print(f"⚠️ 非法相似度值跳过: {score} ({type(score)}), 错误: {e}")

            except Exception as e:
                print(f"⚠️ 向量库 {name} 查询失败: {e}")

        print(f"✅ 过滤后保留 {len(doc_scores)} 条文档（相似度 <= {self.score_threshold}）")

        # 1. 先把粗排的结果组装成 Document 列表
        candidate_docs = [
            Document(
                page_content=item["page_content"],
                metadata={"source": item["source"], "raw_score": item["score"], **item.get("metadata", {})}
            )
            for item in doc_scores
        ]

        # 2. 如果海选结果为空，直接返回空
        if not candidate_docs:
            return []

        # 直接按 distance 排序。distance 越小越好
        doc_scores.sort(key=lambda x: x["score"])

        final_top_docs = [
            Document(
                page_content=item["page_content"],
                metadata={"source": item["source"], "raw_score": item["score"], **item.get("metadata", {})}
            )
            for item in doc_scores[:self.top_k]
        ]

        print("📌 取消 reranker 后的全局检索 Top 文档如下：")
        for i, doc in enumerate(final_top_docs):
            content_full = doc.page_content.strip().replace("\n", " ")
            print(f"[{i + 1}] PDF: {doc.metadata.get('source', 'unknown')}")
            print(f"    内容: {content_full}")
            print("-" * 100)

        return final_top_docs

#带pdf文件名标签的“壳子”，内部实际上还是retriever
class PDFAwareRetriever:
    def __init__(self, retriever, pdf_name):
        self.retriever = retriever
        self.pdf_name = pdf_name

    def get_relevant_documents(self, query):
        return self.retriever.get_relevant_documents(query)


def build_global_topk_retriever(persist_dir="chroma_db", top_k=5):
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from chromadb import PersistentClient

    print("⚙️ 正在从本地文件夹加载 BGE-m3 向量模型 (全局检索)...")
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name="models/bge-m3",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
    except Exception as e:
        print(f"❌ 加载本地向量模型失败: {e}")
        raise e

    client = PersistentClient(path=persist_dir)
    collections = client.list_collections()
    collection_names = [c.name for c in collections]

    return MultiVectorRetrieverTopK(
        collection_names=collection_names,
        embedding_fn=embeddings,
        persist_dir=persist_dir,
        top_k=top_k,
        per_store_k=10,
        score_threshold=1.0
    )

def looks_like_base64(sb):
    """Check if the string looks like base64"""
    return re.match("^[A-Za-z0-9+/]+[=]{0,2}$", sb) is not None

def resize_base64_image(base64_string, size=(128, 128)):
    """
    调整base64编码图像的大小
    """
    if not base64_string:
        return ""
    
    try:
        # 确保依赖模块已加载
        if "PIL.Image" not in sys.modules:
            from PIL import Image
        
        # 解码base64字符串
        binary_data = base64.b64decode(base64_string)
        image = Image.open(io.BytesIO(binary_data))
        
        # 调整大小
        image = image.resize(size, Image.LANCZOS)
        
        # 再次编码为base64
        buffered = io.BytesIO()
        image.save(buffered, format=image.format if image.format else "JPEG")
        return base64.b64encode(buffered.getvalue()).decode()
    except Exception as e:
        print(f"调整图像大小失败: {e}")
        return base64_string

def split_image_text_types(docs):
    """
    Split the docs into images and texts/tables
    """
    images = []
    texts = []

    # Convert to list if it's not already
    if not isinstance(docs, list):
        docs = [docs]

    # Process each document
    for doc in docs:
        # Check if it's an image
        if is_image_data(doc):
            images.append(doc.metadata["base64"])
        else:
            # It's a text or table
            if "text" in doc.metadata:
                texts.append(doc.metadata["text"])
            else:
                texts.append(doc.page_content)

    return {"images": images, "texts": texts}

# 修改缓存装饰器的实现，避免在模块级别使用st
def data_loader_wrapper(pdf_path):
    """用于缓存装饰器的包装函数，确保模块已经加载"""
    # 确保依赖模块已加载
    ensure_modules_loaded()
    # 此时st应该已经导入
    if st is not None:
        return _data_loader_with_cache(pdf_path)
    else:
        return _data_loader(pdf_path)

# 添加一个带缓存的版本
def _data_loader_with_cache(pdf_path):
    """带缓存的数据加载函数"""
    # 这个函数只有在st导入后才会被调用
    @st.cache_data(ttl=3600)
    def cached_loader(path):
        return _data_loader(path)
    return cached_loader(pdf_path)

def is_high_quality_paragraph(text):
    """
    判断段落是否是高质量内容：
    - 过滤掉乱码、引用堆积、图注、会议信息等无关内容
    - 只保留可能含语义信息的正文内容
    """
    text = text.strip()

    # 1. 去掉过短文本（纯符号或标点）
    if len(text) < 30:
        return False

    # 2. ASCII乱码检测（典型：innerHTML, ASCII, Summary() 等）
    if re.search(r'(innerHTML|ASCII|Summary\(\)|stupcida|wieder emp)', text, re.IGNORECASE):
        return False

    # 3. 会议标注、年份+作者+模型堆叠（如 COLM 2024, arXiv, Conference 等）
    if re.search(r'(Published as a conference paper|arXiv:\d+|COLM \d{4}|Conference|Workshop)', text, re.IGNORECASE):
        return False

    # 4. 图注识别（如 Figure 3: xxx, Table 4. xxx）
    if re.match(r'^(Figure|Fig\.?|Table)\s*\d+[\.:]', text, re.IGNORECASE):
        return False

    # 5. 文献引用堆积（如 Zhao et al. [193], Gao et al. [41]...）
    if re.findall(r"\bet al\.\b", text) and text.count("[") >= 2:
        return False

    # 6. 区域坐标描述或公式结构
    if re.search(r'\[\d{2,},\s*\d{2,},\s*\d{2,},\s*\d{2,}\]', text):
        return False

    return True

# 实际的数据加载逻辑
def _data_loader(pdf_path):
    """实际的数据加载函数"""
    print(f"开始处理PDF文件: {pdf_path}")
    # extract images from documents using unstructured library
    image_path = "./figures"
    os.makedirs(image_path, exist_ok=True)
    print("创建图片目录")
    
    # 使用 PyPDFLoader 替代 unstructured 中的 partition_pdf
    try:
        print(f"尝试使用 PyPDFLoader 处理 PDF: {pdf_path}")
        if not ensure_modules_loaded():
            print("依赖模块未加载，无法处理PDF")
            return [], [], [], [], [], []
            
        loader = PyPDFLoader(pdf_path)  # 直接使用文件路径
        pages = loader.load()
        print(f"成功加载 PDF，共 {len(pages)} 页")
        
        # 将页面转换为与 partition_pdf 类似的格式
        pdf_elements = []
        for page in pages:
            # 添加文本元素
            text_element = Document(
                page_content=page.page_content,
                metadata={"source": pdf_path, "category": "Text"}
            )
            pdf_elements.append(text_element)
        
        print(f"提取了 {len(pdf_elements)} 个文本元素")
    except Exception as e:
        print(f"PDF 处理失败: {e}")
        # 如果失败，返回空结果
        return [], [], [], [], [], []
    
    # extract tables and texts (可能没有表格，因为 PyPDFLoader 不会提取表格)
    print("分类文本和表格...")
    image_elements, text_elements = categorize_elements(pdf_elements)
    print(f"找到 {len(text_elements)} 个文本段落和 {len(image_elements)} 个图像")
    
    # Get text & table summaries
    print("生成文本和表格摘要...")
    text_summaries, image_summaries = generate_text_summaries(text_elements, image_elements, summarize_texts=True)
    print("摘要生成完成")
    
    # 尝试从图像目录获取图像
    try:
        # Image summaries 
        print("处理图片...")
        img_base64_list, image_summaries = [], []
        if os.path.exists(image_path):
            img_base64_list, image_summaries = generate_img_summaries(image_elements)
            print(f"处理了 {len(img_base64_list)} 张图片")
    except Exception as e:
        print(f"图片处理失败: {e}")
        img_base64_list, image_summaries = [], []

    return text_summaries, text_elements, image_summaries, image_elements, img_base64_list

# 修改检索器缓存函数
def retriever_func_wrapper(*args):
    """用于缓存装饰器的包装函数，确保模块已经加载"""
    # 确保依赖模块已加载
    ensure_modules_loaded()
    
    # 适应不同参数数量的情况
    if len(args) == 1 and isinstance(args[0], list):
        # 新版调用方式：直接传递文档列表
        documents = args[0]
        return _retriever_func_new(documents)
    elif len(args) >= 4:
        # 旧版调用方式：多个参数
        # 提取参数
        text_summaries = args[0] if len(args) > 0 else []
        texts = args[1] if len(args) > 1 else []
        image_summaries = args[2] if len(args) > 2 else []
        image_elements = args[3] if len(args) > 3 else []
        img_base64_list = args[4] if len(args) > 4 else []
        
        return _retriever_func_old(text_summaries, texts, image_summaries, image_elements, img_base64_list)
    else:
        print("参数格式不正确，无法创建检索器")
        return None

# 新版检索器创建函数
def _retriever_func_new(documents):
    """
    基于文档列表创建检索器
    documents: 文档列表
    """
    print(f"使用新版创建检索器，包含 {len(documents)} 个文档")
    # 确保依赖模块已加载
    if not ensure_modules_loaded():
        print("依赖模块未加载，无法创建检索器")
        return None
    
    try:
        # 创建随机集合名称
        pdf_path = documents[0].metadata.get("source", "default.pdf")
        collection_name = get_collection_name_from_pdf(pdf_path)
        
        # 创建检索器
        retriever = create_multi_vector_retriever(documents, collection_name=collection_name)
        print(f"成功创建检索器: {collection_name}")
        return retriever
    except Exception as e:
        print(f"创建检索器失败: {e}")
        import traceback
        print(traceback.format_exc())
        return None

# 旧版检索器创建逻辑
def _retriever_func_old(text_summaries, texts, image_summaries, image_elements, img_base64_list):
    """旧版检索器创建函数，兼容性保留"""
    print("使用旧版创建检索器")
    if not ensure_modules_loaded():
        print("依赖模块未加载，无法创建检索器")
        return None
    
    # 将参数整合为文档列表
    documents = []
    
    # 添加文本摘要文档
    if text_summaries and texts:
        for i, (summary, text) in enumerate(zip(text_summaries, texts)):
            if hasattr(text, "metadata"):
                metadata = text.metadata.copy()
            else:
                metadata = {"source": "text", "element_id": i}
            
            if hasattr(summary, "page_content"):
                summary_content = summary.page_content
            else:
                summary_content = str(summary)
                
            doc = Document(
                page_content=summary_content,
                metadata=metadata
            )
            documents.append(doc)
    
    # 添加图像摘要文档
    if image_summaries and image_elements:
        for i, (summary, img_element) in enumerate(zip(image_summaries, image_elements)):
            # 获取图像base64数据
            if hasattr(img_element, "page_content"):
                img_base64 = img_element.page_content
            else:
                img_base64 = ""
                
            if hasattr(summary, "page_content"):
                summary_content = summary.page_content
            else:
                summary_content = str(summary)
                
            # 创建元数据，包含图像数据
            if hasattr(img_element, "metadata"):
                metadata = img_element.metadata.copy()
            else:
                metadata = {"source": "image", "element_id": i}
            
            # 确保元数据包含图像数据的引用
            metadata["base64"] = img_base64
            metadata["is_image"] = True
            
            doc = Document(
                page_content=summary_content,
                metadata=metadata
            )
            documents.append(doc)
    
    # 创建检索器
    return _retriever_func_new(documents)

# 保存上传的文件
def save_upload_file(uploaded_file):
    """
    保存上传的文件到本地
    """
    # 创建临时目录
    if not os.path.exists("temp"):
        os.makedirs("temp")
        
    # 保存文件
    file_path = os.path.join("temp", uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    print(f"文件已保存到: {file_path}")
    return file_path

# 数据加载函数
def data_loader(pdf_path):
    """
    加载PDF文件并提取元素
    pdf_path: PDF文件路径
    """
    # 仅在需要时导入
    Document = get_document_class()
    
    print(f"开始处理PDF文件: {pdf_path}")
    
    # 检查文件是否存在
    if not os.path.exists(pdf_path):
        print(f"文件不存在: {pdf_path}")
        return []
    
    # 创建一个空的文档列表
    documents = []
    
    # 先尝试使用标准方法处理PDF
    try:
        print(f"尝试使用PyPDFLoader处理PDF: {pdf_path}")
        
        # 尝试导入PyPDFLoader
        try:
            PyPDFLoader = _lazy_import('langchain_community.document_loaders.pdf', 'PyPDFLoader')
            if PyPDFLoader is None:
                raise ImportError("无法导入PyPDFLoader")
        except ImportError as e:
            print(f"导入失败: {e}")
            raise
            
        # 检查Document类
        if Document is None:
            Document = get_document_class()
            if Document is None:
                raise ImportError("无法获取Document类")
                
        # 处理PDF
        loader = PyPDFLoader(pdf_path)
        print("成功创建PyPDFLoader实例")
        pages = loader.load()
        print(f"成功加载PDF，共 {len(pages)} 页")

        # 定义分块器
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1200,
            chunk_overlap=200,
            separators=["\n\n", "\n", ".", "。"]
        )

        pdf_documents = []
        for i, page in enumerate(pages):  # i为第几页
            # --- 新增：文本平滑处理 ---
            raw_text = page.page_content
            # 1. 修复连字符换行引起的断词 (例如 "base-\nline" -> "baseline")
            smoothed_text = re.sub(r'-\s*\n\s*', '', raw_text)
            # 2. 将剩余的单换行符替换为空格（保留真正的双换行段落），防止一句话被截断
            smoothed_text = re.sub(r'(?<!\n)\n(?!\n)', ' ', smoothed_text)

            # 使用分块器对平滑后的内容进行切分
            splits = splitter.split_text(smoothed_text)
            for j, chunk in enumerate(splits):#j为第几段
                if is_high_quality_paragraph(chunk):
                    text_element = Document(
                        page_content=chunk,
                        metadata={
                            "source": pdf_path,
                            "page": i + 1,
                            "type": "text",
                            "element_id": f"{i}-{j}"
                        }
                    )
                    pdf_documents.append(text_element)
                else:
                    print(f"⚠️ 过滤掉低质量段落: {chunk[:50]}...")
        
        print(f"PyPDFLoader提取了 {len(pdf_documents)} 个文本元素")
        
        # 如果成功提取了内容，添加到文档列表
        if pdf_documents:
            documents.extend(pdf_documents)
            
    except Exception as e:
        print(f"PyPDFLoader处理失败: {e}")
        import traceback
        print(traceback.format_exc())
    
    # 如果标准方法失败，尝试使用unstructured库
    if not documents:
        try:
            # 使用unstructured库提取元素
            print(f"尝试使用unstructured处理PDF: {pdf_path}")
            
            try:
                partition_pdf = _lazy_import('unstructured.partition.pdf', 'partition_pdf')
                if partition_pdf is None:
                    raise ImportError("无法导入partition_pdf")
            except ImportError:
                print("未安装unstructured库，无法提取PDF内容")
                # 尝试备用方法
                return _create_fallback_document(pdf_path, Document)
                
            # 检查Document类
            if Document is None:
                Document = get_document_class()
                if Document is None:
                    raise ImportError("无法获取Document类")
            
            # 处理PDF
            elements = partition_pdf(
                pdf_path,
                strategy="fast",
                extract_images_in_pdf=True,
                infer_table_structure=True,
                extract_image_block_types=["Image"],
                vision_api=None
            )
            print(f"提取了 {len(elements)} 个元素")
            
            # 转换为Document对象
            unstructured_documents = []
            for i, element in enumerate(elements):
                try:
                    # 提取元素内容和元数据
                    if hasattr(element, "text"):
                        # 文本元素
                        doc = Document(
                            page_content=element.text,
                            metadata={
                                "source": pdf_path,
                                "page": getattr(element, "metadata", {}).get("page_number", 0),
                                "type": "text",
                                "element_id": i
                            }
                        )
                        unstructured_documents.append(doc)
                    elif hasattr(element, "image"):
                        # 图像元素
                        # 将图像转换为base64
                        try:
                            from PIL import Image
                            import base64
                            import io
                            
                            img = element.image
                            buffered = io.BytesIO()
                            img.save(buffered, format="JPEG")
                            img_base64 = base64.b64encode(buffered.getvalue()).decode()
                            
                            doc = Document(
                                page_content=img_base64,
                                metadata={
                                    "source": pdf_path,
                                    "page": getattr(element, "metadata", {}).get("page_number", 0),
                                    "type": "image",
                                    "element_id": i
                                }
                            )
                            unstructured_documents.append(doc)
                        except Exception as img_err:
                            print(f"处理图像时出错: {img_err}")
                except Exception as e:
                    print(f"处理元素 {i} 时出错: {e}")
                    continue
            
            print(f"成功转换 {len(unstructured_documents)} 个元素为Document对象")
            documents.extend(unstructured_documents)
        except Exception as e:
            print(f"unstructured处理失败: {e}")
            import traceback
            print(traceback.format_exc())
    
    # 如果所有方法都失败，创建一个简单的文档
    if not documents:
        return _create_fallback_document(pdf_path, Document)
    
    return documents

def _create_fallback_document(pdf_path, Document=None):
    """创建一个简单的文档，当所有方法都失败时使用"""
    print(f"所有PDF处理方法均失败，创建一个简单文档表示文件")
    
    # 尝试获取Document类
    if Document is None:
        Document = get_document_class()
        if Document is None:
            print("无法获取Document类，无法创建文档")
            return []
            
    # 检查文件大小
    try:
        file_size = os.path.getsize(pdf_path)
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # 创建一个简单的文档
        doc = Document(
            page_content=f"这是文件 {os.path.basename(pdf_path)} 的引用。文件大小: {file_size} 字节。时间戳: {timestamp}",
            metadata={
                "source": pdf_path,
                "type": "text",
                "element_id": 0,
                "is_fallback": True
            }
        )
        return [doc]
    except Exception as e:
        print(f"创建简单文档失败: {e}")
        return []


from chromadb import PersistentClient

def list_all_collections(persist_dir="chroma_db"):
    """
    列出当前 chroma_db 中所有 collection 名字
    """
    from chromadb import PersistentClient
    client = PersistentClient(path=persist_dir)
    collections = client.list_collections()

    if not collections:
        print("⚠️ 当前没有任何向量库")
        return []

    # 👉 核心修改：提取每个对象里面的 .name 属性
    collection_names = [c.name for c in collections]

    print("📂 当前已有向量库（collection names）:")
    for name in collection_names:
        print(f" - {name}")

    # 返回纯字符串列表，这样网页 UI (st.write) 里显示的也会变干净
    return collection_names

#提取图号（从问题中）
def extract_figure_number(question: str):
    question = question.lower()

    # 英文形式：figure / fig. / table
    match = re.search(r'(figure|fig\.?|table)\s*(\d+)', question)
    if match:
        label = match.group(1).replace("fig.", "figure").capitalize()
        number = int(match.group(2))
        return label, number

    # 中文形式：图3、第3图、表5、第5表
    match_cn = re.search(r'(第)?\s*(\d+)\s*(图|表)', question)
    if match_cn:
        number = int(match_cn.group(2))
        label_cn = match_cn.group(3)
        label = "Figure" if label_cn == "图" else "Table"
        return label, number

    # 另一种形式：图3、表2（无“第”字）
    match_alt = re.search(r'(图|表)\s*(\d+)', question)
    if match_alt:
        label = "Figure" if match_alt.group(1) == "图" else "Table"
        number = int(match_alt.group(2))
        return label, number

    return None, None

bge_m3_model = None
bge_m3_model = None

def rerank_with_bge_m3(question: str, docs: list, top_n: int = 10):
    """
    用 bge-m3 模型对候选文档打分、排序，并去除完全重复段落
    :param question: 中文问题
    :param docs: langchain Document 对象列表
    :param top_n: 保留Top-N（在打分后初步筛选top_n，再去重）
    :return: 排序后且去重的文档列表（数量不一定等于top_n）
    """
    global bge_m3_model
    if bge_m3_model is None:
        bge_m3_model = CrossEncoder("models/bge-m3", device="cpu")

    # 1. 对所有段落进行打分
    pairs = [[question, doc.page_content] for doc in docs]
    scores = bge_m3_model.predict(pairs)

    # 2. 按得分排序
    reranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)

    print(f"✅ rerank打分前{top_n}：")
    for i, (doc, score) in enumerate(reranked[:top_n]):
        print(f"Top{i+1} | Score: {score:.4f} | 内容前30字: {doc.page_content[:30]}...")

    # 3. 去重（保留内容唯一的段落）
    seen = set()
    filtered = []

    for doc, score in reranked[:top_n * 2]:  # 多取一些防止去重后不足top_n
        content = doc.page_content.strip()
        if content not in seen:
            seen.add(content)
            filtered.append(doc)
        if len(filtered) >= top_n:
            break

    print(f"📌 去重后保留段落数: {len(filtered)}")
    return filtered

