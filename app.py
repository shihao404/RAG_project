# 导入最基本的模块
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["FLAGS_use_mkldnn"] = "0"  # 👉 核心杀手锏：在C++底层直接禁用 OneDNN
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import base64
import sys
import time
import re
from difflib import SequenceMatcher
from collections import defaultdict

# 设置启动时间以跟踪性能
_start_time = time.time()
# 只导入最基本的模块，其他模块延迟导入
import io
import streamlit as st
import os.path
from typing import Any, Dict, List, Mapping, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# 创建所需目录
os.makedirs("temp", exist_ok=True)
os.makedirs("chroma_db", exist_ok=True)
os.makedirs("models", exist_ok=True)


# 1. 增加全局缓存机制，保证模型只加载一次
@st.cache_resource
def load_local_qwen_lora():
    print("⏳ 正在将大模型与专属 LoRA 载入 4060 显卡，请稍候...")
    QWEN_PATH = r"D:/rag_3.28/models/qwen/Qwen2.5-7B-Instruct"
    LORA_PATH = r"D:/rag_3.28/models/qwen2.5-7b-lora"

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True
    )

    tokenizer = AutoTokenizer.from_pretrained(QWEN_PATH, trust_remote_code=True, local_files_only=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        QWEN_PATH,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True,
        local_files_only=True
    )

    try:
        model = PeftModel.from_pretrained(base_model, LORA_PATH, local_files_only=True)
        print("✅ LoRA 权重挂载成功！")
    except Exception as e:
        print(f"⚠️ LoRA 挂载失败，将使用基础模型: {e}")
        model = base_model

    model.eval()
    return tokenizer, model
# 加载环境变量
def load_env():
    """延迟加载环境变量和API配置"""
    try:
        from dotenv import load_dotenv
        import dashscope
        from dashscope import Generation

        load_dotenv()
        api_key = os.getenv("DASHSCOPE_API_KEY")
        if api_key:
            # 配置DashScope API
            dashscope.api_key = api_key
            # 设置正确的base_url - 使用国内版地址
            dashscope.base_http_api_url = 'https://dashscope.aliyuncs.com/api/v1'
            os.environ["DASHSCOPE_API_KEY"] = api_key  # 确保环境变量中也有该密钥
            return True, dashscope, Generation
        else:
            # 检查环境变量中是否已设置
            api_key = os.environ.get("DASHSCOPE_API_KEY")
            if api_key:
                print(f"从环境变量获取DASHSCOPE_API_KEY: {api_key[:8]}...")
                dashscope.api_key = api_key
                # 设置正确的base_url - 使用国内版地址
                dashscope.base_http_api_url = 'https://dashscope.aliyuncs.com/api/v1'
                return True, dashscope, Generation
            else:
                print("警告: DASHSCOPE_API_KEY 未设置!")
                return False, None, None
    except ImportError as e:
        print(f"无法导入所需模块: {e}")
        return False, None, None

# 推迟到真正需要时再初始化
_env_loaded = False
dashscope = None
Generation = None

def ensure_env_loaded():
    """确保环境变量已加载"""
    global _env_loaded, dashscope, Generation
    if not _env_loaded:
        _env_loaded, dashscope, Generation = load_env()
    return _env_loaded

# 尝试导入Hugging Face模型支持（用于微调模型）
HUGGINGFACE_AVAILABLE = False
try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from langchain_community.llms import HuggingFacePipeline  # 使用langchain-community
    from transformers import pipeline
    HUGGINGFACE_AVAILABLE = True
except ImportError:
    print("Hugging Face 支持未加载")

# 从langchain_core而非langchain导入
try:
    from langchain_core.language_models.llms import LLM
    from langchain_core.messages import HumanMessage
    from langchain_core.documents import Document
except ImportError as e:
    print(f"无法导入核心LangChain组件: {e}")
    LLM = None  # 使用占位符类
    HumanMessage = None
    Document = None


# 覆盖掉原来的 QwenLLM 类
class QwenLLM(LLM):
    temperature: float = 0.1
    max_tokens: int = 1024

    @property
    def _llm_type(self) -> str:
        return "local_hf_qwen_lora"

    def _call(self, prompt: str, stop: Optional[List[str]] = None, **kwargs) -> str:
        print("🚀 正在呼叫本地 4060 算力处理文本输入...")

        # 获取已缓存的模型实例
        tokenizer, model = load_local_qwen_lora()

        # 将 LangChain 组装好的 prompt 转为官方 Chat 格式
        messages = [
            {"role": "system", "content": "你是一个严谨的学术问答助手。"},
            {"role": "user", "content": prompt}
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        model_inputs = tokenizer([text], return_tensors="pt").to("cuda")

        try:
            with torch.no_grad():
                generated_ids = model.generate(
                    **model_inputs,
                    max_new_tokens=self.max_tokens,
                    temperature=self.temperature
                )
                generated_ids = [
                    output_ids[len(input_ids):]
                    for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
                ]
                response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
                return response
        except Exception as e:
            error_msg = f"❌ 本地大模型推理失败，可能是显存溢出: {str(e)}"
            print(error_msg)
            return error_msg

class QwenVLLM(LLM):
    model_name: str = "qwen-vl-plus"
    temperature: float = 0
    max_tokens: int = 1024
    dashscope_api_key: Optional[str] = None

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.dashscope_api_key = self.dashscope_api_key or os.getenv("DASHSCOPE_API_KEY")
        if self.dashscope_api_key:
            # 确保dashscope已加载
            ensure_env_loaded()
            global dashscope
            if dashscope:
                dashscope.api_key = self.dashscope_api_key

    @property
    def _llm_type(self) -> str:
        return "qwen-vl"

    def _call(self, messages: List[Dict] = None, prompt: str = None, **kwargs) -> str:
        """
        支持两种调用方式:
        1. 传入messages参数（列表形式）
        2. 传入prompt参数（字符串形式）
        """
        # 确保环境已加载
        if not ensure_env_loaded() or not dashscope or not Generation:
            raise ValueError("DashScope环境未正确加载")

        # 如果提供了prompt而非messages，转换为messages格式
        if prompt is not None and messages is None:
            messages = [{"role": "user", "content": prompt}]
            print("已将prompt转换为messages格式")

        # 如果messages不是列表形式，进行转换
        if not isinstance(messages, list):
            messages = [{"type": "text", "text": str(messages)}]

        # 处理HumanMessage对象
        if len(messages) == 1 and isinstance(messages[0], HumanMessage):
            content = messages[0].content
            if isinstance(content, list):
                messages = content
            else:
                messages = [{"role": "user", "content": content}]

        print(f"处理消息: {messages}")

        try:
            # 将messages转换为API期望的格式
            converted_messages = []
            for msg in messages:
                if isinstance(msg, dict):
                    if "role" in msg and "content" in msg:
                        # 已经是API期望的格式
                        converted_messages.append(msg)
                    elif "type" in msg:
                        # 老格式，需要转换
                        if msg["type"] == "text":
                            converted_messages.append({
                                "role": "user",
                                "content": msg.get("text", "")
                            })
                        elif msg["type"] == "image_url" and "image_url" in msg:
                            # 处理图像URL
                            converted_messages.append({
                                "role": "user",
                                "content": [
                                    {
                                        "type": "image",
                                        "image_url": msg["image_url"].get("url", "")
                                    }
                                ]
                            })
                else:
                    # 如果不是预期格式，尝试直接转换
                    converted_messages.append({"role": "user", "content": str(msg)})

            # 如果转换后为空，添加一个默认消息
            if not converted_messages:
                converted_messages = [{"role": "user", "content": "Hello"}]
                print("警告: 无有效消息，使用默认消息")

            # 检查消息是否包含图像
            contains_images = False
            for msg in converted_messages:
                if isinstance(msg.get("content"), list):
                    for item in msg["content"]:
                        if isinstance(item, dict) and item.get("type") == "image":
                            contains_images = True
                            break

            # 使用新格式调用API
            print(f"调用模型 {self.model_name} 处理 {len(converted_messages)} 条消息")

            # 根据内容类型选择正确的API
            if contains_images:
                print("检测到图像内容，使用多模态生成API")
                try:
                    # 首先尝试使用国内版地址
                    dashscope.base_http_api_url = 'https://dashscope.aliyuncs.com/api/v1'
                    print(f"使用国内版API: {dashscope.base_http_api_url}")

                    response = Generation.call(
                        model=self.model_name,
                        messages=converted_messages,
                        temperature=self.temperature,
                        max_tokens=self.max_tokens,
                        service="aigc/multimodal-generation",
                        **kwargs
                    )

                    # 如果失败，尝试国际版
                    if response.status_code != 200:
                        print("国内版API调用失败，尝试国际版地址")
                        dashscope.base_http_api_url = 'https://dashscope-intl.aliyuncs.com/api/v1'
                        print(f"切换到国际版API: {dashscope.base_http_api_url}")

                        response = Generation.call(
                            model=self.model_name,
                            messages=converted_messages,
                            temperature=self.temperature,
                            max_tokens=self.max_tokens,
                            service="multimodal-generation/generation",
                            **kwargs
                        )
                except Exception as e:
                    print(f"多模态API调用失败: {e}，尝试备选服务路径")
                    # 尝试备选服务路径
                    response = Generation.call(
                        model=self.model_name,
                        messages=converted_messages,
                        temperature=self.temperature,
                        max_tokens=self.max_tokens,
                        service="multimodal-generation",
                        **kwargs
                    )
            else:
                print("使用普通文本生成API")
                response = Generation.call(
                    model=self.model_name,
                    messages=converted_messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    service="aigc/text-generation",
                    **kwargs
                )

            if response.status_code == 200:
                # 尝试不同的响应格式
                if "output" in response:
                    output = response["output"]
                    if "message" in output:
                        return output["message"]["content"] if isinstance(output["message"], dict) else output["message"]
                    elif "text" in output:
                        return output["text"]
                # 如果无法解析，返回字符串形式
                print(f"无法解析响应，返回原始输出: {response}")
                return str(response)
            else:
                error_msg = response.message if hasattr(response, "message") else str(response)
                raise ValueError(f"API调用失败: {error_msg}")

        except Exception as e:
            # 如果新格式失败，尝试旧格式
            print(f"使用新格式调用API失败: {e}，尝试旧格式...")
            try:
                # 使用原始格式重试
                response = Generation.call(
                    model=self.model_name,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    result_format='message',
                    **kwargs
                )

                if response.status_code == 200:
                    if "output" in response and isinstance(response["output"], dict):
                        output = response["output"]
                        if "text" in output:
                            return output["text"]
                        elif "message" in output:
                            return output["message"]
                    # 尝试转换为字符串
                    return str(response)
                else:
                    error_msg = response.message if hasattr(response, "message") else str(response)
                    raise ValueError(f"API调用失败: {error_msg}")
            except Exception as e2:
                raise ValueError(f"API调用失败(两种格式均失败): {e}, 然后: {e2}")

# 打印图像
def plt_img_base64(b64data):
    """
    Display base64-encoded image data
    """
    try:
        from PIL import Image
        decoded_bytes = base64.b64decode(b64data)
        image = Image.open(io.BytesIO(decoded_bytes))

        # Display the image using st.image
        st.image(image, caption='Base64-encoded image')
    except Exception as e:
        st.write(f"Error displaying image: {e}")

# 辅助函数 - 加载和处理
def save_upload_file(uploaded_file):
    """
    保存上传的文件到本地
    """
    # 创建临时目录
    temp_dir = "temp"
    os.makedirs(temp_dir, exist_ok=True)

    # 保存文件
    file_path = os.path.join(temp_dir, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    print(f"pdf格式的文件已保存到: {file_path}")
    return file_path

# 检查是否是图像数据
def is_image_data(element):
    """检查元素是否包含图像数据"""
    if hasattr(element, 'metadata') and 'type' in element.metadata:
        return 'image' in element.metadata['type'].lower()
    if hasattr(element, 'page_content') and isinstance(element.page_content, str) and element.page_content.startswith('/9j/'):
        return True
    return False

# 将元素分类为图像和文本
def categorize_elements(elements,figure_amounts):
    """将元素分类为图像和文本"""
    image_elements = []
    text_elements = []

    for element in elements:
        try:
            if is_image_data(element):
                print(f"判断出来一个图片数据")
                image_elements.append(element)
            else:
                # 检查元素是否有文本内容
                if hasattr(element, "page_content") and element.page_content and len(str(element.page_content).strip()) > 0:
                    text_elements.append(element)
                elif hasattr(element, "text") and element.text and len(element.text.strip()) > 0:
                    # 转换为Document格式
                    if Document is not None:
                        doc = Document(page_content=element.text)
                        text_elements.append(doc)
                    else:
                        text_elements.append(element)
        except Exception as e:
            print(f"处理元素时出错: {e}")
            continue

    print(f"共识别出文本元素：{len(text_elements)}，图像元素：{figure_amounts}")
    return image_elements, text_elements

try:
    from utils import data_loader, create_multi_vector_retriever
except ImportError as e:
    print(f"导入utils.py函数失败: {e}")
    # 简单的占位符函数，以防导入失败
    # def data_loader(pdf_path):
    #     print(f"警告: 使用占位符data_loader函数处理 {pdf_path}")
    #     return []

    # def create_multi_vector_retriever(docs, collection_name=None):
    #     print("警告: 使用占位符create_multi_vector_retriever函数")
    #     return None

def process_pdf(pdf_path, progress_callback=None):
    """处理PDF文件并创建检索器，支持进度回调"""
    pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]
    print(f"📁 当前处理的PDF文件名为：{pdf_name}")
    try:
        if progress_callback:
            progress_callback("正在加载PDF文件...", 0.1)

        # 加载文档数据
        start_time = time.time()
        documents = data_loader(pdf_path)
        # 添加图像截图处理（调用 image_detector_new.py）
        figure_infos = []
        try:
            from image_detector_new import get_figure_infos
            from utils import get_collection_name_from_pdf
            collection_name = get_collection_name_from_pdf(pdf_path)  # ✅ 与向量库一致
            figure_infos = get_figure_infos(pdf_path, collection_name)
            print(f"📸 已完成图注截图处理，共识别到 {len(figure_infos)} 项")
        except Exception as e:
            print(f"❌ 图注截图处理失败: {e}")
        # 判断是否含有图像
        has_image = any(is_image_data(doc) for doc in documents)

        # 打印判断结果
        if figure_infos:
            print("✅ 当前 PDF 中包含图像内容")
        else:
            print("📄 当前 PDF 不包含图像内容")
        load_time = time.time() - start_time

        if not documents or len(documents) == 0:
            if progress_callback:
                progress_callback("未能从PDF中提取有效内容。请确认PDF文件是否包含可提取的文本内容，或尝试使用其他PDF文件。", 1.0)
            print("未能从PDF中提取内容")
            return None

        # 检查是否所有文档都是fallback模式
        all_fallback = all(doc.metadata.get("is_fallback", False) for doc in documents if hasattr(doc, "metadata"))
        if all_fallback:
            if progress_callback:
                progress_callback("PDF处理受限：无法提取实际内容，仅创建了文件引用。请检查PDF格式或依赖库安装。", 0.4)
            print("PDF处理受限，都是fallback文档")
        else:
            if progress_callback:
                progress_callback(f"PDF处理完成，提取了 {len(documents)} 个元素 (耗时: {load_time:.2f}秒)", 0.4)

        # 创建检索器
        if progress_callback:
            progress_callback("正在创建向量索引...", 0.6)

        # 分类文档
        figure_amounts = len(figure_infos)
        image_elements, text_elements = categorize_elements(documents,figure_amounts)

        if progress_callback:
            progress_callback(f"分类完成: {len(text_elements)} 个文本和 {len(figure_infos)} 个图像", 0.7)

        # 检查文本内容是否为空
        if len(text_elements) == 0:
            if progress_callback:
                progress_callback("PDF中未找到可提取的文本内容。系统将使用简化模式继续处理。", 0.8)
            # 如果没有文本元素，但有documents，使用documents作为text_elements
            if documents:
                text_elements = documents
                print("使用所有文档作为文本元素")

        # 合并所有文档
        all_docs = text_elements + image_elements

        # API密钥检查
        api_key = os.environ.get("DASHSCOPE_API_KEY")
        if not api_key:
            if progress_callback:
                progress_callback("未设置DASHSCOPE_API_KEY。请在.env文件中配置API密钥。", 1.0)
            print("未设置API密钥")
            return None
        # 创建检索器
        print(f"开始创建检索器，共 {len(all_docs)} 个文档")
        from utils import get_collection_name_from_pdf
        collection_name = get_collection_name_from_pdf(pdf_path)
        ##retriever = create_multi_vector_retriever(all_docs, collection_name=collection_name)
        base_retriever = create_multi_vector_retriever(all_docs, collection_name=collection_name)
        from utils import PDFAwareRetriever
        retriever = PDFAwareRetriever(base_retriever, pdf_name)
        # ✅ 在 retriever 中保存 pdf_name（用于后续图像路径查找）
        retriever.pdf_name = collection_name
        st.success(f"✅ 已创建向量库：{collection_name}")

        if retriever is None:
            if progress_callback:
                progress_callback("创建检索器失败。可能是API密钥无效或网络连接问题。", 1.0)
            print("创建检索器失败")
            return None

        if progress_callback:
            progress_callback("索引创建完成!", 1.0)

        return retriever
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"PDF处理失败: {e}\n{error_details}")
        if progress_callback:
            error_message = str(e)
            if "unstructured" in error_message.lower():
                progress_callback("处理PDF需要unstructured库。请确保已安装相关依赖。", 1.0)
            elif "permission" in error_message.lower():
                progress_callback("无法访问PDF文件。请检查文件权限。", 1.0)
            elif "dashscope" in error_message.lower():
                progress_callback("API调用失败。请检查DASHSCOPE_API_KEY是否有效。", 1.0)
            else:
                progress_callback(f"处理失败: {str(e)}", 1.0)
        return None

# Streamlit UI
def main():
    print(f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    try:
        # 显示启动信息
        startup_info = st.empty()
        startup_info.info("⏳ 正在初始化应用，请稍候...")

        # 设置应用标题
        st.title("RAG检索增强生成——多模态研究问答助手")

        # 清除启动信息
        startup_info.empty()

        # ✅ 把下面这段粘贴到刚才删掉的位置
        # ==========================================
        # 🛠️ 开发者调试工具 (建议保留，便于毕业设计测试)
        # ==========================================
        with st.sidebar.expander("🛠️ 开发者调试选项"):
            st.markdown("### 系统缓存与数据")
            if st.button(" 清除所有缓存与会话"):
                for key in list(st.session_state.keys()):
                    del st.session_state[key]
                st.cache_data.clear()
                st.cache_resource.clear()
                st.success("已清除！请刷新网页 (F5)。")

            from utils import list_all_collections
            if st.button(" 显示 Chroma 向量库状态"):
                collections = list_all_collections()
                st.write(" 当前本地拥有的库：", collections)

            if st.button(" 检查云端 API 连接"):
                with st.spinner("正在检查..."):
                    status = ensure_env_loaded()
                    if status and dashscope is not None:
                        st.success("DashScope API 正常连接！")
                    else:
                        st.error("API 配置失败！")
        # ==========================================

        st.sidebar.title("⚙️ 引擎配置")
        # 使用 toggle 替换 checkbox，并优化文案
        use_finetuned = st.sidebar.toggle("🚀 启用本地大模型 (Ollama)", value=False)

        # 让后台打印的信息也更清晰
        current_mode = "本地模式 (离线)" if use_finetuned else "云端模式 (API)"
        print(f"🔄 当前生成引擎: {current_mode}")

        if use_finetuned:
            st.sidebar.success("🟢 已切换至【本地模式】\n\n系统将调用本地 4060 显卡算力，支持完全断网运行。")
        else:
            st.sidebar.info("☁️ 已切换至【云端模式】\n\n系统将调用阿里云 qwen-plus 旗舰大模型，需要保持网络畅通。")

        use_current_pdf_only = st.sidebar.checkbox("仅使用当前上传的PDF进行问答", value=True)

        col1, col2 = st.columns([1, 1])
###########################################################################################################################上面都是按钮和提示
        with col1:
            st.subheader("上传PDF文件")
            pdf_file = st.file_uploader("选择PDF文件", type=["pdf"])

            if pdf_file is not None:
                print(f"PDF文件名: {pdf_file.name}")
                pdf_path = save_upload_file(pdf_file)

                progress_bar = st.progress(0)
                progress_text = st.empty()

                def update_progress(text, progress):
                    # ✅ 只做UI更新
                    progress_bar.progress(progress)
                    progress_text.text(text)

                # ✅ 主流程必须在函数外
                is_new_file = st.session_state.get('current_pdf') != pdf_file.name

                if 'retriever' not in st.session_state or is_new_file:
                    st.session_state['current_pdf'] = pdf_file.name
                    try:
                        update_progress("开始处理PDF...", 0.05)
                        processing_info = st.info("正在深度解析 PDF 并构建双轨向量库，请稍候...")

                        retriever = process_pdf(pdf_path, update_progress)
                        processing_info.empty()

                        if retriever:
                            st.session_state.retriever = retriever
                            st.success("✅ PDF 向量库构建完成！可以开始提问。")
                        else:
                            st.error("❌ 无法处理 PDF 文件，可能是文件为空或提取失败。")
                            if 'current_pdf' in st.session_state:
                                del st.session_state['current_pdf']

                    except Exception as e:
                        import traceback
                        error_details = traceback.format_exc()
                        print(f"❌ PDF处理失败: {e}\n{error_details}")
                        st.error(f"处理 PDF 时出错: {str(e)}")
                        with st.expander("查看错误详情"):
                            st.code(error_details)

                else:
                    st.success(f"✅ 文档 [{pdf_file.name}] 已在内存中就绪，请直接在右侧提问！")
                    update_progress("文档已就绪", 1.0)

                if st.button("🔄 强制重新构建此PDF向量库"):
                    if 'retriever' in st.session_state:
                        del st.session_state['retriever']
                    if 'current_pdf' in st.session_state:
                        del st.session_state['current_pdf']
                    st.rerun()

        with col2:
            st.subheader("当前状态")
            if use_current_pdf_only:
                st.info("📘 当前正在使用上传的 PDF 向量库进行问答")
            else:
                st.info("📚 当前正在使用所有 PDF 向量库进行全局问答")

            if 'messages' not in st.session_state:
                st.session_state.messages = []

            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

        # chat_input 放在最外层，避免嵌套报错
        #prompt就是用户的问题
        prompt = st.chat_input("提出您关于PDF内容的问题")
        if prompt:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):#显示用户输入的内容
                st.markdown(prompt)

            if use_current_pdf_only and 'retriever' not in st.session_state:
                with st.chat_message("assistant"):
                    st.markdown("请先上传PDF文件（或在左侧取消勾选'仅使用当前上传的PDF...'）。")
                st.session_state.messages.append({"role": "assistant", "content": "请先上传PDF文件。"})
            else:#有文件可以回答了
                with st.chat_message("assistant"):
                    message_placeholder = st.empty()
                    message_placeholder.markdown("正在思考...")
                try:
                    from utils import build_global_topk_retriever
                    retriever = st.session_state.get("retriever") if use_current_pdf_only else build_global_topk_retriever()
                    with st.spinner("生成回答中..."):
                        response = multi_modal_rag_chain(prompt, retriever, use_finetuned=use_finetuned, use_current_pdf_only=use_current_pdf_only)
                    message_placeholder.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                except Exception as e:
                    error_msg = f"生成回答时出错: {str(e)}"
                    message_placeholder.markdown(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})
                    import traceback
                    print(traceback.format_exc())


    #用来报错主界面的，没什么用
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"程序执行出错: {e}\n{error_details}")

        try:
            st.error(f"程序启动出错: {str(e)}")
            with st.expander("错误详情", expanded=True):
                st.code(error_details)
        except Exception as st_error:
            print(f"无法显示Streamlit错误UI: {st_error}")
            pass

import requests


def deduplicate_prompt_text(text: str, threshold: float = 0.95) -> str:
    """
    去除重复段落或句子（如模型生成前的上下文重复）
    """
    # 按段落或句子切分
    segments = re.split(r'\n{2,}|\n|(?<=[。！？\.\?!])\s*', text)
    segments = [s.strip() for s in segments if s.strip()]

    seen = []
    final_segments = []

    for seg in segments:
        duplicate = False
        for prev in seen:
            ratio = SequenceMatcher(None, seg, prev).ratio()
            if ratio >= threshold:
                duplicate = True
                break
        if not duplicate:
            seen.append(seg)
            final_segments.append(seg)

    return "\n".join(final_segments)

def remote_finetune_infer(prompt):
    try:
        url = "http://202.199.13.175:7860/infer"
        headers = {"Content-Type": "application/json"}
        payload = {"prompt": prompt}

        response = requests.post(
            url,
            json=payload,
            headers=headers,
            timeout=30,
            proxies={}  # 禁用代理
        )

        if response.status_code == 200:
            return response.json()["response"]
        else:
            return f"远程模型返回错误: {response.status_code} - {response.text}"
    except Exception as e:
        return f"远程模型请求失败: {e}"


def multi_modal_rag_chain(question, retriever, use_finetuned=False, use_current_pdf_only=True):
    def clean_context(context):#轻度清洗问号句
        lines = context.split("\n")
        return "\n".join([line for line in lines if not line.strip().endswith("?")])

    try:
        ensure_env_loaded()
        model_vision = QwenVLLM()
    except Exception as e:
        print(f"视觉模型初始化提示 (不影响纯文本问答): {e}")
        model_vision = None

    from utils import extract_figure_number
    # 提前提取用户问题中是否提到 figure/table 编号
    label, number = extract_figure_number(question)

    # 如果提到具体图/表号，优先查找截图
    if label and number:
        print(f"检测到图表🧭编号: {label}{number}")
        pdf_name = getattr(retriever, "pdf_name", "default")
        import glob
        possible_path = f"figure_table_crops/{pdf_name}/*{label}{number}.jpg"
        matches = glob.glob(possible_path)
        if matches:
            image_path = matches[0]
            print(f"✅找到截图路径: {image_path}")

            # base64 编码图像
            import base64
            with open(image_path, "rb") as f:
                image_base64 = base64.b64encode(f.read()).decode("utf-8")
            image_url = f"data:image/jpeg;base64,{image_base64}"  # 自动判断格式也可换成 png

            # 构造 OpenAI 格式 messages
            messages = [{
                "role": "user",
                "content": [
                    {"type": "text",
                     "text": f"请你结合图像内容，用简洁语言总结图的结构与关键模块组成，控制在150字以内：{question}"},
                    {"type": "image_url", "image_url": {"url": image_url}}
                ]
            }]
            # 调用 DashScope 的 Qwen-VL-Plus via OpenAI 接口
            from openai import OpenAI
            client = OpenAI(
                api_key=os.getenv("DASHSCOPE_API_KEY"),  # ✅ 推荐从环境变量读取
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
            )
            response = client.chat.completions.create(
                model="qwen-vl-plus",
                messages=messages,
                temperature=0.3,
                max_tokens=512,
            )
            return response.choices[0].message.content

    # ================= 以下是修复后的文本检索逻辑 =================
    print(f"未检测出含图问题或无图，将根据pdf文本内容进行回答")
    # === 🚀 新增模块：双轨查询重写 (Dual-Track Query Rewrite) ===
    print("🌍 启动双轨跨语言检索：分别生成语义问句与扩展关键词...")
    dense_query = question
    sparse_query = question

    try:
        # 让大模型一次性吐出两种格式
        translation_prompt = f"""你是一个专业的RAG跨语言路由引擎。
    请将用户的中文问题转化为两个专门用于检索的英文部分：
    1. 【英文问句】：语法完整、保留原意的自然英文问句（用于向量语义检索）。
    2. 【扩展关键词】：提取核心名词、动词，并补充尽可能多的英文同义词（尤其是人物、费用、方法等），用空格分隔（用于BM25词频检索）。

    严格按照以下格式输出，不要有任何多余的解释：
    Sentence: [英文问句]
    Keywords: [扩展关键词]

    【用户问题】: {question}
    """
        translator_llm = QwenLLM(temperature=0.1, max_tokens=150)
        rewrite_result = translator_llm._call(prompt=translation_prompt).strip()

        # 解析模型输出
        import re
        sentence_match = re.search(r'Sentence:\s*(.*)', rewrite_result)
        keywords_match = re.search(r'Keywords:\s*(.*)', rewrite_result)

        if sentence_match and keywords_match:
            dense_query = sentence_match.group(1).strip()
            # 关键词清理标点，只留字母和空格
            sparse_query = re.sub(r'[^\w\s]', '', keywords_match.group(1)).strip()
            print(f"🎯 向量语义查询 (Dense): {dense_query}")
            print(f"🎯 BM25关键词查询 (Sparse): {sparse_query}")
        else:
            print("⚠️ 解析重写结果失败，退回默认状态")

    except Exception as e:
        print(f"⚠️ 查询重写失败，退回原查询: {e}")
    # =====================================================================

    # 获取相关文档，放在 docs 里
    try:
        base_retriever = retriever.retriever if hasattr(retriever, "retriever") else retriever

        print("\n" + "=" * 60)
        print("🚀 当前使用 FusionRetriever / 无 reranker 检索逻辑")
        print(f"🎯 Dense query: {dense_query}")
        print(f"🎯 Sparse query: {sparse_query}")
        print("=" * 60 + "\n")

        # 当前 PDF：走新的 score fusion 检索
        try:
            docs = base_retriever.get_relevant_documents(
                question,
                sparse_query=sparse_query,
                dense_query=dense_query
            )
        except TypeError:
            # 兼容全局检索器或其他只接受 query 的 retriever
            docs = base_retriever.get_relevant_documents(question)

        print(f"✅ 最终命中的文档数: {len(docs)}")
        for i, d in enumerate(docs[:5]):
            clean_text = d.page_content[:120].replace("\n", " ")
            print(f"[{i + 1}] {clean_text}...")

    except Exception as e:
        print(f"❌ 检索文档失败: {e}")
        docs = []

    if not docs:
        return "没有找到与您问题相关的内容。请尝试其他问题或上传包含相关信息的PDF。"

    # 分类文档为图像和文本
    texts = []
    images = []

    for doc in docs:
        if hasattr(doc, "page_content") and doc.page_content:
            texts.append(doc.page_content)

    # 如果有图像内容################################################################################删掉
    if images:
        print(f"构建有图像内容的提示")
        # 构建包含图像的消息 ，文字图片都存入这个列表里
        content_list = []

        # 添加用户文本询问
        content_list.append({
            "type": "text",
            "text": f"基于以下内容回答问题。如果不知道答案，请诚实地说不知道，不要编造信息。\n\n问题: {question}\n\n文档内容: {' '.join(texts[:3])}" # 限制文本长度避免超出token限制
        })

        # 添加图像内容（最多3张，避免超出token限制）
        image_count = 0
        for img_b64 in images:
            if img_b64 and isinstance(img_b64, str) and img_b64.startswith('/9j/') and image_count < 3:
                try:
                    # 使用正确的图像格式
                    image_content = {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{img_b64}"
                        }
                    }
                    content_list.append(image_content)
                    image_count += 1
                    print(f"已添加第 {image_count} 张图像到内容列表")
                except Exception as e:
                    print(f"添加图像内容失败: {e}")

        # 创建包含所有内容的消息
        messages = [{
            "role": "user",
            "content": content_list
        }]

        # 调用模型生成回答
        try:
            print(f"发送包含图像的请求，消息内容包含 {image_count} 张图像和文本")
            # 确保环境已配置
            ensure_env_loaded()

            # 定义多个可能的服务路径和URL组合
            api_configs = [
                # 国内版API
                {
                    "name": "国内版API - 多模态服务",
                    "base_url": "https://dashscope.aliyuncs.com/api/v1",
                    "service": "aigc/multimodal-generation/generation"
                },
                {
                    "name": "国内版API - 多模态服务(短路径)",
                    "base_url": "https://dashscope.aliyuncs.com/api/v1",
                    "service": "aigc/multimodal-generation"
                },
                # 国际版API
                {
                    "name": "国际版API - 多模态服务",
                    "base_url": "https://dashscope-intl.aliyuncs.com/api/v1",
                    "service": "aigc/multimodal-generation/generation"
                },
                {
                    "name": "国际版API - 多模态服务(短路径)",
                    "base_url": "https://dashscope-intl.aliyuncs.com/api/v1",
                    "service": "aigc/multimodal-generation"
                }
            ]

            success = False
            response = None

            for config in api_configs:
                try:
                    print(f"尝试使用配置: {config['name']}")
                    # 设置基础URL
                    dashscope.base_http_api_url = config['base_url']

                    # 调用API
                    response = Generation.call(
                        model=model_vision.model_name,
                        messages=messages,
                        temperature=model_vision.temperature,
                        max_tokens=model_vision.max_tokens,
                        result_format='message',
                        service=config['service']
                    )

                    if response.status_code == 200:
                        print(f"多模态API调用成功! 使用配置: {config['name']}")
                        success = True
                        break
                    else:
                        print(f"调用失败，状态码: {response.status_code}")
                        error_msg = response.message if hasattr(response, "message") else str(response)
                        print(f"错误信息: {error_msg}")
                except Exception as e:
                    print(f"API调用异常: {e}")

            # 如果所有配置都失败，尝试使用OpenAI兼容模式
            if not success:
                try:
                    print("所有DashScope直接调用失败，尝试使用OpenAI兼容接口...")
                    import requests

                    # 准备请求
                    headers = {
                        "Authorization": f"Bearer {os.getenv('DASHSCOPE_API_KEY')}",
                        "Content-Type": "application/json"
                    }

                    data = {
                        "model": model_vision.model_name,
                        "messages": [
                            {
                                "role": "user",
                                "content": content_list
                            }
                        ]
                    }

                    # 发送请求
                    openai_response = requests.post(
                        "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
                        headers=headers,
                        json=data,
                        timeout=30
                    )

                    if openai_response.status_code == 200:
                        print("OpenAI兼容接口调用成功!")
                        return openai_response.json()['choices'][0]['message']['content']
                    else:
                        print(f"OpenAI兼容接口调用失败，状态码: {openai_response.status_code}")
                        print(f"错误信息: {openai_response.text}")
                except Exception as e:
                    print(f"OpenAI兼容接口调用异常: {e}")

            # 处理成功的DashScope API响应
            if success and response.status_code == 200:
                # 尝试解析响应
                if "output" in response:
                    output = response["output"]
                    if "message" in output:
                        return output["message"]["content"] if isinstance(output["message"], dict) and "content" in output["message"] else output["message"]
                    elif "text" in output:
                        return output["text"]
                # 如果无法解析，返回字符串形式
                print(f"无法解析响应，返回原始输出: {response}")
                return str(response)

            # 如果所有尝试都失败，返回错误信息并尝试使用文本模式
            raise ValueError("所有多模态API调用方式均失败")

        except Exception as e:
            print(f"处理图像内容失败: {e}")
            # 如果图像处理失败，尝试仅使用文本
            print("图像处理失败，尝试仅使用文本...")
            text_only_prompt = f"""基于以下内容回答用户的问题。如果你不知道答案，只需说你不知道，不要编造答案。

用户问题: {question}

文档内容:
{' '.join(texts)}
"""
            try:
                # 使用文本生成服务
                text_messages = [{"role": "user", "content": text_only_prompt}]

                # 确保环境已配置
                ensure_env_loaded()

                # 格式化请求
                response = Generation.call(
                    model="qwen-turbo",  # 切换到纯文本模型
                    messages=text_messages,
                    temperature=0.7,
                    max_tokens=1024,
                    result_format='message',  # 使用message格式
                    service="aigc/text-generation"
                )

                if response.status_code == 200:
                    # 尝试不同的响应格式
                    if "output" in response:
                        output = response["output"]
                        if "message" in output:
                            return output["message"]["content"] if isinstance(output["message"], dict) and "content" in output["message"] else output["message"]
                        elif "text" in output:
                            return output["text"]
                    # 如果无法解析，返回字符串形式
                    return str(response)
                else:
                    error_msg = response.message if hasattr(response, "message") else str(response)
                    raise ValueError(f"API调用失败: {error_msg}")
            except Exception as e2:
                print(f"仅文本处理也失败: {e2}")
                return f"生成回答时出错: {str(e)}\n\n在处理图像内容时遇到问题，随后尝试仅使用文本也失败: {str(e2)}"
    else:
        # 1. 准备通用的提示词模版
        text_prompt = f"""请严格基于以下参考内容回答用户的问题。如果你不知道答案，请直接说不知道，不要编造。

    【参考内容】：
    {' '.join(texts)}

    【用户问题】：{question}
    """

        # 2. 核心逻辑：根据勾选框状态分流 (use_finetuned 就是左侧那个开关)
        if use_finetuned:
            # === 情况 A：勾选了“使用微调模型” -> 走本地 Ollama (4060 算力) ===
            print("🏠 正在切换至本地模式 (Ollama: qwen2.5:7b)...")
            try:
                # 调用你之前定义的 QwenLLM 本地类
                local_llm = QwenLLM(temperature=0.1, max_tokens=1024)
                final_answer = local_llm._call(prompt=text_prompt)
                return f"【本地模型回答】\n\n{final_answer}"
            except Exception as e:
                print(f"❌ 本地模型调用失败: {e}")
                return f"本地模型调用失败，请确保本地 Ollama 软件已开启并在运行。错误: {e}"

        else:
            # === 情况 B：未勾选 -> 恢复阿里云 API 调用逻辑 ===
            print("☁️ 正在呼叫云端 API (qwen-plus)...")
            try:
                from dashscope import Generation
                ensure_env_loaded()  # 确保 API Key 加载

                text_messages = [{"role": "user", "content": text_prompt}]
                response = Generation.call(
                    model="qwen-plus",
                    messages=text_messages,
                    result_format='message',
                )

                if response.status_code == 200:
                    answer = response.output.choices[0].message.content
                    return f"【云端 API 回答】\n\n{answer}"
                else:
                    # 如果 API 失败（如断网），给出友好提示
                    error_info = f"API 报错: {response.message}"
                    print(f"❌ API 失败: {error_info}")
                    return f"云端生成失败。原因：{error_info}\n\n💡 提示：如果已断网，请勾选左侧“使用微调模型”以启用本地模式。"

            except Exception as e:
                print(f"❌ API 链路异常: {e}")
                return f"连接云端出错: {str(e)}\n\n💡 提示：请检查网络，或勾选左侧“使用微调模型”切换到本地 4060 运行。"

def load_finetuned_model(model_path="models/finetuned_qwen"):
    """
    加载微调后的模型
    """
    if not HUGGINGFACE_AVAILABLE:
        print("HuggingFace库不可用，无法加载微调模型")
        return None

    try:
        # 检查模型是否存在
        if not os.path.exists(model_path):
            print(f"微调模型路径 {model_path} 不存在")
            return None

        # 加载模型和分词器
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            device_map="auto"
        )

        # 创建生成管道
        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_length=2048,
            temperature=0.1,
            top_p=0.95,
            repetition_penalty=1.1
        )

        # 创建LangChain包装器
        hf_model = HuggingFacePipeline(pipeline=pipe)

        return hf_model
    except Exception as e:
        print(f"加载微调模型时发生错误: {e}")
        return None

if __name__ == "__main__":
    print("程序开始运行...")

    try:
        # 设置页面配置
        st.set_page_config(
            page_title="RAG检索增强生成——多模态学术问答助手",
            page_icon="📚",
            layout="wide",
            initial_sidebar_state="expanded"
        )

        # 显示欢迎信息
        welcome_container = st.empty()
        welcome_container.success("👋 欢迎使用RAG研究问答助手！系统正在初始化...")

        # 显示初始化进度
        progress_container = st.empty()
        progress_bar = progress_container.progress(0)
        status_container = st.empty()

        # 更新进度
        def update_startup_progress(message, progress):
            status_container.text(message)
            progress_bar.progress(progress)
            print(message)

        try:
            # 创建必要目录
            os.makedirs("temp", exist_ok=True)
            os.makedirs("chroma_db", exist_ok=True)
            os.makedirs("models", exist_ok=True)

            # 检查API密钥
            api_key_status = "已设置" if os.getenv("DASHSCOPE_API_KEY") else "未设置"
            update_startup_progress(f"API密钥状态: {api_key_status}", 0.4)

            # 尝试导入utils中的关键函数
            try:
                from utils import data_loader, create_multi_vector_retriever
            except ImportError as e:
                update_startup_progress(f"导入utils函数失败: {e}", 0.5)
        except Exception as e:
            update_startup_progress(f"初始化检查失败: {e}", 0.5)

        # 清除启动界面
        time.sleep(0.5)  # 给UI更新的时间
        welcome_container.empty()
        progress_container.empty()
        status_container.empty()

        # 运行主程序
        main()
        print("程序执行完毕####################################################################################################")
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"程序启动失败: {e}\n{error_details}")

        # 尝试显示错误到Streamlit界面
        try:
            st.error(f"程序启动出错: {str(e)}")
            with st.expander("错误详情", expanded=True):
                st.code(error_details)
        except Exception as st_error:
            # 如果无法使用Streamlit，则至少打印到控制台
            print(f"无法显示Streamlit错误UI: {st_error}")
            pass

