import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from sentence_transformers import SentenceTransformer

QWEN_PATH = r"D:/rag_3.28/models/qwen/Qwen2.5-7B-Instruct"
BGE_PATH = r"D:/rag_3.28/models/bge-m3"
LORA_PATH = r"D:/rag_3.28/models/qwen2.5-7b-lora"

def print_vram_usage(step_name):
    allocated = torch.cuda.memory_allocated() / (1024 ** 3)
    reserved = torch.cuda.memory_reserved() / (1024 ** 3)
    print(f"[{step_name}] 已分配显存: {allocated:.2f} GB | 预留显存: {reserved:.2f} GB")

print("🚀 开始 4060 测试...")
print_vram_usage("初始状态")

print("\n[1/3] 加载 BGE Embedding 到 CPU...")
bge_model = SentenceTransformer(
    BGE_PATH,
    device="cpu",
    local_files_only=True
)
print_vram_usage("BGE向量加载后")

print("\n[2/3] 加载 Qwen2.5-7B 4bit 到 GPU...")
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True
)

tokenizer = AutoTokenizer.from_pretrained(
    QWEN_PATH,
    trust_remote_code=True,
    local_files_only=True
)

base_model = AutoModelForCausalLM.from_pretrained(
    QWEN_PATH,
    quantization_config=quantization_config,
    device_map="auto",
    trust_remote_code=True,
    local_files_only=True
)
print_vram_usage("Qwen基础模型加载后")

print("\n[3/3] 挂载 LoRA...")
try:
    model = PeftModel.from_pretrained(
        base_model,
        LORA_PATH,
        local_files_only=True
    )
    print("LoRA 挂载成功")
except Exception as e:
    print(f"LoRA 挂载失败: {e}")
    print("改用基础模型继续测试")
    model = base_model

model.eval()
print_vram_usage("全模型加载完毕")

print("\n================ 开始推理实测 ================")
query = "检索增强生成（RAG）在学术界有哪些主要应用？"
mock_docs = [
    "RAG 技术通过结合外部知识库，有效缓解了大模型的幻觉问题。",
    "在学术问答中，RAG 能够精准定位文献出处，提高回答的可信度。"
]

print("-> 测试 BGE 向量化...")
query_embedding = bge_model.encode([query])
print("query embedding shape:", len(query_embedding), len(query_embedding[0]))

print("-> 测试大模型生成...")
messages = [
    {"role": "system", "content": "你是一个严谨的学术助手。"},
    {"role": "user", "content": f"基于以下文档回答问题：\n{mock_docs[0]}\n{mock_docs[1]}\n\n问题：{query}"}
]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
model_inputs = tokenizer([text], return_tensors="pt").to("cuda")

with torch.no_grad():
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=256,
        temperature=0.7
    )
    generated_ids = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

print_vram_usage("文本生成结束时")
print("\n🤖 模型回复：")
print(response.strip())