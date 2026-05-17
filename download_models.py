from modelscope.hub.snapshot_download import snapshot_download
import os

# 锁定你的模型统一存放目录
target_dir = r"D:\rag_3.28\models"

print("🚀 开始从 ModelScope 高速下载 Qwen2.5-7B-Instruct...")

# 开启下载
qwen_dir = snapshot_download(
    'qwen/Qwen2.5-7B-Instruct',
    cache_dir=target_dir
)

print(f"✅ 下载完美收官！Qwen 模型已安家于: {qwen_dir}")