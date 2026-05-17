#!/bin/bash

echo "==================================================="
echo "Linux环境安装脚本 - 多模态RAG研究问答机器人"
echo "==================================================="
echo

# 检查Python是否安装
if ! command -v python3 &> /dev/null; then
    echo "[错误] Python未安装。请安装Python 3.9或更高版本。"
    exit 1
fi

# 检查Rust编译器是否安装
if ! command -v rustc &> /dev/null; then
    echo "[注意] Rust编译器未安装，某些包可能需要编译。"
    read -p "是否要自动安装Rust工具链？这可能需要一些时间。(Y/N) " install_rust
    if [[ "$install_rust" =~ ^[Yy]$ ]]; then
        echo "正在安装Rust..."
        curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
        source "$HOME/.cargo/env"
        echo "Rust安装完成。"
    else
        echo "[警告] 跳过Rust安装，某些依赖包可能无法编译。将尝试使用预编译版本。"
    fi
fi

# 检查和安装系统依赖（适用于Ubuntu/Debian）
if command -v apt-get &> /dev/null; then
    echo "检测到Ubuntu/Debian系统，正在安装必要的系统依赖..."
    sudo apt-get update
    sudo apt-get install -y build-essential python3-dev poppler-utils tesseract-ocr libtesseract-dev libpoppler-dev pkg-config libmagic-dev
elif command -v yum &> /dev/null; then
    # 适用于CentOS/RHEL
    echo "检测到CentOS/RHEL系统，正在安装必要的系统依赖..."
    sudo yum install -y gcc gcc-c++ python3-devel poppler-utils tesseract tesseract-devel poppler-devel pkgconfig file-devel
else
    echo "[警告] 无法自动安装系统依赖。请手动安装以下包："
    echo "- build-essential 或同等C/C++编译工具"
    echo "- python3-dev / python3-devel"
    echo "- poppler-utils"
    echo "- tesseract-ocr 和 libtesseract-dev"
    echo "- libpoppler-dev"
    echo "- pkg-config"
    echo "- libmagic-dev / file-devel"
    read -p "按回车键继续..." continue
fi

# 创建虚拟环境
echo "[1/6] 创建虚拟环境..."
python3 -m venv qwen_env
if [ $? -ne 0 ]; then
    echo "[错误] 创建虚拟环境失败。"
    exit 1
fi

# 激活虚拟环境
echo "[2/6] 激活虚拟环境..."
source qwen_env/bin/activate
if [ $? -ne 0 ]; then
    echo "[错误] 激活虚拟环境失败。"
    exit 1
fi

# 升级pip
echo "[3/6] 升级pip..."
pip install --upgrade pip
if [ $? -ne 0 ]; then
    echo "[警告] 升级pip失败，但将继续安装。"
fi

# 安装PyTorch (CUDA版本，如果有NVIDIA GPU)
echo "[4/6] 安装PyTorch..."
if command -v nvidia-smi &> /dev/null; then
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
    if [ $? -ne 0 ]; then
        echo "[警告] 安装CUDA版PyTorch失败，尝试安装CPU版本..."
        pip install torch torchvision
    fi
else
    echo "未检测到NVIDIA GPU，安装CPU版PyTorch..."
    pip install torch torchvision
fi

# 安装safetensors预编译版本或从源码编译
echo "[5/6] 安装safetensors..."
PYTHON_VERSION=$(python3 --version | cut -d' ' -f2)
MAJOR_MINOR=$(echo $PYTHON_VERSION | cut -d'.' -f1,2)

case $MAJOR_MINOR in
    "3.12")
        pip install https://github.com/huggingface/safetensors/releases/download/v0.4.1/safetensors-0.4.1-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
        ;;
    "3.11")
        pip install https://github.com/huggingface/safetensors/releases/download/v0.4.1/safetensors-0.4.1-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
        ;;
    "3.10")
        pip install https://github.com/huggingface/safetensors/releases/download/v0.4.1/safetensors-0.4.1-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
        ;;
    "3.9")
        pip install https://github.com/huggingface/safetensors/releases/download/v0.4.1/safetensors-0.4.1-cp39-cp39-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
        ;;
    *)
        echo "[警告] 未找到匹配的safetensors预编译版本，将使用源码安装。"
        if command -v rustc &> /dev/null; then
            pip install safetensors
        else
            pip install safetensors --no-build-isolation
        fi
        ;;
esac

# 安装依赖
echo "[6/6] 安装项目依赖..."
pip install -r requirements.txt
if [ $? -ne 0 ]; then
    echo "[警告] 安装依赖时出现一些问题。尝试解决常见问题..."
    
    # 单独安装一些可能引起问题的依赖
    echo "尝试单独安装tokenizers..."
    pip install tokenizers --no-build-isolation
    
    # 针对Linux系统优化magic库
    echo "安装python-magic（Linux版本）..."
    pip install python-magic
    
    # 使用镜像安装剩余依赖
    echo "使用镜像源安装剩余依赖..."
    pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
fi

# 创建.env文件（如果不存在）
if [ ! -f .env ]; then
    echo "# Qwen API配置" > .env
    echo "DASHSCOPE_API_KEY=你的阿里云通义千问API密钥" >> .env
    echo "" >> .env
    echo "# 百度千帆配置 (用于嵌入模型)" >> .env
    echo "BAIDU_API_KEY=你的百度API密钥" >> .env
    echo "BAIDU_SECRET_KEY=你的百度密钥" >> .env
    echo "[提示] 已创建.env文件模板，请编辑该文件填入您的API密钥。"
fi

# 安装完成
echo "==================================================="
echo "安装完成！"
echo "==================================================="
echo
echo "要运行应用程序，请执行以下命令："
echo "source qwen_env/bin/activate"
echo "streamlit run app.py"
echo
echo "如有安装依赖时出现问题（特别是tokenizers或safetensors），请运行："
echo "./fix_tokenizers.sh"
echo
echo "如有问题，请查阅 QWEN_SETUP.md 文档获取详细说明。"
echo

# 赋予脚本执行权限
chmod +x linux_setup.sh
chmod +x fix_tokenizers.sh 