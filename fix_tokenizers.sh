#!/bin/bash

echo "==================================================="
echo "修复tokenizers和safetensors安装问题"
echo "==================================================="
echo

# 检查Python版本
PYTHON_VERSION=$(python3 --version | cut -d' ' -f2)
MAJOR_MINOR=$(echo $PYTHON_VERSION | cut -d'.' -f1,2)

echo "检测到的Python版本: $PYTHON_VERSION"

# 检查是否有Rust编译器
if ! command -v rustc &> /dev/null; then
    echo "[警告] 未检测到Rust编译器，将尝试使用预编译wheel包。"
    RUST_AVAILABLE=0
else
    echo "[提示] 检测到Rust编译器，可以尝试从源码编译。"
    RUST_AVAILABLE=1
fi

echo
echo "请选择安装方式:"
echo "1. 使用预编译wheel包安装（无需Rust）"
echo "2. 从源码安装（需要Rust）"
echo "3. 安装Rust并从源码安装"
echo
read -p "请输入选项 (1/2/3): " INSTALL_METHOD

install_from_wheel() {
    echo "正在使用预编译wheel包安装..."
    echo

    # 根据Python版本选择合适的wheel
    case $MAJOR_MINOR in
        "3.12")
            echo "正在安装Python 3.12版本的tokenizers和safetensors..."
            pip install https://github.com/huggingface/tokenizers/releases/download/v0.15.0/tokenizers-0.15.0-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
            pip install https://github.com/huggingface/safetensors/releases/download/v0.4.1/safetensors-0.4.1-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
            ;;
        "3.11")
            echo "正在安装Python 3.11版本的tokenizers和safetensors..."
            pip install https://github.com/huggingface/tokenizers/releases/download/v0.15.0/tokenizers-0.15.0-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
            pip install https://github.com/huggingface/safetensors/releases/download/v0.4.1/safetensors-0.4.1-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
            ;;
        "3.10")
            echo "正在安装Python 3.10版本的tokenizers和safetensors..."
            pip install https://github.com/huggingface/tokenizers/releases/download/v0.15.0/tokenizers-0.15.0-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
            pip install https://github.com/huggingface/safetensors/releases/download/v0.4.1/safetensors-0.4.1-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
            ;;
        "3.9")
            echo "正在安装Python 3.9版本的tokenizers和safetensors..."
            pip install https://github.com/huggingface/tokenizers/releases/download/v0.15.0/tokenizers-0.15.0-cp39-cp39-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
            pip install https://github.com/huggingface/safetensors/releases/download/v0.4.1/safetensors-0.4.1-cp39-cp39-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
            ;;
        *)
            echo "[错误] 不支持的Python版本。"
            echo "尝试使用 --no-build-isolation 选项从源码安装..."
            pip install tokenizers==0.15.0 --no-build-isolation
            pip install safetensors --no-build-isolation
            ;;
    esac
}

install_from_source() {
    echo "正在从源码安装..."
    echo

    pip install tokenizers==0.15.0
    pip install safetensors>=0.4.1
}

install_rust() {
    echo "正在安装Rust工具链..."
    echo

    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
    source "$HOME/.cargo/env"
    echo "Rust安装完成。"
}

case $INSTALL_METHOD in
    1)
        install_from_wheel
        ;;
    2)
        if [ "$RUST_AVAILABLE" -eq 1 ]; then
            install_from_source
        else
            echo "[错误] 未检测到Rust，无法从源码安装。将使用预编译wheel包。"
            install_from_wheel
        fi
        ;;
    3)
        install_rust
        install_from_source
        ;;
    *)
        echo "[错误] 无效的选项。"
        exit 1
        ;;
esac

echo
echo "安装完成！现在您可以继续运行 pip install -r requirements.txt 安装其他依赖。"
echo

# 赋予脚本执行权限
chmod +x fix_tokenizers.sh 