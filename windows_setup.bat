@echo off
echo ===================================================
echo Windows环境安装脚本 - 多模态RAG研究问答机器人
echo ===================================================
echo.

:: 检查Python是否安装
python --version >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [错误] Python未安装或未添加到PATH。请安装Python 3.9或更高版本。
    goto :end
)

:: 检查Rust编译器是否安装
rustc --version >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [注意] Rust编译器未安装，某些包可能需要编译。
    echo 是否要自动安装Rust工具链？这可能需要一些时间。(Y/N)
    set /p install_rust=
    if /i "%install_rust%"=="Y" (
        echo 正在下载Rust安装程序...
        powershell -Command "Invoke-WebRequest https://win.rustup.rs/x86_64 -OutFile rustup-init.exe"
        echo 正在安装Rust...
        rustup-init.exe -y
        echo Rust安装完成，请重新运行此脚本。
        del rustup-init.exe
        goto :end
    ) else (
        echo [警告] 跳过Rust安装，某些依赖包可能无法编译。将尝试使用预编译版本。
    )
)

:: 创建虚拟环境
echo [1/6] 创建虚拟环境...
python -m venv qwen_env
if %ERRORLEVEL% NEQ 0 (
    echo [错误] 创建虚拟环境失败。
    goto :end
)

:: 激活虚拟环境
echo [2/6] 激活虚拟环境...
call qwen_env\Scripts\activate
if %ERRORLEVEL% NEQ 0 (
    echo [错误] 激活虚拟环境失败。
    goto :end
)

:: 升级pip
echo [3/6] 升级pip...
python -m pip install --upgrade pip
if %ERRORLEVEL% NEQ 0 (
    echo [警告] 升级pip失败，但将继续安装。
)

:: 安装PyTorch (CUDA版本，如果有NVIDIA GPU)
echo [4/6] 安装PyTorch...
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
if %ERRORLEVEL% NEQ 0 (
    echo [警告] 安装PyTorch失败，尝试安装CPU版本...
    pip install torch torchvision
)

:: 安装safetensors预编译版本
echo [5/6] 安装safetensors预编译版本...
python --version | findstr /C:"Python 3.12" >nul
if %ERRORLEVEL% EQU 0 (
    pip install https://github.com/huggingface/safetensors/releases/download/v0.4.1/safetensors-0.4.1-cp312-cp312-win_amd64.whl
) else (
    python --version | findstr /C:"Python 3.11" >nul
    if %ERRORLEVEL% EQU 0 (
        pip install https://github.com/huggingface/safetensors/releases/download/v0.4.1/safetensors-0.4.1-cp311-cp311-win_amd64.whl
    ) else (
        python --version | findstr /C:"Python 3.10" >nul
        if %ERRORLEVEL% EQU 0 (
            pip install https://github.com/huggingface/safetensors/releases/download/v0.4.1/safetensors-0.4.1-cp310-cp310-win_amd64.whl
        ) else (
            python --version | findstr /C:"Python 3.9" >nul
            if %ERRORLEVEL% EQU 0 (
                pip install https://github.com/huggingface/safetensors/releases/download/v0.4.1/safetensors-0.4.1-cp39-cp39-win_amd64.whl
            ) else (
                echo [警告] 未找到匹配的safetensors预编译版本，将尝试其他方法安装。
                pip install safetensors --no-build-isolation
            )
        )
    )
)

:: 安装依赖
echo [6/6] 安装项目依赖...
pip install -r requirements.txt
if %ERRORLEVEL% NEQ 0 (
    echo [警告] 安装依赖时出现一些问题。尝试解决常见问题...
    
    :: 安装onnxruntime
    echo 尝试安装onnxruntime...
    pip install onnxruntime
    
    :: 替换python-magic
    echo 尝试安装python-magic-bin...
    pip uninstall -y python-magic
    pip install python-magic-bin
    
    :: 处理特殊依赖
    echo 尝试单独安装tokenizers...
    pip install tokenizers --no-build-isolation
    
    :: 使用镜像安装剩余依赖
    echo 使用镜像源安装剩余依赖...
    pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
)

:: 创建.env文件（如果不存在）
if not exist .env (
    echo # Qwen API配置 > .env
    echo DASHSCOPE_API_KEY=你的阿里云通义千问API密钥 >> .env
    echo. >> .env
    echo # 百度千帆配置 (用于嵌入模型) >> .env
    echo BAIDU_API_KEY=你的百度API密钥 >> .env
    echo BAIDU_SECRET_KEY=你的百度密钥 >> .env
    echo [提示] 已创建.env文件模板，请编辑该文件填入您的API密钥。
)

:: 检查是否已安装Poppler和Tesseract
echo.
echo ===================================================
echo 系统依赖检查
echo ===================================================
echo 请确认您已安装以下系统依赖：
echo 1. Poppler: https://github.com/oschwartz10612/poppler-windows/releases/
echo 2. Tesseract OCR: https://github.com/UB-Mannheim/tesseract/wiki
echo.
echo 安装这些工具后，请将它们的bin目录添加到系统PATH环境变量。
echo.

:: 安装完成
echo ===================================================
echo 安装完成！
echo ===================================================
echo.
echo 要运行应用程序，请执行以下命令：
echo call qwen_env\Scripts\activate
echo streamlit run app.py
echo.
echo 如有安装依赖时出现问题（特别是tokenizers或safetensors），请运行：
echo fix_tokenizers.bat
echo.
echo 如有更多问题，请查阅 QWEN_SETUP.md 文档获取详细说明。
echo.

:end
pause 