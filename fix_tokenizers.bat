@echo off
echo ===================================================
echo 修复tokenizers和safetensors安装问题
echo ===================================================
echo.

:: 检查Python版本
python --version > temp.txt
set /p python_version=<temp.txt
del temp.txt

echo 检测到的Python版本: %python_version%

:: 检查是否有Rust编译器
rustc --version >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [警告] 未检测到Rust编译器，将尝试使用预编译wheel包。
    set rust_available=0
) else (
    echo [提示] 检测到Rust编译器，可以尝试从源码编译。
    set rust_available=1
)

echo.
echo 请选择安装方式:
echo 1. 使用预编译wheel包安装（无需Rust）
echo 2. 从源码安装（需要Rust）
echo 3. 安装Rust并从源码安装
echo.
set /p install_method=请输入选项 (1/2/3): 

if "%install_method%"=="1" (
    call :install_from_wheel
) else if "%install_method%"=="2" (
    if "%rust_available%"=="1" (
        call :install_from_source
    ) else (
        echo [错误] 未检测到Rust，无法从源码安装。将使用预编译wheel包。
        call :install_from_wheel
    )
) else if "%install_method%"=="3" (
    call :install_rust
    call :install_from_source
) else (
    echo [错误] 无效的选项。
    exit /b 1
)

echo.
echo 安装完成！现在您可以继续运行 pip install -r requirements.txt 安装其他依赖。
echo.
pause
exit /b 0

:install_from_wheel
echo 正在使用预编译wheel包安装...
echo.

:: 根据Python版本选择合适的wheel
echo %python_version% | findstr /C:"Python 3.12" >nul
if %ERRORLEVEL% EQU 0 (
    echo 正在安装Python 3.12版本的tokenizers和safetensors...
    pip install https://github.com/huggingface/tokenizers/releases/download/v0.15.0/tokenizers-0.15.0-cp312-cp312-win_amd64.whl
    pip install https://github.com/huggingface/safetensors/releases/download/v0.4.1/safetensors-0.4.1-cp312-cp312-win_amd64.whl
) else (
    echo %python_version% | findstr /C:"Python 3.11" >nul
    if %ERRORLEVEL% EQU 0 (
        echo 正在安装Python 3.11版本的tokenizers和safetensors...
        pip install https://github.com/huggingface/tokenizers/releases/download/v0.15.0/tokenizers-0.15.0-cp311-cp311-win_amd64.whl
        pip install https://github.com/huggingface/safetensors/releases/download/v0.4.1/safetensors-0.4.1-cp311-cp311-win_amd64.whl
    ) else (
        echo %python_version% | findstr /C:"Python 3.10" >nul
        if %ERRORLEVEL% EQU 0 (
            echo 正在安装Python 3.10版本的tokenizers和safetensors...
            pip install https://github.com/huggingface/tokenizers/releases/download/v0.15.0/tokenizers-0.15.0-cp310-cp310-win_amd64.whl
            pip install https://github.com/huggingface/safetensors/releases/download/v0.4.1/safetensors-0.4.1-cp310-cp310-win_amd64.whl
        ) else (
            echo %python_version% | findstr /C:"Python 3.9" >nul
            if %ERRORLEVEL% EQU 0 (
                echo 正在安装Python 3.9版本的tokenizers和safetensors...
                pip install https://github.com/huggingface/tokenizers/releases/download/v0.15.0/tokenizers-0.15.0-cp39-cp39-win_amd64.whl
                pip install https://github.com/huggingface/safetensors/releases/download/v0.4.1/safetensors-0.4.1-cp39-cp39-win_amd64.whl
            ) else (
                echo [错误] 不支持的Python版本。
                echo 尝试使用 --no-build-isolation 选项从源码安装...
                pip install tokenizers==0.15.0 --no-build-isolation
                pip install safetensors --no-build-isolation
            )
        )
    )
)
exit /b 0

:install_from_source
echo 正在从源码安装...
echo.

pip install tokenizers==0.15.0 
pip install safetensors>=0.4.1

exit /b 0

:install_rust
echo 正在安装Rust工具链...
echo.

powershell -Command "Invoke-WebRequest https://win.rustup.rs/x86_64 -OutFile rustup-init.exe"
rustup-init.exe -y
echo Rust安装完成，刷新环境变量...
for /f "tokens=2*" %%a in ('reg query HKCU\Environment /v Path') do set user_path=%%b
for /f "tokens=2*" %%a in ('reg query "HKLM\SYSTEM\CurrentControlSet\Control\Session Manager\Environment" /v Path') do set system_path=%%b
set PATH=%user_path%;%system_path%;%USERPROFILE%\.cargo\bin
echo 环境变量已刷新。
del rustup-init.exe

exit /b 0 