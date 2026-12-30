@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ========================================================
echo   SAM_Ortho 一键环境部署与模型下载脚本
echo ========================================================

:: 1. 检查 Python 是否已安装
python --version >nul 2>&1
if errorlevel 1 (
    echo [错误] 未检测到 Python，请先安装 Python 3.13 并勾选 Add to PATH！
    pause
    exit /b 1
)

:: 2. 创建虚拟环境 venv（如果不存在）
if not exist "venv" (
    echo [1/4] 正在创建虚拟环境 venv...
    python -m venv venv
) else (
    echo [1/4] 检测到 venv 已存在，跳过创建。
)

:: 3. 升级 pip 并安装依赖
echo [2/4] 正在升级 pip...
venv\Scripts\python.exe -m pip install --upgrade pip

if exist "requirements.txt" (
    echo [3/4] 正在根据 requirements.txt 安装依赖包...
    venv\Scripts\pip.exe install -r requirements.txt
) else (
    echo [提示] 未找到 requirements.txt，跳过依赖安装。
)

:: 4. 检查并下载 SAM 2.1 模型权重
if not exist "checkpoints" mkdir "checkpoints"
if not exist "checkpoints\sam2.1_hiera_base_plus.pt" (
    echo [4/4] 正在下载 sam2.1_hiera_base_plus.pt 模型权重...
    curl -L "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt" -o "checkpoints\sam2.1_hiera_base_plus.pt"
) else (
    echo [4/4] 检测到模型权重已存在，跳过下载。
)

:: 5. 确保 temp 目录存在
if not exist "temp" mkdir "temp"

echo.
echo ========================================================
echo   [完成] 环境部署完毕！现在可以双击 启动Gradio控制台.bat 了。
echo ========================================================
pause