@echo off
cd /d E:\SAM_Ortho

:: 1. 创建分类临时目录
if not exist "E:\SAM_Ortho\temp\gradio" mkdir "E:\SAM_Ortho\temp\gradio"
if not exist "E:\SAM_Ortho\temp\sys" mkdir "E:\SAM_Ortho\temp\sys"
if not exist "E:\SAM_Ortho\temp\pycache" mkdir "E:\SAM_Ortho\temp\pycache"
if not exist "E:\SAM_Ortho\temp\torch" mkdir "E:\SAM_Ortho\temp\torch"
if not exist "E:\SAM_Ortho\temp\pip" mkdir "E:\SAM_Ortho\temp\pip"

:: 2. 重定向各组件缓存/临时文件
set GRADIO_TEMP_DIR=E:\SAM_Ortho\temp\gradio
set TEMP=E:\SAM_Ortho\temp\sys
set TMP=E:\SAM_Ortho\temp\sys
set PYTHONPYCACHEPREFIX=E:\SAM_Ortho\temp\pycache
set TORCH_HOME=E:\SAM_Ortho\temp\torch
set PIP_CACHE_DIR=E:\SAM_Ortho\temp\pip

:: 3. 激活环境并启动控制台
call E:\SAM_Ortho\venv\Scripts\activate.bat
python sam_gradio_ui.py
pause