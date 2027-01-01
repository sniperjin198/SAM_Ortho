@echo off
cd /d E:\Mojito

:: 1. 创建分类临时目录
if not exist "E:\Mojito\temp\gradio" mkdir "E:\Mojito\temp\gradio"
if not exist "E:\Mojito\temp\sys" mkdir "E:\Mojito\temp\sys"
if not exist "E:\Mojito\temp\pycache" mkdir "E:\Mojito\temp\pycache"
if not exist "E:\Mojito\temp\torch" mkdir "E:\Mojito\temp\torch"
if not exist "E:\Mojito\temp\pip" mkdir "E:\Mojito\temp\pip"

:: 2. 重定向各组件缓存/临时文件
set GRADIO_TEMP_DIR=E:\Mojito\temp\gradio
set TEMP=E:\Mojito\temp\sys
set TMP=E:\Mojito\temp\sys
set PYTHONPYCACHEPREFIX=E:\Mojito\temp\pycache
set TORCH_HOME=E:\Mojito\temp\torch
set PIP_CACHE_DIR=E:\Mojito\temp\pip

:: 3. 激活环境并启动控制台
call E:\Mojito\venv\Scripts\activate.bat
python Mojito.py
pause