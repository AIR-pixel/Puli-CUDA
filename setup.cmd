@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.13 -m venv .venv
    if errorlevel 1 exit /b 1
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.13.0+cu130
if errorlevel 1 exit /b 1
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 exit /b 1
"%PY%" -m pip check
if errorlevel 1 exit /b 1
"%PY%" -c "import torch,triton; from transformers.models.muse_glimmer import modeling_muse_glimmer; print(torch.__version__,triton.__version__,torch.cuda.get_device_name(0))"
if errorlevel 1 exit /b 1
echo Environment ready. See README.md for model download and verification.
