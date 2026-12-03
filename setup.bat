@echo off
REM One-time setup: Python 3.12 venv + CUDA PyTorch + Ultralytics. Safe to re-run.
setlocal EnableExtensions
cd /d "%~dp0"
if not exist logs mkdir logs

set "UV=uv"
where uv >nul 2>nul && goto have_uv
if exist "%USERPROFILE%\.local\bin\uv.exe" goto set_uv_path
echo [setup] Installing uv (Python manager from astral.sh)...
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
:set_uv_path
set "UV=%USERPROFILE%\.local\bin\uv.exe"
if not exist "%UV%" (
  echo [setup] ERROR: uv install failed. Install Python 3.12 from python.org and re-run.
  exit /b 1
)
:have_uv

if not exist .venv\Scripts\python.exe (
  echo [setup] Creating .venv with Python 3.12
  "%UV%" venv .venv --python 3.12 || exit /b 1
)
set "PY=.venv\Scripts\python.exe"

REM CUDA PyTorch: newest CUDA build first (RTX 50 needs CUDA 12.8+); fall back if a build isn't published.
"%PY%" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>nul && goto torch_ok
for %%C in (cu130 cu128 cu126) do (
  echo [setup] Installing PyTorch %%C ...
  "%UV%" pip install --python "%PY%" --reinstall torch torchvision --index-url https://download.pytorch.org/whl/%%C >> logs\setup.log 2>&1
  "%PY%" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>nul && goto torch_ok
)
echo [setup] WARNING: CUDA PyTorch could not see the GPU. Update the NVIDIA driver, then re-run setup.bat.
:torch_ok

echo [setup] Installing Ultralytics + tools
"%UV%" pip install --python "%PY%" -r requirements.txt >> logs\setup.log 2>&1 || (
  echo [setup] ERROR installing requirements, see logs\setup.log
  exit /b 1
)
"%PY%" scripts\check_env.py
if errorlevel 2 (
  echo [setup] No GPU found. Training will be extremely slow. Fix drivers before running.
  exit /b 2
)
echo [setup] Done.
exit /b 0
