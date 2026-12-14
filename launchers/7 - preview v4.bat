@echo off
setlocal
cd /d "%~dp0.."
set "PORTABLE=%USERPROFILE%\OneDrive\Desktop\face-angle-portable\face-angle-portable"
set "PY=%CD%\.venv-gpu\Scripts\python.exe"
if not exist "%PY%" set "PY=%PORTABLE%\.venv-gpu\Scripts\python.exe"
if not exist "%PY%" (
    echo GPU environment missing. See README.md.
    pause
    exit /b 1
)
if not exist "data\images" if exist "%PORTABLE%\data\images" set "MANNEKO_IMAGES=%PORTABLE%\data\images"
if not exist "hf_cache\hub" if exist "%PORTABLE%\hf_cache\hub" set "HF_HUB_CACHE=%PORTABLE%\hf_cache\hub"
set "HF_HUB_OFFLINE=1"
"%PY%" -m manneko.app --v4 --port 8004
if errorlevel 1 pause
