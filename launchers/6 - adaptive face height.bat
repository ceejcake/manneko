@echo off
cd /d "%~dp0.."
rem Use the bundled face detector weights; never try to download them.
set "HF_HUB_CACHE=%CD%\hf_cache\hub"
set "HF_HUB_OFFLINE=1"
setlocal
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Run "1 - setup (run once).bat" first.
    pause
    exit /b 1
)
echo Estimating compact facial proportions ...
"%PY%" -m manneko.app --adaptive
pause
