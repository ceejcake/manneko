@echo off
cd /d "%~dp0.."
rem Use the bundled face detector weights; never try to download them.
set "HF_HUB_CACHE=%CD%\hf_cache\hub"
set "HF_HUB_OFFLINE=1"
setlocal
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" (
    "%PY%" -V && goto install
)
py -3.13 -m venv .venv && goto install
py -3.12 -m venv .venv && goto install
python -c "import sys; sys.exit(sys.version_info[:2] not in [(3,12),(3,13)])" && python -m venv .venv && goto install
echo Install Python 3.13 or 3.12 and try again.
pause
exit /b 1
:install
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 (
    echo Installation failed. Check the error above and rerun setup.
    pause
    exit /b 1
)
echo.
echo Done. Start the app with "2 - label faces.bat" or "3 - browse references.bat".
pause
