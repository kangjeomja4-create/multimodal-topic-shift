@echo off
setlocal

cd /d "%~dp0"

echo [1/2] Installing Python packages...
if not exist outputs mkdir outputs
for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyy-MM-dd"') do set RUN_DATE=%%i
set LOG_PATH=outputs\run_app_%RUN_DATE%.log

echo run_app.bat args: %* > "%LOG_PATH%"
python --version >> "%LOG_PATH%" 2>&1
where python >> "%LOG_PATH%" 2>&1
python -c "import sys; print('python', sys.version)" >> "%LOG_PATH%" 2>&1
python -m pip install -r requirements.txt >> "%LOG_PATH%" 2>&1
if errorlevel 1 (
  echo Failed to install requirements.
  echo Log saved to %LOG_PATH%
  exit /b 1
)

echo [2/2] Starting Streamlit app...
streamlit run src\topic_shift_app.py >> "%LOG_PATH%" 2>&1
if errorlevel 1 (
  echo Failed to start Streamlit app.
  echo Log saved to %LOG_PATH%
  exit /b 1
)

echo Log saved to %LOG_PATH%
endlocal
