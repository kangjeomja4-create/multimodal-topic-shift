@echo off
setlocal

cd /d "%~dp0"

if "%~4"=="" (
  echo No args provided. Running with sample defaults.
  set TURN_JSONL=turns.jsonl
  set AUDIO_PATH=meeting_16k.wav
  set VIDEO_PATH=meeting.mp4
  set MODEL_PATH=models\topic_shift_model.pt
  set PREDICTION_JSONL=
  set REPORT_MD=
) else (
  set TURN_JSONL=%~1
  set AUDIO_PATH=%~2
  set VIDEO_PATH=%~3
  set MODEL_PATH=%~4
  set PREDICTION_JSONL=%~5
  set REPORT_MD=%~6
)

for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyy-MM-dd"') do set RUN_DATE=%%i
set OUTPUT_DIR=outputs\%RUN_DATE%

if "%PREDICTION_JSONL%"=="" set PREDICTION_JSONL=%OUTPUT_DIR%\topic_shift_predictions.jsonl
if "%REPORT_MD%"=="" set REPORT_MD=%OUTPUT_DIR%\topic_shift_report.md

if not exist "%OUTPUT_DIR%" mkdir "%OUTPUT_DIR%"
set LOG_PATH=%OUTPUT_DIR%\predict_report.log
echo predict_report.bat args: %* > "%LOG_PATH%"
python --version >> "%LOG_PATH%" 2>&1
where python >> "%LOG_PATH%" 2>&1
python -c "import sys; print('python', sys.version)" >> "%LOG_PATH%" 2>&1
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" >> "%LOG_PATH%" 2>&1

python src\multimodal_topic_shift_detector.py ^
  --mode predict ^
  --turns "%TURN_JSONL%" ^
  --audio "%AUDIO_PATH%" ^
  --video "%VIDEO_PATH%" ^
  --model-path "%MODEL_PATH%" ^
  --output "%PREDICTION_JSONL%" >> "%LOG_PATH%" 2>&1

if errorlevel 1 (
  echo Prediction failed.
  exit /b 1
)

python src\topic_shift_report.py ^
  --input "%PREDICTION_JSONL%" ^
  --output "%REPORT_MD%" >> "%LOG_PATH%" 2>&1

if errorlevel 1 (
  echo Report generation failed.
  exit /b 1
)

echo Saved predictions to %PREDICTION_JSONL%
echo Saved report to %REPORT_MD%
echo Log saved to %LOG_PATH%
python src\output_index.py >> "%LOG_PATH%" 2>&1
endlocal
