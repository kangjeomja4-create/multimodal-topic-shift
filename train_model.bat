@echo off
setlocal

cd /d "%~dp0"

if "%~1"=="" (
  echo No args provided. Running with sample defaults.
  set TURN_JSONL=data\sample_meeting_turns.jsonl
  set AUDIO_PATH=meeting.wav
  set VIDEO_PATH=meeting.mp4
  set MODEL_PATH=models\topic_shift_model.pt
) else (
  set TURN_JSONL=%~1
  set AUDIO_PATH=%~2
  set VIDEO_PATH=%~3
  set MODEL_PATH=%~4
)

if "%MODEL_PATH%"=="" set MODEL_PATH=models\topic_shift_model.pt

if not exist models mkdir models
if not exist outputs mkdir outputs

for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyy-MM-dd"') do set RUN_DATE=%%i
set LOG_PATH=outputs\train_%RUN_DATE%.log
echo train_model.bat args: %* > "%LOG_PATH%"
python --version >> "%LOG_PATH%" 2>&1
where python >> "%LOG_PATH%" 2>&1
python -c "import sys; print('python', sys.version)" >> "%LOG_PATH%" 2>&1
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" >> "%LOG_PATH%" 2>&1

python src\multimodal_topic_shift_detector.py ^
  --mode train ^
  --turns "%TURN_JSONL%" ^
  --audio "%AUDIO_PATH%" ^
  --video "%VIDEO_PATH%" ^
  --model-path "%MODEL_PATH%" >> "%LOG_PATH%" 2>&1

if errorlevel 1 (
  echo Training failed.
  exit /b 1
)

echo Saved model to %MODEL_PATH%
echo Log saved to %LOG_PATH%
python src\output_index.py >> "%LOG_PATH%" 2>&1
endlocal
