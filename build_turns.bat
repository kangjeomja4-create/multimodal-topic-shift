@echo off
setlocal

cd /d "%~dp0"

if "%~1"=="" (
  echo No args provided. Trying to auto-detect media and HF token.
  set INPUT_MEDIA=
  for %%f in (meeting.mp4 meeting.wav meeting.m4a meeting.mp3 *.mp4 *.wav *.m4a *.mp3) do (
    if not defined INPUT_MEDIA if exist "%%f" set INPUT_MEDIA=%%f
  )
  if "%INPUT_MEDIA%"=="" (
    echo Could not find media file. Provide INPUT_MEDIA explicitly.
    exit /b 1
  )
  if not defined HF_TOKEN set HF_TOKEN=%HF_TOKEN%
  if "%HF_TOKEN%"=="" (
    echo HF_TOKEN environment variable is not set. Provide HF token explicitly.
    exit /b 1
  )
  set OUTPUT_JSONL=
  set WAV_OUTPUT=
) else (
  if "%~2"=="" (
    echo Usage: build_turns.bat INPUT_MEDIA_OR_URL HF_TOKEN [OUTPUT_JSONL] [WAV_OUTPUT]
    echo Example: build_turns.bat meeting.mp4 YOUR_HF_TOKEN outputs\turns.jsonl outputs\meeting_16k.wav
    echo Example: build_turns.bat https://www.youtube.com/watch?v=VIDEO_ID YOUR_HF_TOKEN
    exit /b 1
  )
  set INPUT_MEDIA=%~1
  set HF_TOKEN=%~2
  set OUTPUT_JSONL=%~3
  set WAV_OUTPUT=%~4
)

for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyy-MM-dd"') do set RUN_DATE=%%i
set OUTPUT_DIR=outputs\%RUN_DATE%
if not exist "%OUTPUT_DIR%" mkdir "%OUTPUT_DIR%"

if "%OUTPUT_JSONL%"=="" set OUTPUT_JSONL=%OUTPUT_DIR%\turns.jsonl
if "%WAV_OUTPUT%"=="" set WAV_OUTPUT=%OUTPUT_DIR%\meeting_16k.wav
set LOG_PATH=%OUTPUT_DIR%\build_turns.log
echo build_turns.bat args: %* > "%LOG_PATH%"
python --version >> "%LOG_PATH%" 2>&1
where python >> "%LOG_PATH%" 2>&1
python -c "import sys; print('python', sys.version)" >> "%LOG_PATH%" 2>&1
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" >> "%LOG_PATH%" 2>&1

python src\meeting_turn_builder.py ^
  --input "%INPUT_MEDIA%" ^
  --output "%OUTPUT_JSONL%" ^
  --wav-output "%WAV_OUTPUT%" ^
  --hf-token "%HF_TOKEN%" >> "%LOG_PATH%" 2>&1

if errorlevel 1 (
  echo Turn building failed.
  exit /b 1
)

echo Saved turns to %OUTPUT_JSONL%
echo Log saved to %LOG_PATH%
python src\output_index.py >> "%LOG_PATH%" 2>&1
endlocal
