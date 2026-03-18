@echo off
setlocal

cd /d "%~dp0"

if not exist outputs (
  echo outputs folder does not exist.
  exit /b 0
)

if /i "%~1"=="all" (
  rmdir /s /q outputs
  echo Removed outputs folder.
  exit /b 0
)

if not "%~1"=="" (
  if "%~2"=="" (
    echo Usage: clean_outputs.bat [all] OR clean_outputs.bat FROM_DATE TO_DATE
    echo Example: clean_outputs.bat 2026-03-01 2026-03-18
    exit /b 1
  )
  powershell -NoProfile -Command ^
    "Get-ChildItem -Path 'outputs' -Directory |" ^
    "Where-Object { $_.Name -match '^\d{4}-\d{2}-\d{2}$' -and $_.Name -ge '%~1' -and $_.Name -le '%~2' } |" ^
    "Remove-Item -Recurse -Force"
  echo Removed outputs folders from %~1 to %~2.
  exit /b 0
)

echo Cleaning files inside outputs\ (keep folder)...
for /d %%d in (outputs\*) do rmdir /s /q "%%d"
for %%f in (outputs\*) do del /q "%%f"
echo Done.
endlocal
