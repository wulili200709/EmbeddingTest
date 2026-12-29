@echo off
setlocal
cd /d "%~dp0"
py -3.12 -B -m ui.workflow_dialog --conveyor
if errorlevel 1 (
  echo Please check Python 3.12 and requirements.txt.
  pause
)
endlocal
