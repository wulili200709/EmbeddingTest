@echo off
setlocal
set "SCRIPT_DIR=%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT_DIR%build_py312.ps1" %*

if errorlevel 1 (
    echo.
    echo LC System build failed.
    exit /b 1
)

echo.
echo LC System build completed.
endlocal
