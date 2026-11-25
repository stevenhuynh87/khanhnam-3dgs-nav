@echo off
echo ====================================================
echo   CHAY MO PHONG GSPLAT BEN TRONG DOCKER (GPU)
echo ====================================================
set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
for %%I in ("%SCRIPT_DIR%\..\..") do set "PROJECT_ROOT=%%~fI"
cd /d "%PROJECT_ROOT%"
docker run --gpus all --rm --ipc=host -e TORCH_EXTENSIONS_DIR=/workspace/.cache/torch_extensions -v "%PROJECT_ROOT%":/workspace -w /workspace gsplat-sim:latest python /workspace/Sprint01/docker/test_simulation.py
if %errorlevel% equ 0 (
    echo.
    echo [XONG] Kiem tra ket qua anh va animation GIF tai thu muc: Sprint01\results\
)
pause
