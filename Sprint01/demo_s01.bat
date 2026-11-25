@echo off
setlocal enabledelayedexpansion
title BUOI REVIEW SPRINT S01 - DEMO CHAY THAT GSPLAT (TS. HUYNH VO TRUNG DUNG)

set "S01_DIR=%~dp0"
if "%S01_DIR:~-1%"=="\" set "S01_DIR=%S01_DIR:~0,-1%"
for %%I in ("%S01_DIR%\..") do set "PROJECT_ROOT=%%~fI"
cd /d "%PROJECT_ROOT%"

echo ======================================================================
echo      DE TAI: SEMANTIC 3DGS REAL-TIME PATH PLANNING
echo      BUOI REVIEW SPRINT S01 - DEMO CHAY THAT TREN GPU RTX 4050
echo      Sinh vien: Do Hoang Khanh Nam  -  Co van: TS. Huynh Vo Trung Dung
echo ======================================================================
echo.
echo [1/3] BUOC 1: KIEM CHUNG TOAN BO DELIVERABLES SPRINT S01...
echo ----------------------------------------------------------------------
python Sprint01\verify_s01.py
if errorlevel 1 (
    echo.
    echo [-] Kiem tra verify_s01.py phat hien muc chua dat.
    pause
    exit /b 1
)

echo.
echo [2/3] BUOC 2: CHAY SMOKE TEST GSPLAT RASTERIZATION TRONG DOCKER GPU...
echo ----------------------------------------------------------------------
docker run --gpus all --rm --ipc=host -e TORCH_EXTENSIONS_DIR=/workspace/.cache/torch_extensions -v "%PROJECT_ROOT%":/workspace -w /workspace gsplat-sim:latest python /workspace/Sprint01/scripts/smoke_test_gsplat.py
if errorlevel 1 (
    echo.
    echo [-] Smoke test chua thanh cong. Vui long kiem tra Docker Desktop da bat chua.
    pause
    exit /b 1
)

echo.
echo [3/3] BUOC 3: CHAY MO PHONG TOI UU 50,000 HAT GAUSSIAN (IMAGE FITTING)...
echo ----------------------------------------------------------------------
docker run --gpus all --rm --ipc=host -e TORCH_EXTENSIONS_DIR=/workspace/.cache/torch_extensions -v "%PROJECT_ROOT%":/workspace -w /workspace gsplat-sim:latest python /workspace/Sprint01/docker/test_simulation.py
if errorlevel 1 (
    echo.
    echo [-] Mo phong that bai. Vui long kiem tra GPU.
    pause
    exit /b 1
)

echo.
echo ======================================================================
echo [+] DEMO HOAN TAT XUAT SAC!
echo [+] Dang mo thu muc ket qua anh GIF dong va anh doi chieu...
echo ======================================================================
if exist "%S01_DIR%\results" (
    start "" "%S01_DIR%\results"
)
pause
