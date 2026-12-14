@echo off
setlocal enabledelayedexpansion
title BUOI REVIEW SPRINT S04 - BASELINE B1, B3, B4, B5 & CHON SEGMENTER 2D

set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"
set "BASE_DIR=%ROOT_DIR%\.."
cd /d "%BASE_DIR%"

set "PY_BIN=%BASE_DIR%\.venv\Scripts\python.exe"
if not exist "%PY_BIN%" set "PY_BIN=python"

echo ======================================================================
echo      DE TAI: SEMANTIC 3DGS REAL-TIME PATH PLANNING
echo      BUOI REVIEW SPRINT S04 - BASELINE B1, B3, B4, B5
echo      Sinh vien: Do Hoang Khanh Nam  -  Co van: TS. Huynh Vo Trung Dung
echo ======================================================================
echo.
echo [1/4] BUOC 1: CHAY UNIT TEST CAC BASELINE B1, B3, B4, B5...
echo ----------------------------------------------------------------------
"%PY_BIN%" "%ROOT_DIR%\tests\test_baselines.py"
if errorlevel 1 (
    echo [-] Unit test that bai.
    pause
    exit /b 1
)

echo.
echo [2/4] BUOC 2: DEMO BENCHMARK BASELINE (B1, B3, B5)...
echo ----------------------------------------------------------------------
echo   [1] Doc bang tong hop tu results\S04\baselines.parquet (nhanh)
echo   [2] Chay truc tiep lai 1 scene x 5 episode (room0) de demo live
set "DEMO_OPT=1"
set /p "DEMO_OPT=Chon che do [1/2, mac dinh 1]: "
if "%DEMO_OPT%"=="2" (
    echo [+] Dang chay live benchmark 1 scene x 5 episode tren room0...
    "%PY_BIN%" "%ROOT_DIR%\src\run_baselines.py" --scenes room0 --episodes 5 --out "%ROOT_DIR%\logs\demo_live_room0_5ep.parquet" --summary "%ROOT_DIR%\logs\demo_live_room0_5ep.json"
) else (
    "%PY_BIN%" -c "import pandas as pd; df = pd.read_parquet('results/S04/baselines.parquet'); print(df.groupby(['baseline_id','baseline_name','scene_name'])[['success','spl','violation_rate_pct','min_clearance_m','plan_latency_p50_ms','plan_latency_p99_ms']].mean().round(4))"
)

echo.
echo [3/4] BUOC 3: KIEM TRA KET QUA CHON SEGMENTER 2D...
echo ----------------------------------------------------------------------
"%PY_BIN%" "%ROOT_DIR%\src\benchmark_segmenter_2d.py"

echo.
echo [4/4] BUOC 4: KIEM CHUNG TOAN BO TASKS & DEFINITION OF DONE SPRINT S04...
echo ----------------------------------------------------------------------
"%PY_BIN%" "%ROOT_DIR%\verify_s04.py"
echo ======================================================================
echo [+] DEMO SPRINT S04 HOAN TAT!
echo ======================================================================
pause
