@echo off
setlocal enabledelayedexpansion
title BUOI REVIEW SPRINT S06 - CBF-QP, SEMCAL v0, REAL-TIME (GATE G3)

set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"
set "BASE_DIR=%ROOT_DIR%\.."
cd /d "%BASE_DIR%"

set "PY_BIN=%BASE_DIR%\.venv\Scripts\python.exe"
if not exist "%PY_BIN%" set "PY_BIN=python"

echo ======================================================================
echo      DE TAI: SEMANTIC 3DGS REAL-TIME PATH PLANNING
echo      BUOI REVIEW SPRINT S06 - GATE G3 REAL-TIME (20 Hz)
echo      Sinh vien: Do Hoang Khanh Nam  -  Co van: TS. Huynh Vo Trung Dung
echo ======================================================================
echo.
echo [1/4] BUOC 1: CHAY UNIT TESTS (CBF-QP DUNG TRUOC TUONG, METRICS SSV, SEMCAL v0)...
echo ----------------------------------------------------------------------
"%PY_BIN%" "%ROOT_DIR%\tests\test_s06_modules.py"
if errorlevel 1 (
    echo [-] Unit test that bai.
    pause
    exit /b 1
)

echo.
echo [2/4] BUOC 2: XEM KET QUA PILOT P5 (ECE SEMCAL v0 vs VOTING) & PHAN TICH B5...
echo ----------------------------------------------------------------------
"%PY_BIN%" -c "import json; d=json.load(open('Sprint06/logs/pilot_p5_semcal_v0.json', encoding='utf-8')); print('Pilot P5 val (office0):', d['val_comparison'])"

echo.
echo [3/4] BUOC 3: XEM BANG T_total (E6-PILOT) & E1-PILOT...
echo ----------------------------------------------------------------------
"%PY_BIN%" -c "import pandas as pd; print(pd.read_csv('results/S06/e6_pilot.csv')[['n_local_gaussians','pipeline_mode','t_semantic_p50_ms','t_3dgs_p50_ms','t_planning_p50_ms','t_total_p99_ms','passes_g3_50ms']].to_string(index=False))"

echo.
echo [4/4] BUOC 4: KIEM CHUNG TOAN BO DELIVERABLES & GATE G3 SPRINT S06...
echo ----------------------------------------------------------------------
"%PY_BIN%" "%ROOT_DIR%\verify_s06.py"
echo ======================================================================
echo [+] DEMO SPRINT S06 HOAN TAT!
echo ======================================================================
pause
