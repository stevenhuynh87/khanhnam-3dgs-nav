@echo off
setlocal enabledelayedexpansion
title BUOI REVIEW SPRINT S05 - SEMANTIC LIFTING + PSSF v1 (GATE G2 PROTOTYPE)

set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"
set "BASE_DIR=%ROOT_DIR%\.."
cd /d "%BASE_DIR%"

set "PY_BIN=%BASE_DIR%\.venv\Scripts\python.exe"
if not exist "%PY_BIN%" set "PY_BIN=python"

echo ======================================================================
echo      DE TAI: SEMANTIC 3DGS REAL-TIME PATH PLANNING
echo      BUOI REVIEW SPRINT S05 - SEMANTIC LIFTING + PSSF v1 (GATE G2)
echo      Sinh vien: Do Hoang Khanh Nam  -  Co van: TS. Huynh Vo Trung Dung
echo ======================================================================
echo.
echo [1/4] BUOC 1: CHAY UNIT TEST (ELLIPSOID, SPATIAL HASH, PSSF GRADIENT, LIFTING)...
echo ----------------------------------------------------------------------
"%PY_BIN%" "%ROOT_DIR%\tests\test_pssf_and_lifting.py"
if errorlevel 1 (
    echo [-] Unit test that bai.
    pause
    exit /b 1
)

echo.
echo [2/4] BUOC 2: IN BANG LATENCY PILOT P4 (results/S05/latency.csv)...
echo ----------------------------------------------------------------------
"%PY_BIN%" -c "import pandas as pd; print(pd.read_csv('results/S05/latency.csv').to_string(index=False))"

echo.
echo [3/4] BUOC 3: CHAY DEMO 1 EPISODE END-TO-END (LIFTING -> PSSF -> CBF-QP)...
echo ----------------------------------------------------------------------
"%PY_BIN%" "%ROOT_DIR%\src\run_e2e_episode.py"

echo.
echo [4/4] BUOC 4: KIEM CHUNG TOAN BO TASKS & DEFINITION OF DONE SPRINT S05...
echo ----------------------------------------------------------------------
"%PY_BIN%" "%ROOT_DIR%\verify_s05.py"
echo ======================================================================
echo [+] DEMO SPRINT S05 HOAN TAT!
echo ======================================================================
pause
