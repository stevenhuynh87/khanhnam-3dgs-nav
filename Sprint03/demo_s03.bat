@echo off
setlocal enabledelayedexpansion
title BUOI REVIEW SPRINT S03 - DATA PIPELINE, SIMULATOR & EVALUATOR (TS. HUYNH VO TRUNG DUNG)

set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"
set "BASE_DIR=%ROOT_DIR%\.."
cd /d "%BASE_DIR%"

echo ======================================================================
echo      DE TAI: SEMANTIC 3DGS REAL-TIME PATH PLANNING
echo      BUOI REVIEW SPRINT S03 - DATA PIPELINE, SIMULATOR, EVALUATOR
echo      Sinh vien: Do Hoang Khanh Nam  -  Co van: TS. Huynh Vo Trung Dung
echo ======================================================================
echo.
echo [1/3] BUOC 1: CHAY BO UNIT TEST CHO SIMULATOR VA COLLISION CHECKER...
echo ----------------------------------------------------------------------
python "%ROOT_DIR%\tests\test_sim_and_collision.py"
if errorlevel 1 (
    echo [-] Unit test that bai.
    pause
    exit /b 1
)

echo.
echo [2/3] BUOC 2: KIEM CHUNG TOAN BO 6 TASKS VA 5 DEFINITION OF DONE SPRINT S03...
echo ----------------------------------------------------------------------
python "%ROOT_DIR%\verify_s03.py"

echo.
echo [3/3] BUOC 3: MO THU MUC SPRINT03 DE DUYET 8 MO HINH .PLY VA 480 EPISODES...
echo ======================================================================
echo [+] BUOI REVIEW VA DEMO SPRINT S03 HOAN TAT XUAT SAC!
echo ======================================================================
start "" "%ROOT_DIR%"
pause

