@echo off
chcp 65001 >nul
title TAI DU LIEU HM3D-SEMANTICS v0.2 (CAN TAI KHOAN MATTERPORT / HUGGINGFACE)
setlocal enabledelayedexpansion

set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
for %%I in ("%SCRIPT_DIR%\..\..") do set "ROOT_DIR=%%~fI"
set "TARGET=%ROOT_DIR%\data\HM3D"
if not exist "%TARGET%" mkdir "%TARGET%"
cd /d "%TARGET%"

echo ======================================================================
echo   TAI HM3D-SEMANTICS v0.2 (MINIVAL + SEMANTIC ANNOTATIONS)
echo   Thu muc dich: %TARGET%
echo ======================================================================
echo.
echo LUU Y QUAN TRONG (ACCESS CONTROL):
echo   HM3D-Semantics yeu cau dang nhap va dong y Academic EULA tai:
echo   1) Matterport License: https://matterport.com/matterport-end-user-license-agreement-academic-use-model-data
echo   2) HuggingFace Gated Dataset: https://huggingface.co/datasets/matterport/hm3d
echo.
echo   Sau khi duoc cap quyen truy cap, lay Access Token (Read) tai:
echo   https://huggingface.co/settings/tokens
echo.

if "%HF_TOKEN%"=="" (
    set /p HF_TOKEN=">> Nhap HuggingFace Token cua ban (hf_...): "
)
if "%HF_TOKEN%"=="" (
    echo [-] Chua co HF_TOKEN. Vui long dang nhap Matterport/HuggingFace va thu lai.
    pause
    exit /b 1
)

echo.
echo [+] Dang kiem tra quyen truy cap va tai goi minival (~705 MB)...
for %%F in (
    "hm3d-minival-glb-v0.2.tar"
    "hm3d-minival-semantic-annots-v0.2.tar"
    "hm3d-minival-semantic-configs-v0.2.tar"
) do (
    echo [+] Dang tai %%~F ...
    curl.exe -f -L -C - -H "Authorization: Bearer %HF_TOKEN%" -o "%%~F" "https://huggingface.co/datasets/matterport/hm3d/resolve/main/minival/%%~F"
    if errorlevel 1 (
        echo [-] Loi khi tai %%~F. Kiem tra lai quyen chap thuan dataset matterport/hm3d hoac HF_TOKEN.
        pause
        exit /b 1
    )
)

echo.
echo [+] Dang giai nen minival...
for %%F in (*.tar) do tar.exe -xf "%%F"
echo [V] Hoan tat tai va giai nen HM3D-Semantics minival tai %TARGET%
pause
