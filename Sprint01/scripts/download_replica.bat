@echo off
chcp 65001 >nul
title TẢI TẬP DỮ LIỆU REPLICA DATASET (CHO SPRINT S02)
cd /d "%~dp0"

set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
for %%I in ("%SCRIPT_DIR%\..\..") do set "ROOT_DIR=%%~fI"
set "TARGET=%ROOT_DIR%\data\Replica"
if not exist "%TARGET%" mkdir "%TARGET%"
cd /d "%TARGET%"

echo ======================================================================
echo           TẢI VÀ GIẢI NÉN REPLICA DATASET (CHÍNH THỨC)
echo           Thư mục đích: %TARGET%
echo ======================================================================
echo.
echo Lưu ý: Toàn bộ tập dữ liệu Replica gồm 17 phần (khoảng 30 GB).
echo Hãy đảm bảo đường truyền mạng ổn định trước khi tiếp tục.
echo.
pause

echo [+] Đang tải các phần replica_v1_0.tar.gz...
for %%p in (a b c d e f g h i j k l m n o p q) do (
    echo [+] Đang tải parta%%p...
    curl.exe -L -C - --remote-name https://github.com/facebookresearch/Replica-Dataset/releases/download/v1.0/replica_v1_0.tar.gz.parta%%p
)

echo.
echo [+] Đang ghép các phần tải về thành merge.tar.gz...
copy /b replica_v1_0.tar.gz.part* merge.tar.gz

echo.
echo [+] Đang giải nén tập dữ liệu...
tar.exe -xvzf merge.tar.gz

echo.
echo [+] Dọn dẹp tệp tạm...
del merge.tar.gz
del replica_v1_0.tar.gz.part*

echo.
echo ======================================================================
echo [HOÀN THÀNH] Tập dữ liệu Replica đã sẵn sàng tại: %TARGET%
echo ======================================================================
pause

