@echo off
chcp 65001 >nul
title pickle.replay
cd /d "%~dp0"
if not exist "app\uv.exe" goto unzip
set "UV_PYTHON_INSTALL_DIR=%~dp0app\python"
set "UV_CACHE_DIR=%~dp0app\cache"
set "UV_PYTHON_PREFERENCE=only-managed"
set "UV_PYTHON_INSTALL_BIN=0"
set "UV_PYTHON_INSTALL_REGISTRY=0"
set "UV="
"app\uv.exe" run --no-project --no-config --python 3.13 "app\start.py"
if errorlevel 1 pause
exit /b
:unzip
echo.
echo   請先把整個 ZIP 解壓縮（按右鍵，選「解壓縮全部」），再打開解壓縮之後的「開始標記」。
echo   Please extract the whole ZIP first, then open this file again.
echo.
pause
