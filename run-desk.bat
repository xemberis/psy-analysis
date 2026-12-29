@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"
title Psy Analysis
if not exist ".venv\Scripts\python.exe" (
    echo 请先双击 install.bat 安装工作台所需环境。
    if "%~1"=="" pause
    exit /b 1
)
".venv\Scripts\python.exe" -B -m src.desk %*
set "code=%errorlevel%"
if not "%code%"=="0" if "%~1"=="" (
    echo 工作台未能启动。请确认已关闭重复窗口，或使用 run-desk.bat --browser 打开。
    pause
)
exit /b %code%
