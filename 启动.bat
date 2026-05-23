@echo off
chcp 65001 >nul
title 音响自动调节音量系统
cd /d "%~dp0"
python auto_volume.py
pause
