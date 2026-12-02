@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo Virtual environment belum ada. Jalankan setup.bat terlebih dahulu.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" main.py --orientation portrait
if errorlevel 1 pause
