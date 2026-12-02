@echo off
cd /d "%~dp0"

where py >nul 2>nul
if %errorlevel%==0 (
    set PY=py -3
) else (
    set PY=python
)

%PY% -m venv .venv
if errorlevel 1 goto error
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 goto error

echo.
echo Instalasi selesai. Jalankan run.bat untuk membuka program.
pause
exit /b 0

:error
echo.
echo Instalasi gagal. Periksa versi Python dan koneksi internet.
pause
exit /b 1
