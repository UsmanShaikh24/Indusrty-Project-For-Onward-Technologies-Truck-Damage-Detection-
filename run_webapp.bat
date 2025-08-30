@echo off
title Truck Damage Detection System - Web Application
color 0A

echo ========================================
echo    Truck Damage Detection System
echo ========================================
echo.
echo Starting Web Application...
echo.
echo This will automatically open your browser
echo at: http://localhost:5000
echo.
echo ========================================
echo.

REM Navigate to web_app directory
cd /d "%~dp0web_app"

REM Quick Python check (faster)
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found! Please install Python 3.8+
    pause
    exit /b 1
)

REM Start the Flask application
echo Starting Flask application...
start /b python app.py

REM Wait longer for server to fully start (8 seconds)
echo Waiting for server to start...
timeout /t 8 /nobreak >nul

REM Open browser automatically
echo Server should be ready now! Opening web browser...
start http://localhost:5000

echo.
echo ========================================
echo Web application is running!
echo.
echo Browser should open automatically
echo If not, go to: http://localhost:5000
echo.
echo To stop: Close this window or Ctrl+C
echo ========================================
echo.

echo Server is running... (Close to stop)
pause >nul
