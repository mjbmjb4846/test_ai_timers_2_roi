@echo off
echo Motion Capture System - Advanced Setup Script

:: Check if Python is installed
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Error: Python not found! Please install Python 3.7 or higher.
    pause
    exit /b 1
)

:: Create a virtual environment if it doesn't exist
if not exist venv (
    echo Creating virtual environment...
    python -m venv venv
    if %errorlevel% neq 0 (
        echo Error creating virtual environment.
        pause
        exit /b 1
    )
)

:: Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat

:: Install requirements
echo Installing required packages...
pip install --upgrade pip
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo Error installing requirements.
    pause
    exit /b 1
)

echo.
echo Setup complete! You can now run the program using:
echo 1. run_motion_capture.bat - For standard operation
echo.
echo Starting motion capture with recommended settings...
python -m src.motion_capture --min-area 400 --min-pixels 800 --min-flow 0.5 --width 640 --height 480 --denoise median --preroll 3.0 --bg-alpha-still 0.08 --frame-stop-consec 1
pause