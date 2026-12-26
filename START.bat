@echo off
setlocal

title Mini AlphaZero

echo Installing dependencies...
python -m pip install -r requirements.txt --quiet
if errorlevel 1 (
    echo Failed to install dependencies.
    pause
    exit /b 1
)

echo.
echo Starting Mini AlphaZero at http://localhost:5000
start "" http://localhost:5000
python server.py --sims 150

pause
