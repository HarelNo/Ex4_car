@echo off
cd /d "%~dp0"
echo Starting Ex4 Real Wi-Fi RC Car Control App (UDP 480p)...
".\.venv\Scripts\python.exe" car_control.py --udp --width 480 %*
if errorlevel 1 (
    echo.
    echo App exited with an error. Make sure the car is powered on and connected to Wi-Fi.
    pause
)
