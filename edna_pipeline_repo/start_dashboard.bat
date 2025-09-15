@echo off
echo 🧬 Starting eDNA AI Pipeline Dashboard...
echo 🌐 Dashboard will open at: http://localhost:8501
echo 🛑 Press Ctrl+C to stop the dashboard
echo.

cd /d "%~dp0"
python start_dashboard.py

pause
