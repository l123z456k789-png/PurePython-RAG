chcp 65001 >nul
@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo ============================================================
echo SteelRAG Streamlit Demo
echo ============================================================
echo Project: %CD%
echo.

if not exist ".venv\Scripts\streamlit.exe" (
    echo [ERROR] Streamlit was not found in .venv.
    echo Expected: "%CD%\.venv\Scripts\streamlit.exe"
    echo.
    echo Create the environment and install dependencies first:
    echo     python -m venv .venv
    echo     .venv\Scripts\python.exe -m pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

if not exist "app.py" (
    echo [ERROR] app.py was not found in "%CD%".
    echo Put start_demo.bat in the project root and try again.
    echo.
    pause
    exit /b 1
)

set "PORT_PID="
for /f "tokens=5" %%P in ('netstat -ano ^| findstr /C:":8501" ^| findstr /C:"LISTENING"') do set "PORT_PID=%%P"
if defined PORT_PID (
    echo [ERROR] Port 8501 is already in use by PID %PORT_PID%.
    echo Close that process first, or run:
    echo     taskkill /PID %PORT_PID% /T /F
    echo.
    pause
    exit /b 1
)

echo Starting SteelRAG on http://localhost:8501 ...
echo The default browser should open automatically.
echo Press Ctrl+C in this window to stop the server.
echo.

".venv\Scripts\streamlit.exe" run app.py --server.port 8501 --server.headless false --browser.gatherUsageStats false
set "EXITCODE=%ERRORLEVEL%"

echo.
if not "%EXITCODE%"=="0" (
    echo [ERROR] Streamlit exited with code %EXITCODE%.
    echo Check the messages above. Common causes:
    echo   - dependencies missing: .venv\Scripts\python.exe -m pip install -r requirements.txt
    echo   - port 8501 occupied by another process
    echo   - app.py import error or invalid .env
    echo.
) else (
    echo Streamlit stopped.
    echo.
)
pause
exit /b %EXITCODE%
