@echo off
setlocal DisableDelayedExpansion
title Campus Waste Classification
pushd "%~dp0"
if errorlevel 1 goto dir_error

if not exist "tools\venv_py_boot.py" goto project_error
if not exist "src\app.py" goto project_error
if not exist ".venv\Lib\site-packages\PyQt5" goto venv_error
py -3.10 -B -S -c "import sys; print(sys.version)" >nul 2>&1
if errorlevel 1 goto python_error

if /I "%~1"=="--check" goto preflight
py -3.10 -B -S "tools\venv_py_boot.py" -m src.app
set "APP_EXIT=%ERRORLEVEL%"
if not "%APP_EXIT%"=="0" goto app_error
popd
exit /b 0

:preflight
py -3.10 -B -S "tools\venv_py_boot.py" -c "import importlib.util as u; missing=[m for m in ('PyQt5','torch','ultralytics','cv2','matplotlib','src.app') if u.find_spec(m) is None]; print('Missing modules: '+', '.join(missing) if missing else 'Launcher check passed: Python 3.10, project, virtual environment, desktop modules.'); raise SystemExit(bool(missing))"
set "APP_EXIT=%ERRORLEVEL%"
popd
exit /b %APP_EXIT%

:project_error
echo [ERROR] Project files were not found. Keep this launcher in the project root.
goto failed

:venv_error
echo [ERROR] Project virtual environment or PyQt5 is missing.
echo Follow the README setup instructions first.
goto failed

:python_error
echo [ERROR] Python 3.10 or the Windows Python launcher (py.exe) is missing.
echo Follow the README setup instructions first.
goto failed

:app_error
echo.
echo [ERROR] Desktop application exited with code %APP_EXIT%.
echo Check the traceback above.
goto failed

:dir_error
echo [ERROR] Could not enter the project directory.
if /I "%~1"=="--check" exit /b 1
pause
exit /b 1

:failed
popd
if /I "%~1"=="--check" exit /b 1
pause
exit /b 1
