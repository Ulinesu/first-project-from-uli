@echo off
chcp 65001 >nul
if "%~1"=="" (echo Usage: start_labelimg.cmd ^<image_dir^> ^<save_dir^> & exit /b 2)
if "%~2"=="" (echo Usage: start_labelimg.cmd ^<image_dir^> ^<save_dir^> & exit /b 2)
"F:\CollegeStudy\python学\Python_tool\python.exe" -B -S "%~dp0..\phase0\venv_py_boot.py" "%~dp0start_labelimg.py" "%~1" "%~2" --predefined "%~dp0predefined_classes.txt"
exit /b %ERRORLEVEL%
