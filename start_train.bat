@echo off
cd /d "%~dp0"
setlocal
set "task_python=%~dp0..\..\.venv\Scripts\python.exe"
if not exist "%task_python%" set "task_python=C:\Users\default.LAPTOP-H0OJGGUD\PycharmProjects\ASPnet\.venv\Scripts\python.exe"
if not exist "%task_python%" set "task_python=python"
"%task_python%" "%~dp0main.py" %*
pause
