@echo off
setlocal
set "task_initial=%~dp0..\EMIPI_Net_v2_Recovery_20261125\runs\train_20261125_095253_565945\best.pt"
if not exist "%task_initial%" set "task_initial=C:\Users\default.LAPTOP-H0OJGGUD\PycharmProjects\ASPnet\new\EMIPI_Net_v2_Recovery_20261125\runs\train_20261125_095253_565945\best.pt"
if not exist "%task_initial%" (
    echo Original V2 best.pt was not found. See README for --init-checkpoint.
    pause
    exit /b 1
)
call "%~dp0start_train.bat" --config "%~dp0configs\refine_from_v2.json" --init-checkpoint "%task_initial%" %*
