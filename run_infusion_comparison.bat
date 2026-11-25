@echo off
setlocal
if not defined RIG_PYTHON set "RIG_PYTHON=C:\Users\sippylab\anaconda3\envs\rig\python.exe"
if not exist "%RIG_PYTHON%" (
    echo The rig Python interpreter was not found:
    echo   %RIG_PYTHON%
    echo Set RIG_PYTHON to your rig environment's python.exe and try again.
    pause
    exit /b 1
)
cd /d "%~dp0"
"%RIG_PYTHON%" -m fp_viewer --mode infusion %*
if errorlevel 1 (
    echo.
    echo FP Viewer Infusion Multi-Comparison exited with an error. See the message above and logs\fp_viewer.log.
    echo For a missing SciPy package, run:
    echo "%RIG_PYTHON%" -m pip install --no-deps scipy==1.15.3
    pause
    exit /b 1
)
