@echo off
setlocal
pushd "%~dp0"
if not exist ".runtime\python.exe" (
    echo Run "Setup SeatGuard.cmd" first to prepare Python.
    pause
    exit /b 1
)
set "MPLCONFIGDIR=%CD%\.runtime\mpl-cache"
".runtime\python.exe" -m seatguard %*
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" pause
popd
exit /b %RESULT%
