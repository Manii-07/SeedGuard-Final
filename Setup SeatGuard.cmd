@echo off
setlocal
pushd "%~dp0"
if not exist ".runtime" md ".runtime"
if not exist ".runtime\python312.dll" (
    curl.exe -fLsS --retry 2 -o ".runtime\python.zip" "https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip"
    if errorlevel 1 goto :failed
    powershell.exe -NoProfile -Command "$a = '.runtime/python.zip'; if ((Get-FileHash -LiteralPath $a).Hash -ne '4ACBED6DD1C744B0376E3B1CF57CE906F9DC9E95E68824584C8099A63025A3C3') { exit 1 }; Expand-Archive -LiteralPath $a -DestinationPath '.runtime' -Force -ErrorAction Stop"
    if errorlevel 1 goto :failed
)
(
    echo python312.zip
    echo .
    echo ..
    echo import site
) > ".runtime\python312._pth"
".runtime\python.exe" -m pip --version > nul 2>&1
if errorlevel 1 (
    curl.exe -fLsS --retry 2 -o ".runtime\get-pip.py" "https://bootstrap.pypa.io/get-pip.py"
    if errorlevel 1 goto :failed
    ".runtime\python.exe" ".runtime\get-pip.py" --no-cache-dir --no-warn-script-location
    if errorlevel 1 goto :failed
)
".runtime\python.exe" -m pip install --no-cache-dir --no-warn-script-location --only-binary=:all: -r requirements.txt
if errorlevel 1 goto :failed
echo Setup complete. Open "Run SeatGuard.cmd".
popd
exit /b 0

:failed
echo Setup could not finish. Check the error above and your internet connection.
pause
popd
exit /b 1
