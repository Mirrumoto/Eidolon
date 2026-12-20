@echo off
rem Opens the Eidolon installer: the built exe if present, otherwise straight from source.
cd /d "%~dp0"
if exist "dist\EidolonSetup.exe" (
    start "" "dist\EidolonSetup.exe"
    exit /b 0
)
set "PYTHONPATH=%~dp0src"
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" launcher.py
    exit /b 0
)
where pythonw >nul 2>nul && (
    start "" pythonw launcher.py
    exit /b 0
)
echo Could not find dist\EidolonSetup.exe or Python.
echo Build the exe with: pyinstaller build.spec --noconfirm
pause
