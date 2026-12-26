@echo off
setlocal
cd /d "%~dp0"
py -3.13 -m venv .venv
if errorlevel 1 exit /b 1
.venv\Scripts\python.exe -m pip install -r mp2mm-requirements.txt
if errorlevel 1 exit /b 1
.venv\Scripts\python.exe -m PyInstaller mp2mm.spec --noconfirm --distpath dist --workpath build\pyinstaller
if errorlevel 1 exit /b 1
echo Built dist\mp2mm\mp2mm.exe
