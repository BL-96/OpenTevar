@echo off
setlocal EnableDelayedExpansion
title OpenTevar GUI

REM ---------------------------------------------------------------------
REM  Starts the OpenTevar GUI.
REM
REM  No absolute paths in here: the folder of this .bat IS the code folder,
REM  so the repo can be moved or cloned elsewhere and this keeps working.
REM  Machine-dependent paths (Python interpreters, VMTK) live in the .env
REM  file next to this one, which is not versioned. The commented template
REM  is .env.example.
REM ---------------------------------------------------------------------
cd /d "%~dp0"

REM --- 0) load .env, if present ---------------------------------------
REM Skips empty lines and comments (eol=#). Do not put quotes around the
REM values in .env: they would end up inside the path.
if exist "%~dp0.env" (
    echo Config      : .env
    for /f "usebackq eol=# tokens=1,* delims==" %%A in ("%~dp0.env") do (
        if not "%%~A"=="" if not "%%~B"=="" set "%%~A=%%~B"
    )
) else (
    echo Config      : no .env  ^(copy .env.example to .env to pin the paths^)
)

REM --- 1) interpreter: .env, then local venv, then py -3, then python --
set "PYEXE="
if defined TEVAR_PYTHON (
    if exist "%TEVAR_PYTHON%" (
        set "PYEXE=%TEVAR_PYTHON%"
    ) else (
        echo WARNING: TEVAR_PYTHON points to a non-existent file:
        echo          %TEVAR_PYTHON%
        echo          falling back to automatic search.
    )
)
if not defined PYEXE if exist "%~dp0.venv\Scripts\python.exe" set "PYEXE=%~dp0.venv\Scripts\python.exe"
if not defined PYEXE if exist "%~dp0venv\Scripts\python.exe"  set "PYEXE=%~dp0venv\Scripts\python.exe"

if not defined PYEXE (
    py -3 -c "import sys" >nul 2>&1
    if not errorlevel 1 set "PYEXE=py -3"
)
if not defined PYEXE (
    python -c "import sys" >nul 2>&1
    if not errorlevel 1 set "PYEXE=python"
)

if not defined PYEXE (
    echo.
    echo ERROR: no Python 3 interpreter found.
    echo Install Python 3, or set the right one in .env:
    echo     TEVAR_PYTHON=C:\path\python.exe
    echo.
    pause
    exit /b 1
)

echo Interpreter : %PYEXE%
if defined VMTK_PYTHON echo VMTK        : %VMTK_PYTHON%
echo Code        : %CD%
echo.

REM launch_gui.py checks the dependencies first and says what is missing
%PYEXE% launch_gui.py
set "RC=%ERRORLEVEL%"

if not "%RC%"=="0" (
    echo.
    echo *** The GUI exited with code %RC% ***
    echo See the message above; launch_gui.py lists the missing packages
    echo and they are installed with:  pip install -r requirements.txt
    echo.
    pause
)

endlocal
exit /b %RC%
