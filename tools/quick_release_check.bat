@echo off
REM quick_release_check.bat -- quick mesh/timing check before a full
REM Abaqus/Explicit release run.
REM
REM Usage:
REM     quick_release_check.bat <run_dir> <deck.inp> [mass_scaling_factor]
REM
REM Example:
REM     tools\quick_release_check.bat "C:\...\CASE_X\run" assembly_final.inp 100
REM
REM What it does, in order:
REM   1) datacheck on the original deck (syntax, mesh, contacts) -- it does
REM      not solve the dynamics, it only checks that the deck is valid. A few
REM      minutes even on a 30+ MB deck.
REM   2) generates a "quick run" variant with make_fast_deck.py, raising the
REM      *FIXED MASS SCALING target (the loading rate does not change: see
REM      the make_fast_deck.py docstring for why).
REM   3) datacheck on the fast variant too.
REM
REM It NEVER launches the full explicit solve (neither on the original deck
REM nor on the fast variant): that stays an explicit choice of the user,
REM because it is the step that costs hours of CPU and a licence. After a
REM full run of the fast variant, still check ALLKE/ALLIE (<5-10%) before
REM trusting the result as quasi-static.
REM
REM It does not touch deployment_core.py, module_04 or any other pipeline
REM code: it only orchestrates existing Abaqus/Python commands.

setlocal enabledelayedexpansion

if "%~2"=="" (
    echo Usage: quick_release_check.bat ^<run_dir^> ^<deck.inp^> [mass_scaling_factor]
    exit /b 1
)

set "RUN_DIR=%~1"
set "DECK=%~2"
set "FACTOR=%~3"
if "%FACTOR%"=="" set "FACTOR=100"

if not exist "%RUN_DIR%" (
    echo Folder not found: %RUN_DIR%
    exit /b 1
)

REM --- interpreter: same resolution as run_tevar.bat (.env, then fallback) --
REM A bare `python` can land on the Microsoft Store alias stub instead of the
REM real Python if there is no "python" interpreter on the system PATH.
set "PYEXE="
if exist "%~dp0..\.env" (
    for /f "usebackq eol=# tokens=1,* delims==" %%A in ("%~dp0..\.env") do (
        if not "%%~A"=="" if not "%%~B"=="" set "%%~A=%%~B"
    )
)
if defined TEVAR_PYTHON (
    if exist "%TEVAR_PYTHON%" set "PYEXE=%TEVAR_PYTHON%"
)
if not defined PYEXE if exist "%~dp0..\.venv\Scripts\python.exe" set "PYEXE=%~dp0..\.venv\Scripts\python.exe"
if not defined PYEXE if exist "%~dp0..\venv\Scripts\python.exe"  set "PYEXE=%~dp0..\venv\Scripts\python.exe"
if not defined PYEXE (
    py -3 -c "import sys" >nul 2>&1
    if not errorlevel 1 set "PYEXE=py -3"
)
if not defined PYEXE set "PYEXE=python"

pushd "%RUN_DIR%" || exit /b 1

if not exist "%DECK%" (
    echo Deck not found in %RUN_DIR%: %DECK%
    popd
    exit /b 1
)

echo === 1/3: datacheck on the original deck ^(%DECK%^) ===
call abaqus job=qc_base input="%DECK%" datacheck cpus=1 interactive
if errorlevel 1 (
    echo Datacheck failed on the original deck: see qc_base.dat before going on.
    popd
    exit /b 1
)

echo === 2/3: fast variant via make_fast_deck.py ^(factor x%FACTOR%^) ===
%PYEXE% "%~dp0make_fast_deck.py" "%DECK%" --factor %FACTOR%
if errorlevel 1 (
    echo make_fast_deck.py failed: no *FIXED MASS SCALING block in the deck?
    popd
    exit /b 1
)

for %%F in ("%DECK%") do set "FASTDECK=%%~nF_fast%%~xF"

echo === 3/3: datacheck on the fast variant ^(!FASTDECK!^) ===
call abaqus job=qc_fast input="!FASTDECK!" datacheck cpus=1 interactive

echo.
echo Done. Check qc_base.dat and qc_fast.dat for mesh/contact errors.
echo The full explicit solve is left to be launched separately, on purpose:
echo     abaqus job=NAME input=!FASTDECK! cpus=8 double=both interactive
echo After the run, check ALLKE/ALLIE ^(^<5-10%%^) before trusting the result.

popd
endlocal
