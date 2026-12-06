@echo off
REM Launch the offline sentiment dashboard (app.py).
REM Double-click this file. It does not need a terminal or "conda activate".

REM Go to the folder this .bat file is in, so app.py can find clean_eda.py.
cd /d "%~dp0"

REM Python from the "textmining" conda environment.
set "PY=%USERPROFILE%\miniconda3\envs\textmining\python.exe"

REM If it is not there (e.g. on the other student's laptop), use whatever "python" is on PATH.
if not exist "%PY%" (
    echo textmining environment not found at %PY%
    echo Trying "python" from PATH instead. Activate the textmining env first if this fails.
    set "PY=python"
)

REM Opens English + French. Japanese + Arabic can be chosen with the pair switch at the top of the
REM sidebar. To open Japanese + Arabic first instead, add:  --pair ja_ar
"%PY%" app.py

REM Keep the window open if the app crashed, so the error message can be read.
if errorlevel 1 (
    echo.
    echo The app exited with an error. See the message above.
    pause
)
