@echo off
rem Sets up CSBot (first run only), checks Rocket League, and starts a match.
rem Just double-click this file.
setlocal EnableExtensions DisableDelayedExpansion
title CSBot
cd /d "%~dp0"

set "SERVER_URL=https://github.com/RLBot/core/releases/download/v5.0.1/RLBotServer.exe"
set "SERVER_SHA256=ead8a7d0517ae79998dee6490c5955d3634cbc7d9281adaa5a1fb1e01e11a4d8"
set "PY=venv\Scripts\python.exe"
set "PS=powershell -NoProfile -ExecutionPolicy Bypass -Command"
rem rlgym 2.0.1 needs numpy 1.x, which has no ready-made package for Python 3.13+
set "PYCHECK=import sys; sys.exit(not (3,11) <= sys.version_info[:2] <= (3,12))"

if not exist run.py goto not_extracted
if not exist requirements.txt goto not_extracted

echo.
echo == Checking Python
if not exist "%PY%" goto make_venv
"%PY%" -c "%PYCHECK%" >nul 2>&1
if not errorlevel 1 goto python_ok

:make_venv
echo First-time setup. This can take a few minutes.
if exist venv rmdir /s /q venv
set "BASEPY="
for %%C in ("py -3.12" "py -3.11" "python") do if not defined BASEPY call :try_python %%~C
if not defined BASEPY goto use_uv
echo Using %BASEPY%
%BASEPY% -m venv venv
if not errorlevel 1 goto venv_made
if exist venv rmdir /s /q venv

:use_uv
echo No usable Python 3.11 or 3.12 here, so uv [https://docs.astral.sh/uv/] will get Python 3.12.
set "UV=uv"
uv --version >nul 2>&1
if not errorlevel 1 goto have_uv
set "UV=.uv\uv.exe"
if exist "%UV%" goto have_uv
set "UV_UNMANAGED_INSTALL=%CD%\.uv"
%PS% "[Net.ServicePointManager]::SecurityProtocol = 'Tls12'; irm https://astral.sh/uv/install.ps1 | iex"
if not exist "%UV%" goto python_failed
:have_uv
"%UV%" venv --seed --python 3.12 venv
if errorlevel 1 goto python_failed

:venv_made
"%PY%" -c "%PYCHECK%" >nul 2>&1
if errorlevel 1 goto python_failed

:python_ok
"%PY%" --version

echo.
echo == Checking Python packages
"%PY%" -c "import filecmp, sys; sys.exit(not filecmp.cmp('requirements.txt', 'venv/installed-requirements.txt', False))" >nul 2>&1
if not errorlevel 1 goto packages_ok
"%PY%" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto packages_failed
copy /y requirements.txt venv\installed-requirements.txt >nul
:packages_ok
echo OK

echo.
echo == Checking RLBotServer
if exist RLBotServer.exe goto server_ok
if exist "%LOCALAPPDATA%\RLBot5\bin\RLBotServer.exe" goto server_ok
echo Downloading RLBotServer...
%PS% "$ErrorActionPreference = 'Stop'; $ProgressPreference = 'SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol = 'Tls12'; Invoke-WebRequest -UseBasicParsing $env:SERVER_URL -OutFile RLBotServer.part; if ((Get-FileHash RLBotServer.part -Algorithm SHA256).Hash -ne $env:SERVER_SHA256) { throw 'The download is damaged.' }"
if errorlevel 1 goto server_failed
move /y RLBotServer.part RLBotServer.exe >nul
if not exist RLBotServer.exe goto server_failed
:server_ok
echo OK

echo.
echo == Checking Rocket League
:check_game
call :game_state
if "%GAME%"=="rlbot" goto game_ready
if "%GAME%"=="normal" goto game_wrong_mode
echo.
echo [WARNING] Rocket League is not running.
echo You don't need to open it yourself: CSBot will start it in RLBot mode.
echo Epic version? First change launcher = "Steam" to "Epic" in rlbot.toml.
echo Press any key to start Rocket League and the match, or close this window to quit.
pause >nul
rem They may have opened the game themselves while this was waiting
call :game_state
if "%GAME%"=="normal" goto game_wrong_mode
goto play

:game_wrong_mode
echo.
echo [WARNING] Rocket League is open, but not in RLBot mode, so the bot can't join.
echo Close Rocket League completely. CSBot will reopen it the right way.
echo Press any key once it's closed, or close this window to quit.
pause >nul
goto check_game

:game_ready
echo Rocket League is running in RLBot mode.

:play
echo.
echo == Starting the match: you are blue, CSBot is orange
"%PY%" run.py
if errorlevel 1 goto run_failed
echo.
echo Match over. Thanks for playing!
pause
exit /b 0

rem ---- helpers ----

:try_python
%* -c "%PYCHECK%" >nul 2>&1
if not errorlevel 1 set "BASEPY=%*"
exit /b 0

:game_state
rem Sets GAME to: none, normal [open, but not in RLBot mode] or rlbot
set "GAME=none"
%PS% "$p = @(Get-CimInstance Win32_Process -Filter \"Name='RocketLeague.exe'\"); if (-not $p) { exit 10 }; if ($p.CommandLine -match ' -rlbot') { exit 12 }; exit 11"
if "%ERRORLEVEL%"=="11" set "GAME=normal"
if "%ERRORLEVEL%"=="12" set "GAME=rlbot"
exit /b 0

rem ---- errors ----

:not_extracted
echo [ERROR] run.py is missing. Right-click CSBot.zip, choose "Extract All", and run Windows.bat from the extracted folder.
goto fail
:python_failed
echo [ERROR] Could not set up Python. See README.md for manual setup.
goto fail
:packages_failed
echo [ERROR] Could not install the Python packages. Check your internet connection and try again.
goto fail
:server_failed
if exist RLBotServer.part del RLBotServer.part
echo [ERROR] Could not download RLBotServer. Your antivirus may have blocked it.
echo You can install RLBot v5 instead: https://github.com/RLBot/launcher/releases/tag/installer
goto fail
:run_failed
echo [ERROR] CSBot stopped with an error. See the messages above.
:fail
echo.
pause
exit /b 1
