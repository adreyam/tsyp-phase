@echo off
REM City Brain on Windows (no Godot Twin): the orchestrator (mock source unless brain\config\brain.yaml says live),
REM the three axis engines and the control center. Each service opens its own window; stop_brain.bat closes them.
REM   start_brain.bat --live   the Triplet C Twin and Guardian: Kafka readings and verdicts, MCP commands.
REM                            Settings in ..\.env (copy ..\.env.example), ca.crt and brain.password in ..\secrets\.
REM                            Only the orchestrator and the control center start (the engines bring their own mocks).
setlocal
cd /d "%~dp0"
set "B=%~dp0"
set "LIVE="
if /i "%~1"=="--live" set "LIVE=1"
if /i "%~1"=="--kafka" set "LIVE=1"
if defined LIVE (
  set "CITY_BRAIN_SOURCE=live"
  set "CITY_BRAIN_GUARDIAN=kafka"
  if not exist "%B%..\.env" echo WARNING: ..\.env not found: copy .env.example to .env and put the Twin host's IP in KAFKA_BOOTSTRAP_SERVERS.
  if not exist "%B%..\secrets\ca.crt" echo WARNING: secrets\ca.crt not found: the broker host sends it privately.
  if not exist "%B%..\secrets\brain.password" echo WARNING: secrets\brain.password not found: the broker host sends it privately.
)
if not defined BRAIN_TOKEN set "BRAIN_TOKEN=tsyp14-brain-dev-token"
if not defined ORCHESTRATOR_TOKEN set "ORCHESTRATOR_TOKEN=tsyp14-control-center-token"
set "PYTHONIOENCODING=utf-8"
set "NO_BROWSER=1"
where python >nul 2>nul || (echo Python was not found. Install Python 3.10+ and tick "Add python.exe to PATH". & pause & exit /b 1)
if not exist "%B%control_center" (echo Old folder layout: run brain\reorganize.sh in Git Bash or WSL first. & pause & exit /b 1)

if defined LIVE (echo [1/5] City Brain orchestrator on http://localhost:8500, LIVE: Triplet C Twin over Kafka + MCP) else (echo [1/5] City Brain orchestrator on http://localhost:8500)
start "CB City Brain orchestrator (8500)" /D "%B%" cmd /k "python -m pip install --quiet -r requirements.txt && python run_brain.py"

if defined LIVE goto control_center

echo [2/5] Energy engine on http://localhost:8400
set "PYTHONPATH=src;."
start "CB Energy engine (8400)" /D "%B%axes\energy\engine\brain" cmd /k "python -m pip install --quiet -r requirements.txt && python -m sim.server --port 8400 --speed 4"
set "PYTHONPATH="

echo [3/5] Transportation engine on http://localhost:8010, with its mock Twin (9001) and mock Guardian (9002)
set "T=%B%axes\transportation\engine\brain"
set "LOGS_DIR=%B%axes\transportation\engine\logs"
set "BRAIN_URL=http://127.0.0.1:8010"
start "CB Transport mock Twin (9001)" /D "%T%" cmd /k "python -m mocks.mock_twin"
start "CB Transport mock Guardian (9002)" /D "%T%" cmd /k "python -m mocks.mock_guardian"
start "CB Transport engine (8010)" /D "%T%" cmd /k "run_city.bat"

echo [4/5] Pollution engine (waste and air) on http://localhost:8100
start "CB Pollution engine (8100)" /D "%B%axes\pollution\engine\brain" cmd /k "python -m pip install --quiet -r requirements.txt && python -m demo.live --no-browser"

:control_center
echo [5/5] Control center on http://localhost:8765
timeout /t 8 /nobreak >nul
start "CB Control center (8765)" /D "%B%control_center" cmd /k "python server.py"
timeout /t 3 /nobreak >nul
start "" "http://localhost:8765"
echo All started. Close everything with stop_brain.bat.
timeout /t 6 >nul
