#!/usr/bin/env bash
# City Brain: orchestrator on :8500 (mock Triplet C city by default) and the control center on :8765.
# Add --engines to also start the axis engines (brain/axes/start_engines.sh). Ctrl+C stops everything.
# Add --live to use the Triplet C Twin and Guardian: Kafka readings and verdicts, MCP commands (settings in .env).
set -u
ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-$( [ -x "$ROOT/.venv/bin/python" ] && echo "$ROOT/.venv/bin/python" || echo python3 )}"
mkdir -p "$ROOT/logs"
for a in "$@"; do case "$a" in --live|--kafka) export CITY_BRAIN_SOURCE=live CITY_BRAIN_GUARDIAN=kafka;; esac; done
if [ -f "$ROOT/.env" ]; then set -a; . "$ROOT/.env"; set +a; fi
export BRAIN_TOKEN="${BRAIN_TOKEN:-tsyp14-brain-dev-token}" ORCHESTRATOR_TOKEN="${ORCHESTRATOR_TOKEN:-tsyp14-control-center-token}"
export CITY_BRAIN_SOURCE="${CITY_BRAIN_SOURCE:-mock}" PYTHONIOENCODING=utf-8 NO_BROWSER=1
PIDS=()
trap 'echo; kill "${PIDS[@]}" 2>/dev/null; wait 2>/dev/null; exit 0' INT TERM
"$PY" "$ROOT/brain/run_brain.py" >"$ROOT/logs/brain.log" 2>&1 & PIDS+=($!)
sleep 2
if ! kill -0 "${PIDS[0]}" 2>/dev/null; then
  echo "City Brain did not start:"; tail -5 "$ROOT/logs/brain.log"; exit 1
fi
echo "City Brain ($CITY_BRAIN_SOURCE)   http://127.0.0.1:8500/v1/status   (log: logs/brain.log)"
(cd "$ROOT/brain/control_center" && exec "$PY" server.py) >"$ROOT/logs/control-center.log" 2>&1 & PIDS+=($!)
echo "Control center         http://127.0.0.1:8765          (log: logs/control-center.log)"
if [[ " $* " == *" --engines "* ]]; then "$ROOT/brain/axes/start_engines.sh" & PIDS+=($!); fi
wait
