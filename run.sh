#!/usr/bin/env bash
# Start the FastAPI backend (port 8000) and the Streamlit UI (port 8501) on macOS or Linux.
# Ctrl+C stops both.
#
#   ./run.sh [--api-only] [--no-browser] [--api-port N] [--ui-port N]
#
# The Windows equivalent is run.ps1.
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_DISABLE_SYMLINKS_WARNING=1

api_only=0; no_browser=0; api_port=8000; ui_port=8501
while (( $# )); do
    case "$1" in
        --api-only) api_only=1 ;;
        --no-browser) no_browser=1 ;;
        --api-port) api_port="$2"; shift ;;
        --ui-port) ui_port="$2"; shift ;;
        *) echo "Unknown option: $1"; exit 2 ;;
    esac
    shift
done

py=.venv/bin/python
if [[ ! -x "$py" ]]; then
    echo "No .venv found. Run setup first:  ./setup.sh"
    exit 1
fi

api_url="http://127.0.0.1:$api_port"
ui_url="http://127.0.0.1:$ui_port"
export API_BASE_URL="$api_url"
if curl -s -o /dev/null "$api_url/health"; then
    echo "Port $api_port is already in use (is the API already running?)."
    exit 1
fi

mkdir -p logs
pids=()
cleanup() { for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done; }
trap cleanup EXIT INT TERM

echo "Starting API on $api_url (log: logs/api.log) ..."
"$py" -m uvicorn app.main:app --host 127.0.0.1 --port "$api_port" >logs/api.log 2>logs/api.err.log &
pids+=($!)

# Model warm-up takes a few seconds on first start.
for _ in $(seq 90); do
    curl -sf "$api_url/health" >/dev/null && break
    kill -0 "${pids[0]}" 2>/dev/null || break
    sleep 1
done
if ! curl -sf "$api_url/health" >/dev/null; then
    echo "API did not start. Last log lines:"
    tail -n 20 logs/api.err.log
    exit 1
fi
printf '\033[32mAPI ready  -> %s/docs\033[0m\n' "$api_url"

if (( api_only )); then
    echo "Press Ctrl+C to stop."
    wait "${pids[0]}"
    exit
fi

"$py" -m streamlit run frontend/streamlit_app.py --server.port "$ui_port" &
pids+=($!)
for _ in $(seq 60); do
    curl -sf "$ui_url/_stcore/health" >/dev/null && break
    sleep 1
done
printf '\033[32mUI ready   -> %s   (Ctrl+C stops both)\033[0m\n' "$ui_url"
if (( ! no_browser )); then
    if command -v open >/dev/null 2>&1; then open "$ui_url"
    elif command -v xdg-open >/dev/null 2>&1; then xdg-open "$ui_url" >/dev/null 2>&1 || true
    fi
fi
wait "${pids[1]}"
