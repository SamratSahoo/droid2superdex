#!/bin/bash
# Start the droid2superdex web UI on this machine (foreground). Editors with remote port forwarding (Cursor, VS Code)
# pick the port up automatically; otherwise open http://localhost:PORT through any tunnel.
#
# usage:  ./run_ui.sh [PORT]          (default 8765; the next free port is used if it's taken)
#
# Notes:
#  - First start on a node builds a local Python env under /scr/$USER/droid2sim (~30 s).
#  - "Run pipeline" in the UI launches headless Claude Code with your login, and submits Slurm jobs from this machine.
#  - SAM 3 needs HF_TOKEN in the environment (the model is gated); export it before starting.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
PORT=${1:-8765}
while (echo > /dev/tcp/127.0.0.1/$PORT) 2>/dev/null; do
  echo "port $PORT is in use, trying $((PORT + 1))"; PORT=$((PORT + 1))
done
[ -z "$HF_TOKEN" ] && echo "warning: HF_TOKEN is not set; SAM 3 segmentation jobs will fail to download the model."
export D2S_ROOT=${D2S_ROOT:-/iliad/u/$USER/droid2sim}
echo "droid2superdex UI -> http://localhost:$PORT   (host $(hostname -s); Ctrl-C to stop)"
exec "$HERE/envs/python.sh" d2s -m droid2superdex.web.app --host 127.0.0.1 --port "$PORT"
