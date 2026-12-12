#!/bin/bash
# Run the droid2superdex web UI as a Slurm job (CPU node, never iliad-hgx-1) and print the ssh tunnel command.
# usage: envs/serve_ui.sh [PORT] [CPUS]
PORT=${1:-8765}; CPUS=${2:-16}; HERE=$(cd "$(dirname "$0")/.." && pwd); LOG=${D2S_ROOT:-/iliad/u/$USER/droid2sim}/ui.%j.log
mkdir -p "$(dirname "$LOG")"
JID=$(sbatch --parsable -A iliad-satvik -p iliad-lo --exclude=iliad-hgx-1 -c "$CPUS" --mem=64G -t 7-00:00:00 -J d2s_ui -o "$LOG" \
      --wrap "$HERE/envs/python.sh d2s -m droid2superdex.web.app --port $PORT")
echo "submitted UI job $JID; waiting for a node..."
for i in $(seq 1 120); do
  NODE=$(squeue -h -j "$JID" -o %N); [ -n "$NODE" ] && break; sleep 5
done
[ -z "$NODE" ] && { echo "still pending: check 'squeue -j $JID'"; exit 0; }
echo "UI running on $NODE:$PORT"
echo "on your laptop:  ssh -N -L $PORT:$NODE.stanford.edu:$PORT <your login host>   then open http://localhost:$PORT"
