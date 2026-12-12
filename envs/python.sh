#!/bin/bash
# Node-local Python for droid2superdex: builds /scr/$USER/droid2sim/<env> with uv on first use (NFS imports can take minutes),
# then execs python. usage: python.sh d2s|sam [args...]
set -e
ENV=${1:-d2s}; shift || true
HERE=$(cd "$(dirname "$0")" && pwd)
LOCAL=${D2S_LOCAL:-/scr/$USER/droid2sim}
UV=${UV:-$HOME/.local/bin/uv}
export UV_CACHE_DIR=$LOCAL/uvcache UV_PYTHON_INSTALL_DIR=$LOCAL/uvpy
V=$LOCAL/$ENV
OVR="$HERE/overrides-$ENV.txt"   # optional: pins that override a dependency's own pin
stale() { [ "$HERE/requirements-$ENV.txt" -nt "$V/.ok" ] || { [ -f "$OVR" ] && [ "$OVR" -nt "$V/.ok" ]; }; }
if [ ! -x "$V/bin/python" ] || stale; then
  mkdir -p "$LOCAL"; exec 9>"$LOCAL/.$ENV.lock"; flock 9
  NEW=0; [ -x "$V/bin/python" ] || { "$UV" venv -q -p 3.12 "$V" && NEW=1; }
  if [ "$NEW" = 1 ] || stale; then
    # in place: an existing env is upgraded, never recreated, so jobs already running on this node keep working
    "$UV" pip install -q -p "$V/bin/python" -r "$HERE/requirements-$ENV.txt" $([ -f "$OVR" ] && echo --override "$OVR") && touch "$V/.ok"
  fi
  if [ "$NEW" = 1 ]; then
    if [ "$ENV" = d2s ]; then   # SuperDex physics python bindings from the repo venv (for the interactive viewer)
      SP=$("$V/bin/python" -c 'import site; print(site.getsitepackages()[0])'); mkdir -p "$LOCAL/superdex_link"
      ln -sfn "${D2S_REPO:-/iliad2/u/samrat/meta/project_superdex}/.venv/lib/python3.12/site-packages/superdex" "$LOCAL/superdex_link/superdex"
      echo "$LOCAL/superdex_link" > "$SP/superdex_repo.pth"
    fi
  fi
  flock -u 9; exec 9>&-   # release before exec: otherwise python inherits the lock and every other job on this node waits for it to exit
fi
export PYTHONPATH="$HERE/..${PYTHONPATH:+:$PYTHONPATH}"
exec "$V/bin/python" "$@"
