"""Paths and cluster settings for the DROID -> SuperDex asset pipeline.

Everything is overridable with environment variables so the same code runs on the interactive node,
on Slurm workers and inside the MCP server.
"""
import os
from pathlib import Path

REPO = Path(os.environ.get('D2S_REPO', '/iliad2/u/samrat/meta/project_superdex'))
PKG = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('D2S_ROOT', '/iliad/u/samrat/droid2sim'))          # workspaces, caches (NFS, shared)
EPISODES = ROOT / 'episodes'
CACHE = ROOT / 'cache'
LOCAL = Path(os.environ.get('D2S_LOCAL', '/scr/samrat/droid2sim'))           # per-node fast disk (envs, frame copies)

# SuperDex
TUNER = Path(os.environ.get('D2S_TUNER', str(REPO / 'build-fp32/py3-none-linux_x86_64/bin/superdex_asset_tuner')))
ASSETS = REPO / 'assets'
DROID_BOTS = PKG / 'assets' / 'bots'          # FR3 + Robotiq 2F-85 with the DROID 90 deg mount (+ pad-friction variant)

# Python environments
PY = os.environ.get('D2S_PY', str(PKG.parent / 'envs/python.sh') + ' d2s')     # analysis + server env (node-local, uv-built)
SAM_PY = os.environ.get('D2S_SAM_PY', str(PKG.parent / 'envs/python.sh') + ' sam')  # SAM 3 (torch) env
HF_HOME = os.environ.get('D2S_HF_HOME', str(LOCAL / 'hf'))   # node-local model cache (SAM 3 downloads with $HF_TOKEN)

# DROID raw data (public GCS bucket)
GCS = 'https://storage.googleapis.com'
DROID_PREFIX = 'robotics/droid_raw/1.0.1'
ANNOTATIONS_URL = f'{GCS}/gresearch/{DROID_PREFIX}/aggregated-annotations-030724.json'

# Slurm: CPU-only jobs must never land on iliad-hgx-1 (the H200 node).
# Claude model that runs the pipeline agent (claude CLI aliases). Opus by default; Fable selectable per run.
AGENT_MODELS = {'opus': 'Opus', 'fable': 'Fable'}
AGENT_MODEL = os.environ.get('D2S_AGENT_MODEL', 'opus')
SLURM_ACCOUNT = os.environ.get('D2S_SLURM_ACCOUNT', 'iliad-satvik')   # user: submit to iliad-satvik (own GPU quota)
SLURM_PARTITION = os.environ.get('D2S_SLURM_PARTITION', 'iliad-lo')   # user rule: iliad-lo partition, iliad-satvik account
SLURM_CPU_EXCLUDE = os.environ.get('D2S_SLURM_CPU_EXCLUDE', 'iliad-hgx-1')

# Cameras: DROID ZED 2 exterior cameras and ZED Mini wrist camera at HD720
EXT_FX, WRIST_FX = 530.0, 730.0
IMG_W, IMG_H = 1280, 720
REPLAY_OFFSET_S = 0.5          # make_tuner offsets the joint keys so the bot settles at the first pose


def episode_dir(eid: str) -> Path:
    return EPISODES / eid.replace('+', '_')
