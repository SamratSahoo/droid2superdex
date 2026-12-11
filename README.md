# droid2superdex

**droid2superdex** turns a single [DROID](https://droid-dataset.github.io) robot episode into a physics asset
in [SuperDex](https://github.com/facebookresearch/project_superdex). It rebuilds the manipulated object,
replays the recorded robot motion against it in SuperDex, and tunes the object's physics until the simulated
replay matches the real video. The match is real contact physics only: no attachments, guide forces or extra
damping, and no penetration on any frame.

Claude Code runs the pipeline end to end through an MCP server, so one button in the web UI takes an
episode from raw video to a tuned asset.

The Python package, its CLI and the MCP server are named `droid2sim`.

## Setup

**Requirements:** a Linux x86-64 machine with an NVIDIA GPU (SAM 3 and EGL rendering), a SuperDex checkout
with its asset tuner built, [uv](https://docs.astral.sh/uv/), ffmpeg, the
[Claude Code](https://docs.anthropic.com/en/docs/claude-code) CLI logged in, and a Hugging Face token with
access to [`facebook/sam3`](https://huggingface.co/facebook/sam3). Slurm is optional; trials run locally
without it.

Unless noted, every code block starts from the repository root.

### 1. Clone

```bash
git clone https://github.com/SamratSahoo/droid2superdex.git
cd droid2superdex
```

### 2. SuperDex

droid2superdex drives the `superdex_asset_tuner` binary and imports the `superdex.physics` Python bindings from a
SuperDex checkout. Cloth and garment scenes need shell (cloth) actors in prefabs, a SuperDex change in
`mochi_prefab.*`, `physics_recorder.cpp`, `bot_scene.cpp` and `archive_utils.cpp`. Build the tuner with it
(the default path is `build-fp32/py3-none-linux_x86_64/bin/superdex_asset_tuner`).

### 3. Configure

```bash
export D2S_REPO=/path/to/project_superdex        # SuperDex checkout (its .venv provides superdex.physics)
export D2S_ROOT=/path/to/shared/droid2superdex   # episode workspaces and caches (shared disk)
export D2S_LOCAL=/scr/$USER/droid2sim             # fast node-local disk for the Python environments
export HF_TOKEN=...                               # SAM 3 is a gated model
```

| Variable | Default | Purpose |
|---|---|---|
| `D2S_TUNER` | `$D2S_REPO/build-fp32/.../superdex_asset_tuner` | asset tuner binary |
| `D2S_SLURM_ACCOUNT` | `iliad` | Slurm account |
| `D2S_SLURM_PARTITION` | `iliad,iliad-lo` | Slurm partitions |
| `D2S_SLURM_CPU_EXCLUDE` | `iliad-hgx-1` | node that CPU-bound jobs (trials included) must avoid |

### 4. Python environments

```bash
envs/python.sh d2s -c "import droid2sim"   # analysis, web and MCP environment
envs/python.sh sam -c "import torch"       # SAM 3 environment
```

`envs/python.sh` builds each environment with uv under `$D2S_LOCAL` on first use (about 30 s per node),
because imports over NFS can take minutes. The `d2s` environment links in SuperDex's `superdex` package.

### 5. Start the UI

```bash
./run_ui.sh          # http://localhost:8765 (the next free port if taken)
```

Editors with port forwarding (Cursor, VS Code) pick the port up automatically. Otherwise tunnel it:
`ssh -N -L 8765:<node>:8765 <login host>`.

## Pipeline

Search for an episode in the UI, open it and press **Run pipeline** (or tick several and press **Run
selected**). The UI starts a headless Claude Code session that follows
[`droid2sim/PLAYBOOK.md`](droid2sim/PLAYBOOK.md) and calls the stages below as MCP tools. The same stages are
CLI subcommands:

```bash
envs/python.sh d2s -m droid2sim.cli <subcommand> ...
```

Each episode's state (stages, notes, jobs, best trials) is in `$D2S_ROOT/episodes/<episode>/state.json`.

### 1. Find and fetch

```bash
envs/python.sh d2s -m droid2sim.cli search "fold the towel" --exclude unfold
envs/python.sh d2s -m droid2sim.cli describe <EPISODE>
envs/python.sh d2s -m droid2sim.cli fetch <EPISODE>
```

`fetch` downloads the trajectory, metadata and the three camera MP4s from DROID's public bucket, extracts
frames and writes contact sheets. Compare `recorded_task` (what the operator typed while recording) with the
instructions: DROID's language annotations are occasionally attached to the wrong episode.

### 2. Segment

```bash
envs/python.sh d2s -m droid2sim.cli segment <EPISODE> --object "yellow towel"
```

SAM 3 masks for the object (text prompt and video tracking), the robot and the table, per camera. Runs as a
GPU job.

### 3. Calibrate

```bash
envs/python.sh d2s -m droid2sim.cli botrun <EPISODE>
envs/python.sh d2s -m droid2sim.cli calibrate <EPISODE> --refine
```

`botrun` replays the robot alone. `calibrate` picks the exterior camera whose DROID extrinsics best match the
robot silhouette (forward kinematics is exact), optionally refines it, and records the grasp anchors: pad
position and lowest fingertip at each gripper close.

### 4. Build the scene

```bash
envs/python.sh d2s -m droid2sim.cli footprint <EPISODE> --z -0.07
envs/python.sh d2s -m droid2sim.cli spec <EPISODE> --file spec.json
envs/python.sh d2s -m droid2sim.cli build <EPISODE> --spec <NAME>
```

A scene spec names the asset type (`cloth_sheet`, `tshirt`, `rigid_box`, `drawer_cabinet`), its geometry and
material, the support surface (`box`, `round` or `none`) and the robot settings. `build` writes standard
SuperDex files into `sim/v_<NAME>/`: `.mochi_prefab`, `droid.superdex_scene`, `replay.superdex_task` and
`replay.superdex_tuner`, with the material values as `prefabOverrides`. Any of them opens in SuperDex Studio.

### 5. Tune

```bash
envs/python.sh d2s -m droid2sim.cli submit <EPISODE> --spec <NAME> --values '{"bend": 1.5e-6}' --validate --keep-rrd
envs/python.sh d2s -m droid2sim.cli sweep <EPISODE> --spec <NAME> --axes '{"bend": [1e-6, 3e-6, 1e-5]}'
envs/python.sh d2s -m droid2sim.cli results <EPISODE>
```

Each trial is one `superdex_asset_tuner run` of the scene with some override values, scored afterwards.
`submit` and `sweep` queue Slurm jobs (`--where local` runs them here); `trial` runs one in the foreground.

### 6. Validate and probe

```bash
envs/python.sh d2s -m droid2sim.cli validate <EPISODE> --trial <TRIAL>
envs/python.sh d2s -m droid2sim.cli probe <EPISODE> --trial <TRIAL>
```

`validate` checks every frame for penetration. `probe` runs textile bench tests on the trial's material (see
[Metrics](#metrics)).

### 7. Render

```bash
envs/python.sh d2s -m droid2sim.cli render <EPISODE> --untuned <TRIAL> --tuned <TRIAL>
```

Writes the real exterior, real wrist, untuned sim and tuned sim videos and a 2×2 comparison. The UI plays
the four in sync and **Export video** downloads the 2×2.

## Metrics

Trials are ranked in this order: whole-episode runs before partial ones, penetration-free before invalid,
probed before unprobed, then by

```
objective = IoU − 0.1 × realism penalty
```

**IoU:** occlusion-aware silhouette IoU between the simulated object and the SAM 3 object mask, rendered from
the calibrated camera. Pixels covered by the real or simulated robot are excluded. Frames where SAM 3 lost the
object are skipped. Reported overall and per phase (before the grasp, each grasp, between grasps, end).

**Realism penalty:** how far the material sits outside the range for real fabric on each probe, summed in
range widths (0 means every probe is in range):

| Probe | Test | Towel | T-shirt |
|---|---|---|---|
| Bending length | ASTM D1388 cantilever | 2.5–5 cm | 1.2–2.8 cm |
| Stretch | 5 cm strip under 1 N | 1–8 % | 3–25 % |
| Sag | hung by one corner | 0–3 % | 0–6 % |
| Drape coefficient | Cusick drape | 0.55–0.85 | 0.25–0.5 |
| Slide friction | tilt-to-slide on the support | 0.4–0.9 | 0.3–0.7 |

**Validity:** on every frame, no cloth self-intersection, no cloth inside a robot link, no finger edge through
the cloth, and no cloth below the support surface.

## Using Claude Code directly

The MCP server works in any Claude Code session:

```bash
claude mcp add droid2sim -- "$PWD/envs/python.sh" d2s -m droid2sim.mcp_server
```

Then ask, for example, "run the droid2superdex pipeline on `<EPISODE>`". The server exposes the stages above as
tools (`fetch_episode`, `segment`, `calibrate`, `save_scene_spec`, `run_trial`, `sweep`, `results`,
`validate_trial`, `run_probes`, `render_videos`, …) plus job and note tools.

## Interactive viewer

**Open interactive asset** loads the tuned (or untuned) asset in a live SuperDex simulation on its support
surface. Drag to pull it on a spring, Shift-click to poke it, or use **Lift a corner**, **Gust of air** and
**Hang by corner**. Large cloth meshes use a coarser copy (about 1,500 nodes) to run near real time.

## Episodes

| Episode | Task | Asset | IoU (untuned → tuned) | Probes in range | Valid frames |
|---|---|---|---|---|---|
| `AUTOLab+44bb9c36+2023-11-26-15h-53m-17s` | Fold the towel in half | `cloth_sheet` | 0.605 → 0.726 | 5 / 5 | 267 / 267 |
| `REAL+4f8ca688+2023-07-11-14h-32m-01s` | Fold the black shirt in half | `tshirt` | 0.601 → 0.802 | 2 / 5 (in progress) | 256 / 256 |

## Repository layout

| Path | Contents |
|---|---|
| `droid2sim/catalog.py` | DROID search, download, signals, frames |
| `droid2sim/sam_worker.py` | SAM 3 segmentation |
| `droid2sim/calibrate.py` | camera choice and refinement, grasp anchors, footprints, table fits |
| `droid2sim/scene.py`, `droid2sim/assets/` | SuperDex scene and prefab generation, tunables |
| `droid2sim/tune.py`, `droid2sim/jobs.py` | trials, sweeps, Slurm and local jobs |
| `droid2sim/score.py`, `droid2sim/penetration.py`, `droid2sim/probes.py` | IoU, validity, realism probes |
| `droid2sim/render.py` | videos, 2×2 export, overlays |
| `droid2sim/mcp_server.py`, `droid2sim/agent.py`, `droid2sim/PLAYBOOK.md` | Claude Code integration |
| `droid2sim/web/`, `droid2sim/viewer/` | web UI and interactive simulation |
| `envs/` | environment builder, requirements, Slurm UI launcher |

## Limits

- A whole-episode cloth trial takes about 1–1.5 hours of CPU; an end-to-end run submits a few dozen.
- Transparent objects (clear cups, bottles) are largely invisible to SAM 3, so IoU cannot score them.
- Granular and liquid contents are not simulated.
