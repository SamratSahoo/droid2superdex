# droid2sim: DROID episode → tuned SuperDex asset

A repeatable pipeline. It takes a DROID robot video, rebuilds the manipulated object as a SuperDex asset, and tunes
the asset's physics so the simulated replay matches the real video. It's built on SuperDex infrastructure:
- `superdex_asset_tuner` runs and tunes the replays;
- `.mochi_prefab`, `.superdex_scene`, `.superdex_task` and `.superdex_tuner` files describe the scenes, with
  `prefabOverrides` as the tunable parameters;
- the `superdex.physics` Python bindings drive the interactive viewer.

Claude Code drives the pipeline headlessly through an MCP server, so one button in the web UI runs a whole
episode.

```
   web UI (FastAPI)  ── Run ──▶  claude -p  (your Claude Code login)  ── MCP ──▶  droid2sim tools
        │                                                                        │
        │◀── state.json / videos / transcript ───────────────────────────────────┤
        │                                                                        ├─ SAM 3 (GPU Slurm job)
        └── interactive viewer (websocket) ◀── superdex.physics live scene        ├─ superdex_asset_tuner trials (CPU Slurm jobs)
                                                                                 └─ scoring / validation / renders
```

## Quick start
```bash
cd /iliad2/u/samrat/meta/project_superdex/superdex_droid2sim
envs/python.sh d2s -m droid2sim.web.app --port 8765        # prints the ssh tunnel command
# on your laptop:
ssh -N -L 8765:<node>.stanford.edu:8765 <login host>        # then open http://localhost:8765
```

**Python environments:**
- `envs/python.sh` builds node-local environments under `/scr/$USER/droid2sim` with uv on first use (about
  30 s), because NFS imports can take minutes.
- `d2s` is the analysis, web and MCP environment. It links in the repo's `superdex` package.
- `sam` is the torch and SAM 3 environment. The model downloads with `$HF_TOKEN`.

**From the UI:**
1. Search DROID episodes by instruction, e.g. "fold towel" with "unfold" excluded.
2. Open an episode and press **Run pipeline**, or tick several episodes and press **Run selected**.
3. Watch progress: stages, the live agent transcript, Slurm jobs, the trial table and notes.
4. When an episode finishes, you get four synchronized videos (real exterior, real wrist, untuned sim, tuned
   sim) and scores per phase.
5. **Interactive viewer:** the tuned (or untuned) asset in a live SuperDex simulation on its support surface.
   - Drag to pull it with a spring on the grabbed nodes.
   - Shift-click to poke it.
   - Pause, reset, and change pull stiffness, grab radius and poke force.

**Without the UI**, the same tools are available from the command line and to any Claude Code session:
```bash
envs/python.sh d2s -m droid2sim.cli search "fold the towel" --exclude unfold
envs/python.sh d2s -m droid2sim.cli fetch <EPISODE>
claude --mcp-config <(echo '{"mcpServers":{"droid2sim":{"command":"'$PWD'/envs/python.sh","args":["d2s","-m","droid2sim.mcp_server"]}}}')
```

## Stages (state in `<D2S_ROOT>/episodes/<episode>/state.json`)
| stage | tool | what |
| --- | --- | --- |
| fetch, frames | `fetch_episode` | raw DROID episode from the public GCS bucket, replay signals, PNG frames, contact sheets |
| segment | `segment` | SAM 3 masks per camera: object (text prompt + video tracking), robot, table. GPU job |
| calibrate | `robot_replay`, `calibrate` | bot-only replay, then the exterior camera whose DROID extrinsics best match the robot silhouette (optional refinement) and grasp anchors (pad position and lowest fingertip per gripper close) |
| build | `footprint`, `fit_round_table`, `save_scene_spec` | object placement on the support plane and a SuperDex scene from a JSON spec (asset types: `cloth_sheet`, `tshirt`, `rigid_box`, `drawer_cabinet`) |
| baseline, tune | `run_trial`, `sweep`, `results`, `overlay_image` | asset tuner trials as Slurm CPU jobs (never on iliad-hgx-1), scored with occlusion-aware SAM 3 silhouette IoU, overall and per phase |
| validate | `validate_trial` | deformables: zero self-intersection, cloth in robot, finger edges through cloth, and cloth below the support, on every frame |
| render | `render_videos` | the four videos and a 4-up comparison |

The agent follows `droid2sim/PLAYBOOK.md`. It covers the rules (real contact physics only, no assists,
validation required) and what the towel and t-shirt episodes taught:
- place the object from the grasp anchors and wrist view, not just the exterior camera;
- rubber-pad and support friction;
- a fabric-soft membrane;
- support height bounded by the fingertips.

## Files
- `droid2sim/catalog.py`: search, download, signals, frames.
- `droid2sim/sam_worker.py`: SAM 3.
- `droid2sim/calibrate.py`: camera, grasp anchors, footprint, table fits.
- `droid2sim/scene.py` and `droid2sim/assets/*`: SuperDex scene and prefab generation, with tunables.
- `droid2sim/tune.py`, `droid2sim/jobs.py`: trials and Slurm.
- `droid2sim/score.py`, `droid2sim/penetration.py`: metrics and validity.
- `droid2sim/render.py`: videos and overlays.
- `droid2sim/mcp_server.py`, `droid2sim/agent.py`: Claude integration.
- `droid2sim/web/`: UI.
- `droid2sim/viewer/sim.py`: interactive SuperDex simulation.

## Notes and limits
- **Shell (cloth) actors in prefabs:** the scenes load them through a SuperDex change in `mochi_prefab.*`,
  `physics_recorder.cpp`, `bot_scene.cpp` and `archive_utils.cpp` that adds `actors.shell` to prefabs. That
  change is in the working tree but not committed. The asset tuner binary in `build-fp32` was built with it.
- **Viewer speed:** the interactive viewer uses a coarser copy of big cloth meshes (about 1,500 nodes) and
  SuperDex's default interactive contact. Expect about 0.25× to 1× real time depending on node load.
  Articulated assets are viewable in SuperDex Studio, which has drag built in.
- **Run cost:** each full-episode cloth trial takes about 20–90 minutes of CPU time. An end-to-end run
  submits a few dozen trials.
