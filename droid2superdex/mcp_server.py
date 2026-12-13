"""MCP server exposing the droid2superdex pipeline to Claude Code.

Quick queries run in-process; long stages (download, SAM 3, robot replay, calibration, tuner trials, renders,
validation) run as tracked jobs (Slurm or local) so tool calls return immediately; `wait_jobs` blocks up to
`timeout_min` and can be called repeatedly.

Run: envs/python.sh d2s -m droid2superdex.mcp_server      (stdio transport; see droid2superdex/agent.py for the config)
"""
import json, time
from pathlib import Path
from mcp.server.mcpserver import MCPServer
from . import config, catalog, jobs, tune
from .workspace import Workspace, list_workspaces

mcp = MCPServer('droid2superdex', instructions=(
    'Tools for turning a DROID robot episode into a tuned SuperDex asset. Work per episode id (DROID annotation key, '
    'e.g. "REAL+4f8ca688+2023-07-11-14h-32m-01s"). Follow the playbook (droid2superdex/PLAYBOOK.md). Long stages return job '
    'records; call wait_jobs. Images (contact sheets, overlays) are files you can open with the Read tool.'))


def tool(f):
    """Register an MCP tool that returns {'error', 'traceback'} instead of an opaque failure."""
    import functools, traceback

    @functools.wraps(f)
    def safe(*a, **k):
        try:
            return f(*a, **k)
        except Exception as e:
            return {'error': f'{type(e).__name__}: {e}', 'traceback': traceback.format_exc()[-1500:]}
    return mcp.tool()(safe)


def _cli(ws: Workspace, args: str, name: str, where='local', **kw):
    cmd = f'cd {config.PKG.parent} && {config.PY} -m droid2superdex.cli {args}'
    return jobs.submit(ws, name.split('_')[0], cmd, name, where=where, **kw)


# ---------------------------------------------------------------- catalog
@tool
def search_episodes(query: str, exclude: str = '', limit: int = 30, lab: str = '') -> list:
    """Find DROID episodes whose language instructions match every word/regex in `query` (case-insensitive).
    Only episodes whose raw data is published (and so can be fetched) are returned."""
    return catalog.search(query, exclude, limit, lab)


@tool
def describe_episode(episode: str) -> dict:
    """Raw-data folder, files and instructions for one DROID episode."""
    return catalog.describe(episode)


@tool
def list_episodes() -> list:
    """All episode workspaces with their stage status and best scores."""
    return [{'episode': s['episode'], 'stages': {k: v['status'] for k, v in s['stages'].items()}, 'best': s.get('best')} for s in list_workspaces()]


@tool
def episode_state(episode: str) -> dict:
    """Full state.json of an episode workspace (stages, notes, artifacts, calibration, best trials)."""
    return Workspace(episode).state()


@tool
def add_note(episode: str, text: str) -> str:
    """Record a decision or finding in the episode log (shown in the UI)."""
    Workspace(episode).note(text); return 'ok'


@tool
def set_stage(episode: str, stage: str, status: str, info: str = '') -> dict:
    """Mark a pipeline stage (fetch, frames, segment, calibrate, build, baseline, tune, validate, render) pending/running/done/failed."""
    return Workspace(episode).stage(stage, status, info=info)['stages'][stage]


# ---------------------------------------------------------------- data
@tool
def fetch_episode(episode: str) -> dict:
    """Download the raw episode, extract replay signals and frames, write contact sheets (job)."""
    ws = Workspace(episode); return _cli(ws, f'fetch {episode}', 'fetch')


@tool
def segment(episode: str, object_prompt: str, table_prompt: str = 'table', cams: str = 'ext1,ext2,wrist', where: str = 'slurm') -> dict:
    """SAM 3 masks (object / robot / table) for the cameras (GPU job). object_prompt e.g. 'yellow towel', 'black t-shirt'."""
    ws = Workspace(episode)
    cmd = (f'cd {config.PKG.parent} && HF_HOME={config.HF_HOME} {config.SAM_PY} -m droid2superdex.sam_worker {ws.dir} '
           f'--object "{object_prompt}" --table "{table_prompt}" --cams {cams}')
    ws.update(lambda s: s.update(object_prompt=object_prompt, table_prompt=table_prompt)); ws.stage('segment', 'running')
    return jobs.submit(ws, 'segment', cmd, 'segment', where=where, gpu=(where == 'slurm'), cpus=8, mem='48G', hours=4)


@tool
def robot_replay(episode: str) -> dict:
    """Replay the recorded joints with no object (SuperDex asset tuner) for calibration anchors (job)."""
    return _cli(Workspace(episode), f'botrun {episode}', 'botrun')


@tool
def calibrate(episode: str, refine: bool = False) -> dict:
    """Pick the exterior camera whose DROID extrinsics best match the robot silhouette (optionally refine), and compute
    grasp anchors (pad position + lowest fingertip z per gripper close). Needs segment + robot_replay (job)."""
    return _cli(Workspace(episode), f'calibrate {episode}' + (' --refine' if refine else ''), 'calibrate')


@tool
def footprint(episode: str, z: float, frame: int = 0) -> dict:
    """Back-project the SAM object mask onto the horizontal plane z: extents + min-area rectangle (x, y, yaw, length, width)."""
    from . import calibrate as cal
    ws = Workspace(episode); pts = cal.backproject(ws, 'object', frame, z); r = cal.fit_rectangle(pts)
    return {'n_px': int(len(pts)), 'rectangle': r, 'extent_x': [float(pts[:, 0].min()), float(pts[:, 0].max())],
            'extent_y': [float(pts[:, 1].min()), float(pts[:, 1].max())]}


@tool
def fit_round_table(episode: str, z: float) -> dict:
    """Fit a round table (centre, radius) at height z to the SAM table mask in the chosen camera."""
    from . import calibrate as cal
    return cal.fit_round_table(Workspace(episode), z)


# ---------------------------------------------------------------- scenes and trials
@tool
def save_scene_spec(episode: str, spec_json: str) -> dict:
    """Save a scene spec (JSON string; see droid2superdex/scene.py docstring) and build it. Returns tunables and mesh info,
    including per-joint motion ('points at <lo>' / 'points at <hi>'), cable attachments (how far each end was moved to
    reach its part) and 'previews': PNGs of every joint at the start / middle / end of its range and close-ups of every
    connection. Read the previews and compare them with the wrist frames before running trials. The build fails if a
    joint drives a part into another part or the support, if assets overlap at spawn, or if a cable ends far from
    the part it is attached to."""
    from . import scene
    ws = Workspace(episode); spec = json.loads(spec_json); tune.save_spec(ws, spec); out = scene.build(ws, spec)
    return {'scene': str(out), 'tunables': json.loads((out / 'tunables.json').read_text()), 'info': json.loads((out / 'obj/info.json').read_text())}


@tool
def run_trial(episode: str, spec: str, values_json: str = '{}', duration_s: float = 0, validate: bool = False,
              keep_rrd: bool = False, where: str = 'slurm') -> dict:
    """One superdex_asset_tuner run of scene `spec` with tunable values (JSON, e.g. '{"bend": 1e-5, "mu_m": 120}'), scored
    (occlusion-aware SAM IoU, per phase) and optionally penetration-checked. duration_s=0 runs the whole episode (job)."""
    return tune.submit_trial(Workspace(episode), spec, json.loads(values_json), where, duration_s or None, validate, keep_rrd)


@tool
def sweep(episode: str, spec: str, axes_json: str, duration_s: float = 0, where: str = 'slurm') -> list:
    """Submit the cartesian product of axes (JSON {name: [values]}) as trials (Slurm CPU jobs)."""
    ws = Workspace(episode)
    return [tune.submit_trial(ws, spec, v, where, duration_s or None)['name'] for v in tune.grid(None, json.loads(axes_json))]


@tool
def job_status(episode: str) -> list:
    """All jobs of an episode with their current status."""
    return jobs.job_table(Workspace(episode))


@tool
def wait_jobs(episode: str, names_json: str = '[]', timeout_min: float = 10) -> dict:
    """Block until the named jobs (JSON list; empty = all unfinished) finish or timeout_min passes."""
    ws = Workspace(episode); names = json.loads(names_json)
    if not names: names = [r['name'] for r in jobs.job_table(ws) if r['status'] in ('pending', 'running', 'configuring')]
    done = jobs.wait(ws, names, poll=20, timeout_h=timeout_min / 60)
    return {'finished': done, 'still_running': [n for n in names if n not in done]}


@tool
def job_log(episode: str, name: str, tail: int = 40) -> str:
    """Last lines of a job's log."""
    p = Workspace(episode).path('logs', f'{name}.log')
    return '\n'.join(p.read_text(errors='replace').splitlines()[-tail:]) if p.exists() else 'no log'


@tool
def results(episode: str, spec: str = '') -> list:
    """Scored trials (best first): score, per-phase IoU, values, validation."""
    return tune.results(Workspace(episode), spec or None)


@tool
def validate_trial(episode: str, trial: str) -> dict:
    """Penetration check on every frame of a kept trial (needs keep_rrd or validate) (job)."""
    return _cli(Workspace(episode), f'validate {episode} --trial {trial}', f'validate_{trial}'[:60])


@tool
def overlay_image(episode: str, trial: str, frames_json: str = '[]') -> str:
    """JPEG of sim (red) vs real SAM object (cyan) + robot (magenta) outlines for a kept trial. Open it with Read."""
    from . import render
    ws = Workspace(episode); r = json.loads(ws.path('runs', trial, 'result.json').read_text())
    frames = json.loads(frames_json) or list(range(0, ws.n_frames(), max(1, ws.n_frames() // 9)))[:9]
    return str(render.overlay(ws, r['run'], ws.path('sim', f'v_{r["spec"]}'), frames))


@tool
def asset_types() -> dict:
    """Every asset type a scene spec can use, with its required / optional parameters and documentation, plus the
    example specs (assets/examples/*.json: e.g. wall_charger with folding prongs and a USB-A port, usb_a_plug,
    phone_connector). Model any rigid or articulated object with type 'object' (parts + joints + cuts + ports):
    adapt an example's sizes and colours to the episode, or compose new parts. Several objects go in one scene as
    an 'assets' list (see the scene.py docstring, also returned here)."""
    import importlib
    from . import scene as sc
    from .assets import object as oa
    out = {'scene_spec': sc.__doc__, 'types': {}, 'examples': {},
           'contact_keys': list(oa.CONTACT_KEYS), 'robot_finger_contact_default_with_rigid_parts': sc.GRIP_CONTACT}
    for t in sc.BUILDERS:
        mod = importlib.import_module(sc.BUILDERS[t].__module__)
        out['types'][t] = {'required': sc.REQUIRED[t], 'optional': sc.OPTIONAL[t], 'doc': mod.__doc__}
    for f in sorted((Path(__file__).parent / 'assets/examples').glob('*.json')):
        out['examples'][f.stem] = json.loads(f.read_text())
    return out


@tool
def sample_color(episode: str, cam: str = '', kind: str = 'object', x: int = -1, y: int = -1) -> dict:
    """Real colour of the object in the video, to colour assets like the real thing: median rgb (0..1) inside the SAM
    `kind` mask over a few frames, or with x, y (full-resolution pixel, e.g. read off a contact sheet or overlay)
    around that pixel, for one part (a white charger body vs its silver prongs). Put it in the asset's "color"
    (cloth, cable) or a part's "color" (object)."""
    from . import score
    return score.sample_color(Workspace(episode, create=False), cam or None, None, kind, [x, y] if x >= 0 and y >= 0 else None) or {'error': 'no pixels (no mask / frame)'}


@tool
def run_probes(episode: str, trial: str, values_json: str = '', name: str = '', asset: str = '') -> dict:
    """Realism probes on a trial's cloth material in SuperDex: cantilever bending length, stretch at 1 N / 5 cm, hang by a
    corner, Cusick drape coefficient, tilt-to-slide friction - each against typical ranges for real fabric of that kind.
    values_json overrides the trial's tunables (to test a candidate before replaying it). Every asset is probed (one
    result per asset) unless `asset` names one. Non-cloth assets get category defaults (mass, slide friction, cable
    bending length, joint hold / torque, connector pull-out force) plus the asset spec's own "probes" list; their
    ranges are assumed priors. Results in probes/<name>[__<asset>].json (job)."""
    ws = Workspace(episode); args = (f'probe {episode} --trial {trial}' + (f" --values '{values_json}'" if values_json else '')
                                     + (f' --name {name}' if name else '') + (f' --asset {asset}' if asset else ''))
    return _cli(ws, args, f'probe_{name or trial}'[:60])


@tool
def probe_results(episode: str) -> dict:
    """Summaries of all probe runs for an episode (value, real-fabric band, inside/outside)."""
    ws = Workspace(episode); out = {}
    for f in sorted(ws.path('probes').glob('*.json')) if ws.path('probes').exists() else []:
        r = json.loads(f.read_text()); out[f.stem] = {'summary': r.get('summary'), 'material': r.get('material')}
    return out


@tool
def render_videos(episode: str, untuned_trial: str, tuned_trial: str) -> dict:
    """Real exterior + wrist videos, untuned and tuned sim videos and the 4-up comparison for the UI (job; trials need sim.rrd)."""
    return _cli(Workspace(episode), f'render {episode} --untuned {untuned_trial} --tuned {tuned_trial}', 'render')


if __name__ == '__main__':
    mcp.run()
