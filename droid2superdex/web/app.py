"""droid2superdex web UI (FastAPI): episode browser, one-button pipeline runs (Claude Code headless), progress, the four
videos (real exterior, real wrist, untuned sim, tuned sim) and an interactive viewer of the tuned asset.

Run on a cluster node:  droid2superdex/envs/python.sh d2s -m droid2superdex.web.app --port 8765
Then on your laptop:    ssh -N -L 8765:<node>:8765 <login host>   and open http://localhost:8765
"""
import argparse, asyncio, json, os, threading, time
from pathlib import Path
import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from .. import agent, catalog, config, jobs, tune
from ..workspace import Workspace, list_workspaces

STATIC = Path(__file__).parent / 'static'
app = FastAPI(title='droid2superdex')
app.mount('/static', StaticFiles(directory=STATIC), name='static')


@app.middleware('http')
async def no_stale_ui(request, call_next):
    # Browsers (Firefox, Chrome) cache scripts heuristically when no policy is sent, so a reload after an update could
    # run old JS against new HTML. no-cache = revalidate every time (cheap: the ETag answers 304 when unchanged).
    resp = await call_next(request)
    if request.url.path == '/' or request.url.path.startswith(('/static/', '/viewer/')):
        resp.headers['Cache-Control'] = 'no-cache'
    return resp


@app.get('/', response_class=HTMLResponse)
def index():
    return (STATIC / 'index.html').read_text()


@app.get('/viewer/{eid}', response_class=HTMLResponse)
def viewer_page(eid: str):
    return (STATIC / 'viewer.html').read_text()


# ------------------------------------------------------------------ catalog
@app.get('/api/search')
def search(q: str, exclude: str = '', limit: int = 40, lab: str = ''):
    return catalog.search(q, exclude, limit, lab)


@app.get('/api/describe/{eid}')
def describe(eid: str):
    return catalog.describe(eid)


@app.get('/api/preview/{eid}')
def preview_info(eid: str):
    """Facts and frame strips for a search result, without adding it to the library."""
    try:
        d = catalog.preview(eid)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    d['sheets'] = {c: f'/api/preview/{eid}/sheet/{c}' for c in d['sheets']}
    d['in_library'] = (config.episode_dir(eid) / 'state.json').exists()
    return d


@app.get('/api/preview/{eid}/sheet/{cam}')
def preview_sheet(eid: str, cam: str):
    p = config.CACHE / 'previews' / eid.replace('+', '_') / f'{cam}.jpg'
    if cam not in catalog.PREVIEW_CAMS or not p.exists(): raise HTTPException(404)
    return FileResponse(p, media_type='image/jpeg')


@app.get('/api/preview/{eid}/{serial}')
def preview(eid: str, serial: str):
    """Stream the raw DROID MP4 straight from GCS (for browsing before a run)."""
    d = catalog.describe(eid)
    name = next((k for k in d['files'] if k.endswith(f'MP4/{serial}.mp4')), None)
    if not name: raise HTTPException(404)
    from fastapi.responses import RedirectResponse
    import urllib.parse
    return RedirectResponse(f'{config.GCS}/gresearch/' + urllib.parse.quote(d['prefix'] + name))


# ------------------------------------------------------------------ episodes
def _ws(eid: str) -> Workspace:
    """An existing workspace, or 404. Read endpoints must not create one (a tab still polling a deleted episode
    would otherwise bring it back)."""
    try:
        return Workspace(eid, create=False)
    except FileNotFoundError:
        raise HTTPException(404, f'episode {eid} is not in the library (deleted?)')


@app.get('/api/episodes')
def episodes():
    out = []
    for s in list_workspaces():
        a = s.get('agent', {})
        out.append({'episode': s['episode'], 'instructions': (s.get('instructions') or [''])[0],
                    'stages': {k: v['status'] for k, v in s['stages'].items()}, 'best': s.get('best'), 'agent': a.get('status')})
    return out


@app.get('/api/episode/{eid}')
def episode(eid: str):
    ws = _ws(eid); s = ws.state(); s['agent'] = agent.status(eid); s['jobs'] = jobs.job_table(ws)[-40:]
    rs = tune.results(ws); top = rs[:30]; names = {r['trial'] for r in top}
    # the best 30, plus the 10 most recent so new trials are visible even when they rank low
    s['results'] = top + [r for r in sorted(rs, key=lambda r: -r['iteration']) if r['trial'] not in names][:10]
    s['videos'] = {k: f'/api/episode/{eid}/file?path={Path(v).relative_to(ws.dir)}' for k, v in s.get('artifacts', {}).items()
                   if str(v).endswith('.mp4') and Path(v).exists()}
    return s


@app.get('/api/episode/{eid}/timeline')
def timeline(eid: str):
    """Per-frame occlusion-aware IoU of the best tuned / untuned trials + phases + frame times (for the scrub chart)."""
    ws = _ws(eid); s = ws.state(); best = s.get('best') or {}; out = {'series': {}}
    try:
        ep = ws.episode(); out['t'] = ep['t']; out['n'] = len(ep['t']); g = ep['g']; out['gripper'] = g
    except Exception:
        return out
    from ..score import default_phases
    out['phases'] = s.get('phases') or default_phases(ws)
    for k in ('tuned', 'untuned'):
        tr = best.get(k)
        if not tr: continue
        f = ws.path('runs', tr, 'result.json')
        if f.exists():
            r = json.loads(f.read_text()); pf = r.get('per_frame') or {}
            out['series'][k] = sorted([[int(a), b] for a, b in pf.items()])
    return out


@app.get('/api/episode/{eid}/export')
def export(eid: str):
    """Download the UI's 2x2 bench (real exterior, real wrist, sim untuned, sim tuned) as one MP4."""
    from .. import render
    ws = _ws(eid)
    try:
        out = render.export_panel(ws)
    except FileNotFoundError as e:
        raise HTTPException(409, str(e))
    return FileResponse(out, media_type='video/mp4', filename=f'{ws.dir.name}_real_vs_sim_2x2.mp4')


@app.post('/api/episode/{eid}/export')
def export_prepare(eid: str):
    """Build (or reuse) the 2x2 export and say where to download it; the button then follows a plain link."""
    from .. import render
    ws = _ws(eid)
    try:
        out = render.export_panel(ws)
    except FileNotFoundError as e:
        raise HTTPException(409, str(e))
    return {'url': f'/api/episode/{eid}/export', 'name': f'{ws.dir.name}_real_vs_sim_2x2.mp4', 'mb': round(out.stat().st_size / 1e6, 1)}


@app.get('/api/episode/{eid}/probes')
def probes_(eid: str):
    ws = _ws(eid); out = {}
    for f in sorted(ws.path('probes').glob('*.json')) if ws.path('probes').exists() else []:
        r = json.loads(f.read_text()); out[f.stem] = {k: r.get(k) for k in ('kind', 'summary', 'material', 'seconds', 't', 'asset', 'type', 'penalty')}
        out[f.stem]['images'] = [f'/api/episode/{eid}/file?path=probes/{p.name}' for p in sorted(ws.path('probes').glob(f'{f.stem}_*.png')) if p.stem.split(f.stem + '_')[-1] in ('hang', 'drape')]
    best = ws.state().get('best') or {}   # which probe file measured the best tuned / untuned trial's actual material
    from .. import tune
    for which in ('tuned', 'untuned'):
        rf = ws.path('runs', str(best.get(which)), 'result.json')
        if best.get(which) and rf.exists():
            rz = tune.realism(ws, json.loads(rf.read_text()))
            if rz: out['_' + which] = rz['probe'].split(', ')   # one probe result per asset with reference ranges
    return out


@app.post('/api/episode/{eid}/run')
def run(eid: str, body: dict = None):
    body = body or {}
    try:
        return agent.start(eid, extra=body.get('instructions', ''), model=body.get('model') or None)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post('/api/episode/{eid}/add')
def add(eid: str):
    """Add an episode to the library without running anything (creates its workspace)."""
    if eid not in catalog.raw_index(): raise HTTPException(404, f'{eid} is not in the DROID raw release')
    ws = Workspace(eid); ws.update(lambda s: s.setdefault('instructions', [str(x).strip() for x in catalog.annotations().get(eid, {}).values()]))
    return {'episode': eid}


@app.post('/api/episode/{eid}/stop')
def stop(eid: str):
    return agent.stop(eid)


@app.post('/api/batch')
def batch(body: dict):
    """Start the pipeline on several episodes at once."""
    try:
        return {e: agent.start(e, extra=body.get('instructions', ''), model=body.get('model') or None) for e in body.get('episodes', [])}
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get('/api/episode/{eid}/transcript')
def transcript(eid: str, since: int = 0):
    return agent.transcript(eid, since)


@app.get('/api/episode/{eid}/stage/{stage}')
def stage(eid: str, stage: str):
    """Intermediate results of one pipeline stage (contact sheets, mask overlays, calibration, specs, trials...)."""
    from .stages import stage_view
    if not (config.episode_dir(eid) / 'state.json').exists(): raise HTTPException(404, 'no such episode')
    return stage_view(_ws(eid), stage)


LIVE_JOB = {'pending', 'running', 'configuring', 'completing'}


@app.delete('/api/episode/{eid}')
def delete_episode(eid: str):
    """Remove an episode from the library. The workspace is moved to $D2S_ROOT/trash/, not erased, so it can be
    restored by moving it back into episodes/. Refused while the agent or any of its jobs is still running."""
    import shutil
    d = config.episode_dir(eid)
    if not (d / 'state.json').exists(): raise HTTPException(404, 'no such episode')
    if agent.status(eid).get('status') == 'running':
        raise HTTPException(409, 'The agent is still running on this episode. Press Stop first.')
    live = [j['name'] for j in jobs.job_table(_ws(eid)) if j.get('status') in LIVE_JOB]
    if live:
        raise HTTPException(409, f'{len(live)} job(s) still running for this episode ({", ".join(live[:5])}{"…" if len(live) > 5 else ""}). '
                                 'Wait for them to finish or cancel them first.')
    trash = config.ROOT / 'trash'; trash.mkdir(parents=True, exist_ok=True)
    dst = trash / f'{d.name}__{time.strftime("%Y%m%d-%H%M%S")}'
    shutil.move(str(d), str(dst))
    return {'episode': eid, 'moved_to': str(dst)}


@app.get('/api/episode/{eid}/file')
def file(eid: str, path: str):
    ws = _ws(eid); p = (ws.dir / path).resolve()
    if not str(p).startswith(str(ws.dir.resolve())) or not p.exists(): raise HTTPException(404)
    return FileResponse(p)


# ------------------------------------------------------------------ interactive viewer
_SIMS = {}


def _tuned_sim(eid: str, which: str = 'tuned', max_nodes: int = 1500):
    from ..viewer.sim import InteractiveSim
    ws = _ws(eid); best = ws.state().get('best') or {}
    trial = best.get(which)
    if trial:
        r = json.loads(ws.path('runs', trial, 'result.json').read_text()); spec, values = r['spec'], r.get('values', {})
    else:   # no finished run yet: the newest built scene with its default values
        scenes = sorted(ws.path('sim').glob('v_*/spec.json'), key=lambda p: p.stat().st_mtime)
        from ..scene import asset_list
        scenes = [p for p in scenes if asset_list(json.loads(p.read_text()))]
        if not scenes: raise HTTPException(404, 'no scene built yet')
        spec, values = scenes[-1].parent.name[2:], {}
    return InteractiveSim(ws.path('sim', f'v_{spec}'), values, max_nodes=max_nodes), {'spec': spec, 'values': values, 'trial': trial}


@app.websocket('/ws/viewer/{eid}')
async def viewer_ws(ws_: WebSocket, eid: str):
    await ws_.accept()
    q = ws_.query_params
    try:
        sim, meta = await asyncio.to_thread(_tuned_sim, eid, q.get('which', 'tuned'), int(q.get('max_nodes', 1500)))
    except Exception as e:
        import traceback
        await ws_.send_text(json.dumps({'type': 'error', 'error': f'{type(e).__name__}: {e}', 'traceback': traceback.format_exc()})); await ws_.close(); return
    spec = sim.spec
    init = {'type': 'init', 'kind': sim.kind, 'tris': sim.tris.ravel().tolist(), 'n': int(len(sim.rest)),
            'support': spec.get('support'), 'meta': meta, 'dt': sim.dt,
            'cloth': getattr(sim, 'cloth', True), 'joints': sim.joint_specs() if hasattr(sim, 'joint_specs') else [],
            'focus': getattr(sim, 'focus', None), 'extent': getattr(sim, 'extent', None)}
    if getattr(sim, 'colors', None) is not None: init['colors'] = np.round(sim.colors, 3).ravel().tolist()
    await ws_.send_text(json.dumps(init))
    stop = False

    async def physics():
        nonlocal stop
        frame = 0
        while not stop:
            t0 = time.time()
            await asyncio.to_thread(sim.step)
            x = sim.positions().astype(np.float32)
            await ws_.send_bytes(np.r_[np.float32(sim.t), x.ravel()].tobytes())
            frame += 1
            if getattr(sim, 'joints', None) and frame % 12 == 0:   # ~5 Hz: keep the joint sliders in step with the physics
                await ws_.send_text(json.dumps({'type': 'joints', 'values': sim.joint_values()}))
            await asyncio.sleep(max(0.0, sim.dt - (time.time() - t0)))
    task = asyncio.create_task(physics())
    try:
        while True:
            m = json.loads(await ws_.receive_text()); t = m.get('type')
            if t == 'grab': sim.set_grab(int(m['node']), m['target'], float(m.get('radius', 0.02)))
            elif t == 'move': sim.move_grab(m['target'])
            elif t == 'release': sim.release()
            elif t == 'poke': sim.poke(int(m['node']), m['dir'], float(m.get('newtons', 2.0)), float(m.get('seconds', 0.15)))
            elif t == 'pause': sim.paused = bool(m.get('value', True))
            elif t == 'reset': await asyncio.to_thread(sim.reset)
            elif t == 'gust': sim.set_gust(m.get('dir', [0, 0, 1]), float(m.get('newtons', 1.0)), float(m.get('seconds', 0.5)))
            elif t == 'corner':
                n = sim.corner_node(); await ws_.send_text(json.dumps({'type': 'corner', 'node': n}))
            elif t == 'joint' and hasattr(sim, 'set_joint'): sim.set_joint(m['name'], float(m['value']))
            elif t == 'hold' and hasattr(sim, 'toggle_hold'):
                on = sim.toggle_hold(int(m['node'])); await ws_.send_text(json.dumps({'type': 'held', 'node': int(m['node']), 'on': bool(on)}))
            elif t == 'drag_params': sim.drag_k = float(m.get('k', sim.drag_k)); sim.drag_c = float(m.get('c', sim.drag_c))
    except WebSocketDisconnect:
        pass
    finally:
        stop = True; task.cancel()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--host', default='0.0.0.0'); ap.add_argument('--port', type=int, default=8765)
    a = ap.parse_args()
    import uvicorn, socket
    print(f'droid2superdex UI on {socket.gethostname()}:{a.port}  ->  ssh -N -L {a.port}:{socket.gethostname()}:{a.port} <login>  then http://localhost:{a.port}', flush=True)
    uvicorn.run(app, host=a.host, port=a.port, log_level='warning')


if __name__ == '__main__':
    main()
