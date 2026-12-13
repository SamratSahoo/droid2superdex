"""Run the SuperDex asset tuner on a scene spec and sweep its tunables.

A "trial" = one superdex_asset_tuner run of a built scene with some prefabOverrides values, scored with the
occlusion-aware SAM IoU (score.py) and optionally checked for penetration. Trials run as Slurm jobs (CPU nodes,
never iliad-hgx-1) or locally; each writes <episode>/runs/<trial>/result.json.
"""
import json, itertools, shutil, subprocess, time, math, random
from pathlib import Path
import numpy as np
from . import config, jobs, scene as scene_mod
from .workspace import Workspace


def spec_path(ws: Workspace, name: str) -> Path:
    return ws.path('params', f'{name}.json')


def save_spec(ws: Workspace, spec: dict) -> Path:
    p = spec_path(ws, spec['name']); p.write_text(json.dumps(spec, indent=1)); return p


def trial_name(spec_name: str, values: dict = None) -> str:
    """'<spec>__<key><value>_...'. Long names end in a short hash of the full values instead of being cut off, so
    two different material sets never share a name (an older cut-off name could)."""
    body = '_'.join(f'{k}{v}' for k, v in sorted((values or {}).items()))
    if len(body) > 120:
        import hashlib
        body = body[:110] + '_h' + hashlib.sha1(body.encode()).hexdigest()[:8]
    return f'{spec_name}__' + body


def run_trial(ws: Workspace, spec_name: str, values: dict = None, trial: str = None, duration: float = None,
              validate=False, keep_rrd=False, stride=6) -> dict:
    """Build (if needed) + run + score one trial in this process. Returns the result dict."""
    from . import score, penetration
    spec = json.loads(spec_path(ws, spec_name).read_text())
    simdir = ws.path('sim', f'v_{spec_name}')
    if not (simdir / 'replay.superdex_tuner').exists():
        scene_mod.build(ws, spec)
    tun = json.loads((simdir / 'tunables.json').read_text()); sets = []
    fmt = lambda t, v: json.dumps([float(v)] * 2) if t.get('vec2') else v        # e.g. a rod's two flexural stiffnesses
    for k, v in (values or {}).items():
        if k not in tun: raise ValueError(f'unknown tunable {k!r}; one of {sorted(tun)}')
        sets += ['--set', f'prefabOverrides[{tun[k]["index"]}].value={fmt(tun[k], v)}']
        for k2, t2 in tun.items():   # tunables that follow this one (e.g. cable twist = ratio x bend)
            if t2.get('follows') == k and k2 not in (values or {}):
                sets += ['--set', f'prefabOverrides[{t2["index"]}].value={fmt(t2, float(v) * t2["ratio"])}']
        beta = k[:-len('bend')] + 'bend_beta' if k.endswith('bend') else None   # 'bend' or '<asset>.bend' (multi-asset)
        if beta and beta in tun:
            sets += ['--set', f'prefabOverrides[{tun[beta]["index"]}].value={float(v) * tun[beta]["ratio"]}']
    if duration: sets += ['--set', f'run.duration={duration}']
    trial = trial or trial_name(spec_name, values)
    tdir = ws.path('runs', trial)
    if tdir.exists(): shutil.rmtree(tdir)
    t0 = time.time()
    out = subprocess.run([str(config.TUNER), 'run', str(simdir / 'replay.superdex_tuner'), *sets, '--out', str(ws.path('runs', '_raw')), '--tag', trial],
                         capture_output=True, text=True)
    try:
        js = json.loads(out.stdout[out.stdout.find('{'):])
    except Exception:
        res = {'trial': trial, 'status': 'error', 'stderr': out.stderr[-2000:]}
        tdir.mkdir(parents=True, exist_ok=True); (tdir / 'result.json').write_text(json.dumps(res, indent=1)); return res
    raw = Path(js['runDir']); raw.rename(tdir)
    res = {'trial': trial, 'spec': spec_name, 'values': values or {}, 'status': js['status'], 'started': round(t0, 1), 'sim_wall_s': round(time.time() - t0), 'run': str(tdir), 'duration': duration}
    if js['status'] == 'ok' and scene_mod.asset_list(spec):
        frames = list(range(0, ws.n_frames(), stride))
        if duration: frames = [f for f in frames if ws.episode()['t'][f] + config.REPLAY_OFFSET_S < duration - 0.05]
        m, per = score.score(ws, tdir, simdir, frames=frames)
        res.update(score=round(m, 4), per_frame={int(k): round(v, 4) for k, v in per.items()}, phases=score.phases(ws, per))
        if validate and score.is_deformable(simdir):
            v = penetration.check(ws, tdir, simdir, frames=[f for f in range(ws.n_frames()) if not duration or ws.episode()['t'][f] + config.REPLAY_OFFSET_S < duration - 0.05])
            res['validation'] = {k: v[k] for k in ('frames_checked', 'bad_frames', 'valid', 'summary')}
        if not keep_rrd and not validate:
            (tdir / 'sim.rrd').unlink(missing_ok=True)
    (tdir / 'result.json').write_text(json.dumps(res, indent=1))
    return res


def submit_trial(ws: Workspace, spec_name: str, values: dict = None, where='slurm', duration=None, validate=False, keep_rrd=False, cpus=8) -> dict:
    trial = trial_name(spec_name, values)
    for rec in reversed(ws.state().get('jobs', [])):   # same trial already queued or running: reuse it (two runs would race on runs/<trial>)
        if rec.get('name') == trial and jobs.status(rec) in ('pending', 'running', 'configuring'):
            return dict(rec, note='already running; not resubmitted')
    vals = json.dumps(values or {}).replace("'", '')
    cmd = (f'cd {config.PKG.parent} && {config.PY} -m droid2superdex.cli trial --episode {ws.eid} --spec {spec_name} '
           f"--values '{vals}' --trial {trial}" + (f' --duration {duration}' if duration else '') + (' --validate' if validate else '') + (' --keep-rrd' if keep_rrd else ''))
    # CPU node: scoring renders with OSMesa there (package __init__ picks it when no GPU can be opened), so trials do
    # not hold GPU quota; full-episode recordings need ~16 GB+ to read
    return jobs.submit(ws, 'trial', cmd, trial, where=where, cpus=cpus, **({'mem': '96G'} if where == 'slurm' else {}))


def grid(tunables: dict, axes: dict) -> list:
    """axes: {name: [values]} -> list of value dicts (cartesian product)."""
    keys = list(axes); return [dict(zip(keys, combo)) for combo in itertools.product(*[axes[k] for k in keys])]


def around(tun: dict, names: list, best: dict = None, factor=3.0) -> dict:
    """3-point axes around the current values: x/f, x, x*f (log params) or x -/+ 25 % of the range (linear)."""
    axes = {}
    for k in names:
        t = tun[k]; x = (best or {}).get(k, t['value'])
        if t.get('log'):
            axes[k] = sorted({_clip(x / factor, t), _clip(x, t), _clip(x * factor, t)})
        else:
            d = 0.25 * (t['hi'] - t['lo']); axes[k] = sorted({_clip(x - d, t), _clip(x, t), _clip(x + d, t)})
    return axes


def _clip(x, t):
    return float(f'{min(max(x, t["lo"]), t["hi"]):.4g}')


def realism(ws: Workspace, r: dict):
    """Realism for a trial's assets as built with its values: the mean probe penalty over the assets that have
    reference ranges (cloth: textile bench; others: probes_any). None until every such asset has been probed.
    A single cloth asset gives exactly its own penalty, as before."""
    from . import probes, probes_any as PA
    simdir = ws.path('sim', f'v_{r.get("spec")}')
    if not (simdir / 'spec.json').exists(): return None
    spec = json.loads((simdir / 'spec.json').read_text()); found = []
    for asset, kind in PA.scene_assets(spec):
        try: key = PA.key_for(simdir, asset, kind, r.get('values'))
        except Exception: return None
        name, p = probes.cached(ws.path('probes'), key)
        if not p: return None
        found.append((asset, name, p))
    banded = [(a, n, p) for a, n, p in found if any(x.get('lo') is not None for x in p['summary'])]
    if not banded: return None
    pen = round(sum(p.get('penalty', probes.penalty(p['summary'])) for _, _, p in banded) / len(banded), 3)
    rows = [x for _, _, p in banded for x in p['summary'] if x.get('lo') is not None]
    return {'probe': banded[0][1] if len(banded) == 1 else ', '.join(n for _, n, _ in banded), 'penalty': pen,
            'in_band': sum(bool(x['ok']) for x in rows), 'n': len(rows), 'assets': [a for a, _, _ in banded]}


def results(ws: Workspace, spec_name: str = None) -> list:
    """Scored trials, best first. Ranking: whole-episode runs before partial ones (a short run skips the hard part);
    penetration-free (or not yet validated) before invalid; probed before unprobed; then
    objective = IoU - REALISM_WEIGHT * probe penalty (IoU alone when unprobed)."""
    from . import probes
    out = []
    for f in sorted(ws.path('runs').glob('*/result.json')):
        r = json.loads(f.read_text())
        if not r.get('started'):   # older results: the tuner writes tuner.resolved.json when the trial starts
            st = [p.stat().st_mtime for p in (f.parent / 'tuner.resolved.json', f.parent / 'summary.json', f) if p.exists()]
            r['started'] = round(min(st), 1)
        out.append(r)
    # iteration: the order trials were started in, over all of the episode's trials (1 = first)
    for i, r in enumerate(sorted(out, key=lambda r: r['started']), 1):
        r['iteration'] = i; r['n_trials'] = len(out)
    rows, out = out, []
    for r in rows:
        if spec_name and r.get('spec') != spec_name: continue
        pf = r.pop('per_frame', None) or {}
        r['coverage'] = round((max(map(int, pf)) + 1) / ws.n_frames(), 2) if pf else 0.0   # share of the episode simulated
        if r.get('score') is not None:
            r['realism'] = realism(ws, r)
            r['objective'] = round(r['score'] - probes.REALISM_WEIGHT * r['realism']['penalty'], 4) if r['realism'] else None
        out.append(r)
    def rank(r):
        v = (r.get('validation') or {}).get('valid')
        return (r['coverage'] < 0.9, v is False, r.get('realism') is None, -(r['objective'] if r.get('objective') is not None else r.get('score') or -1))
    return sorted(out, key=rank)
