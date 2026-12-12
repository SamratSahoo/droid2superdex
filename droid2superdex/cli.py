"""droid2superdex command line: every pipeline stage as a subcommand (also what Slurm jobs and the MCP server call).

  python -m droid2superdex.cli search "fold towel" [--exclude unfold]
  python -m droid2superdex.cli fetch EP
  python -m droid2superdex.cli segment EP --object "yellow towel" [--table "table"] [--where slurm|local]
  python -m droid2superdex.cli botrun EP
  python -m droid2superdex.cli calibrate EP [--refine]
  python -m droid2superdex.cli footprint EP --z Z
  python -m droid2superdex.cli spec EP --file spec.json          (save a scene spec under params/)
  python -m droid2superdex.cli build EP --spec NAME
  python -m droid2superdex.cli trial EP --spec NAME [--values JSON] [--duration S] [--validate] [--keep-rrd]
  python -m droid2superdex.cli submit EP --spec NAME [--values JSON] [--where slurm|local] [--validate] [--keep-rrd]
  python -m droid2superdex.cli sweep EP --spec NAME --axes JSON [--where slurm] [--duration S]
  python -m droid2superdex.cli results EP [--spec NAME]
  python -m droid2superdex.cli render EP --untuned TRIAL --tuned TRIAL
  python -m droid2superdex.cli status EP
"""
import argparse, json, sys
from . import config
from .workspace import Workspace


def _p(x): print(json.dumps(x, indent=1, default=str))


def main(argv=None):
    ap = argparse.ArgumentParser(prog='droid2superdex'); sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('search'); s.add_argument('query'); s.add_argument('--exclude', default=''); s.add_argument('--limit', type=int, default=30); s.add_argument('--lab', default='')
    for c in ('describe', 'fetch', 'botrun', 'status', 'jobs'):
        x = sub.add_parser(c); x.add_argument('episode', nargs='?'); x.add_argument('--episode', dest='ep2')
    x = sub.add_parser('segment'); x.add_argument('episode'); x.add_argument('--object', required=True); x.add_argument('--table', default='table')
    x.add_argument('--cams', default='ext1,ext2,wrist'); x.add_argument('--where', default='slurm')
    x = sub.add_parser('calibrate'); x.add_argument('episode'); x.add_argument('--refine', action='store_true')
    x = sub.add_parser('footprint'); x.add_argument('episode'); x.add_argument('--z', type=float, required=True); x.add_argument('--frame', type=int, default=0)
    x = sub.add_parser('spec'); x.add_argument('episode'); x.add_argument('--file', required=True)
    x = sub.add_parser('build'); x.add_argument('episode'); x.add_argument('--spec', required=True)
    for c in ('trial', 'submit'):
        x = sub.add_parser(c); x.add_argument('episode', nargs='?'); x.add_argument('--episode', dest='ep2'); x.add_argument('--spec', required=True)
        x.add_argument('--values', default='{}'); x.add_argument('--trial', default=None); x.add_argument('--duration', type=float, default=None)
        x.add_argument('--validate', action='store_true'); x.add_argument('--keep-rrd', action='store_true'); x.add_argument('--where', default='slurm')
    x = sub.add_parser('sweep'); x.add_argument('episode'); x.add_argument('--spec', required=True); x.add_argument('--axes', required=True)
    x.add_argument('--where', default='slurm'); x.add_argument('--duration', type=float, default=None)
    x = sub.add_parser('results'); x.add_argument('episode'); x.add_argument('--spec', default=None)
    x = sub.add_parser('validate'); x.add_argument('episode'); x.add_argument('--trial', required=True)
    x = sub.add_parser('render'); x.add_argument('episode'); x.add_argument('--untuned', required=True); x.add_argument('--tuned', required=True)
    x = sub.add_parser('probe'); x.add_argument('episode'); x.add_argument('--trial', required=True); x.add_argument('--values', default=None)
    x.add_argument('--name', default=None); x.add_argument('--which', default='cantilever,stretch,drape,slide,hang')
    x.add_argument('--asset', default=None, help='asset to probe in a multi-asset scene (default: every asset)')
    a = ap.parse_args(argv)
    ep = getattr(a, 'episode', None) or getattr(a, 'ep2', None)

    if a.cmd == 'search':
        from . import catalog; return _p(catalog.search(a.query, a.exclude, a.limit, a.lab))
    if a.cmd == 'describe':
        from . import catalog; return _p(catalog.describe(ep))
    if a.cmd == 'fetch':
        from . import catalog; catalog.fetch(ep); catalog.extract_frames(ep)
        return _p({'state': Workspace(ep).state(), 'sheets': [catalog.contact_sheet(ep, c) for c in ('ext1', 'ext2', 'wrist')]})
    ws = Workspace(ep)
    if a.cmd == 'status':
        return _p(ws.state())
    if a.cmd == 'jobs':
        from . import jobs; return _p(jobs.job_table(ws))
    if a.cmd == 'segment':
        from . import jobs
        cmd = (f'cd {config.PKG.parent} && HF_HOME={config.HF_HOME} {config.SAM_PY} -m droid2superdex.sam_worker {ws.dir} '
               f'--object "{a.object}" --table "{a.table}" --cams {a.cams}')
        ws.update(lambda s: s.update(object_prompt=a.object, table_prompt=a.table))
        return _p(jobs.submit(ws, 'segment', cmd, 'segment', where=a.where, gpu=True, cpus=8, mem='48G', hours=4) if a.where == 'slurm'
                  else jobs.submit(ws, 'segment', cmd, 'segment', where='local'))
    if a.cmd == 'botrun':
        from . import scene, tune
        spec = {'name': 'botonly', 'asset': {'type': 'none'}, 'support': {'type': 'none'}, 'dt': 0.002}
        tune.save_spec(ws, spec); r = tune.run_trial(ws, 'botonly', trial='botonly', keep_rrd=False)
        ws.update(lambda s: s.update(botrun=r.get('run'))); return _p(r)
    if a.cmd == 'calibrate':
        from . import calibrate as cal
        bot = ws.state()['botrun']; c = cal.choose_camera(ws, bot)
        if a.refine: c = cal.refine_camera(ws, bot)
        g = cal.grasp_anchors(ws, bot); ws.stage('calibrate', 'done', camera=c, grasps=g); return _p({'camera': c, 'grasps': g})
    if a.cmd == 'footprint':
        from . import calibrate as cal
        pts = cal.backproject(ws, 'object', a.frame, a.z); r = cal.fit_rectangle(pts)
        return _p({'n_px': len(pts), 'rectangle': r, 'extent_x': [float(pts[:, 0].min()), float(pts[:, 0].max())], 'extent_y': [float(pts[:, 1].min()), float(pts[:, 1].max())]})
    if a.cmd == 'spec':
        from . import tune; spec = json.load(open(a.file)); return _p(str(tune.save_spec(ws, spec)))
    if a.cmd == 'build':
        from . import scene, tune; spec = json.loads(tune.spec_path(ws, a.spec).read_text()); out = scene.build(ws, spec)
        return _p({'scene': str(out), 'tunables': json.loads((out / 'tunables.json').read_text()), 'info': json.loads((out / 'obj/info.json').read_text())})
    if a.cmd == 'trial':
        from . import tune
        return _p(tune.run_trial(ws, a.spec, json.loads(a.values), a.trial, a.duration, a.validate, a.keep_rrd))
    if a.cmd == 'submit':
        from . import tune
        return _p(tune.submit_trial(ws, a.spec, json.loads(a.values), a.where, a.duration, a.validate, a.keep_rrd))
    if a.cmd == 'sweep':
        from . import tune
        recs = [tune.submit_trial(ws, a.spec, v, a.where, a.duration) for v in tune.grid(None, json.loads(a.axes))]
        return _p([r['name'] for r in recs])
    if a.cmd == 'results':
        from . import tune; return _p(tune.results(ws, a.spec))
    if a.cmd == 'validate':
        from . import penetration
        r = json.loads(ws.path('runs', a.trial, 'result.json').read_text())
        v = penetration.check(ws, r['run'], ws.path('sim', f'v_{r["spec"]}'))
        r['validation'] = {k: v[k] for k in ('frames_checked', 'bad_frames', 'valid', 'summary')}
        ws.path('runs', a.trial, 'result.json').write_text(json.dumps(r, indent=1)); return _p(r['validation'])
    if a.cmd == 'probe':
        from . import probes
        r = json.loads(ws.path('runs', a.trial, 'result.json').read_text()); vals = json.loads(a.values) if a.values else r.get('values', {})
        from . import probes_any as PA
        simdir = ws.path('sim', f'v_{r["spec"]}'); spec = json.loads((simdir / 'spec.json').read_text())
        todo = [(x, k) for x, k in PA.scene_assets(spec) if a.asset in (None, x)]
        if not todo: return _p({'error': f'no asset {a.asset!r} in this scene'})
        base = a.name or a.trial; ws.path('probes').mkdir(exist_ok=True); done = []
        for asset, kind in todo:   # one result file per asset; names keep the old form for a single asset
            name = base if len(PA.scene_assets(spec)) == 1 else f'{base}__{asset}'
            if kind == 'cloth':
                out = probes.run_all(simdir, vals, which=tuple(a.which.split(',')), asset=None if asset == 'obj' else asset)
                for k in ('hang', 'drape'):
                    if k in out and 'nodes' in out[k]:
                        probes.render_png(out[k]['nodes'], out[k]['tris'], ws.path('probes', f'{name}_{k}.png'), 'side' if k == 'hang' else 'iso')
                        out[k] = {kk: vv for kk, vv in out[k].items() if kk not in ('nodes', 'tris')}
            else:
                out = PA.run_asset(simdir, asset, vals)
            out['asset'] = asset; ws.path('probes', f'{name}.json').write_text(json.dumps(out, default=float, indent=1))
            done.append({'name': name, 'asset': asset, 'penalty': out.get('penalty'), 'summary': out['summary'], 'seconds': out['seconds']})
        return _p(done[0] if len(done) == 1 else done)
    if a.cmd == 'render':
        from . import render
        u = json.loads(ws.path('runs', a.untuned, 'result.json').read_text()); t = json.loads(ws.path('runs', a.tuned, 'result.json').read_text())
        v = render.all_videos(ws, u, t); ws.update(lambda s: s.update(best={'untuned': a.untuned, 'tuned': a.tuned, 'tuned_score': t.get('score'),
                                                                           'untuned_score': u.get('score'), 'tuned_phases': t.get('phases'), 'untuned_phases': u.get('phases')}))
        ws.stage('render', 'done'); return _p(v)


if __name__ == '__main__':
    main()
