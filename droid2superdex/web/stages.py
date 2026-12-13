"""Intermediate results per pipeline stage, for the UI's stage panel.

stage_view(ws, stage) -> {'stage', 'status', 'info', 'error', 'items': [...]}, where each item is one of
  {'kind': 'images', 'title', 'images': [{'url', 'caption'}]}
  {'kind': 'kv', 'title', 'rows': [[key, value], ...]}
  {'kind': 'table', 'title', 'columns': [...], 'rows': [[...], ...]}
  {'kind': 'text', 'title', 'text'}
Images that a stage implies but nobody wrote yet (contact sheets, mask overlays) are made here and cached.
"""
import json, numpy as np
from pathlib import Path
from ..workspace import Workspace

CAMS = ('ext1', 'ext2', 'wrist')


def _url(ws: Workspace, p: Path) -> str:
    return f'/api/episode/{ws.eid}/file?path={p.relative_to(ws.dir)}&v={int(p.stat().st_mtime)}'


def _frames(ws, cam):
    d = ws.path('frames', cam)
    return sorted(d.glob('*.png')) if d.exists() else []


def contact_sheet(ws: Workspace, cam: str):
    out = ws.path('renders', f'sheet_{cam}.jpg')
    if not out.exists() and _frames(ws, cam):
        from ..catalog import contact_sheet as cs
        cs(ws.eid, cam)
    return out if out.exists() else None


def mask_sheet(ws: Workspace, cam: str, n=8):
    """Real frames with the SAM 3 masks drawn on them: object cyan, robot magenta, table yellow. Rebuilt when
    masks are newer than the sheet."""
    import cv2
    masks = sorted(ws.path('masks').glob(f'object_{cam}_*.png')) if ws.path('masks').exists() else []
    if not masks: return None
    out = ws.path('renders', f'masks_{cam}.jpg')
    if out.exists() and out.stat().st_mtime >= max(m.stat().st_mtime for m in masks[-3:] + masks[:3]): return out
    idx = [int(m.stem.rsplit('_', 1)[1]) for m in masks]
    pick = [idx[int(k)] for k in np.linspace(0, len(idx) - 1, min(n, len(idx)))]
    tiles = []
    for f in pick:
        img = cv2.imread(str(ws.path('frames', cam, f'{f:04d}.png')))
        if img is None: continue
        over = img.copy()
        for kind, col, alpha in (('table', (0, 220, 255), 0.18), ('robot', (255, 0, 255), 0.35), ('object', (255, 255, 0), 0.45)):
            m = cv2.imread(str(ws.path('masks', f'{kind}_{cam}_{f:04d}.png')), 0)
            if m is None: continue
            m = cv2.resize(m, (img.shape[1], img.shape[0])) > 127
            over[m] = (over[m] * (1 - alpha) + np.array(col) * alpha).astype(np.uint8)
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(over, cs, -1, col, 2)
        t = cv2.resize(over, (480, 270)); cv2.putText(t, f'f{f - 1}', (6, 24), 0, 0.7, (255, 255, 255), 2); tiles.append(t)
    if not tiles: return None
    while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(out), np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)]))
    return out


def mask_stats(ws: Workspace):
    """Per camera: mask files, frames where SAM 3 actually found the object (non-empty mask), mean object area.
    Cached in renders/mask_stats.json until the masks change."""
    import cv2
    md = ws.path('masks')
    if not md.exists(): return []
    out = ws.path('renders', 'mask_stats.json'); newest = max((m.stat().st_mtime for m in md.glob('object_*.png')), default=0)
    if out.exists() and out.stat().st_mtime >= newest: return json.loads(out.read_text())
    rows = []
    for cam in CAMS:
        px = [int((cv2.imread(str(m), 0) > 127).sum()) for m in sorted(md.glob(f'object_{cam}_*.png'))]
        if px: rows.append([cam, len(px), sum(p >= 500 for p in px), int(np.mean([p for p in px if p >= 500])) if any(p >= 500 for p in px) else 0])
    out.write_text(json.dumps(rows)); return rows


def _latest(paths, k):
    return sorted((p for p in paths if p.exists()), key=lambda p: p.stat().st_mtime, reverse=True)[:k]


def stage_view(ws: Workspace, stage: str) -> dict:
    s = ws.state(); st = s['stages'].get(stage, {}); items = []
    if stage == 'fetch':
        rows = [['recorded task', s.get('recorded_task') or '–'], ['instructions', ' | '.join(s.get('instructions') or []) or '–'],
                ['outcome', 'success' if s.get('success') else ('failure' if s.get('success') is False else '–')],
                ['frames', s.get('n_frames', '–')], ['duration', f"{s['duration']:.1f} s" if s.get('duration') else '–'],
                ['files', ', '.join(st.get('files') or []) or '–']]
        items.append({'kind': 'kv', 'title': 'Episode', 'rows': rows})
    elif stage == 'frames':
        imgs = [{'url': _url(ws, p), 'caption': f'{cam}: evenly spaced frames'} for cam in CAMS if (p := contact_sheet(ws, cam))]
        items.append({'kind': 'images', 'title': 'Contact sheets', 'images': imgs})
    elif stage == 'segment':
        imgs = [{'url': _url(ws, p), 'caption': f'{cam}: object cyan, robot magenta, table yellow'} for cam in CAMS if (p := mask_sheet(ws, cam))]
        items.append({'kind': 'images', 'title': 'SAM 3 masks', 'images': imgs})
        items.append({'kind': 'table', 'title': 'Object found per camera', 'columns': ['camera', 'frames', 'object found', 'mean object px'],
                      'rows': mask_stats(ws)})
    elif stage == 'calibrate':
        c = ws.path('calib', 'camera.json')
        if c.exists():
            c = json.loads(c.read_text()); ref = c.get('refined') or {}
            items.append({'kind': 'kv', 'title': 'Camera', 'rows': [['camera', f"{c.get('cam')} ({c.get('serial')})"], ['focal length', f"{c.get('fx', 0):.1f} px"],
                          ['robot silhouette IoU', ', '.join(f'{k} {v:.3f}' for k, v in (c.get('robot_iou') or {}).items())],
                          ['refinement', f"{ref['iou_before']:.3f} → {ref['iou_after']:.3f}" if 'iou_before' in ref else 'not refined']]})
        g = ws.path('calib', 'grasps.json')
        if g.exists():
            items.append({'kind': 'table', 'title': 'Grasp anchors', 'columns': ['grasp', 'close', 'release', 'pad at close (m)', 'lowest fingertip z'],
                          'rows': [[x['grasp'], x['close_frame'], x['release_frame'], ', '.join(f'{v:.3f}' for v in x['pad_at_close']), x['lowest_tip_z']] for x in json.loads(g.read_text())]})
        imgs = [{'url': _url(ws, p), 'caption': 'simulated robot over the real frames'} for p in _latest([ws.path('renders', 'overlay_botonly.jpg')], 1)]
        if imgs: items.append({'kind': 'images', 'title': 'Robot replay', 'images': imgs})
    elif stage == 'build':
        specs = _latest(list(ws.path('params').glob('*.json')) if ws.path('params').exists() else [], 8)
        rows = []
        for p in specs:
            try: sp = json.loads(p.read_text())
            except Exception: continue
            a, sup, m = sp.get('asset', {}), sp.get('support', {}), sp.get('material', {})
            kind = ' + '.join(f"{x['name']} ({x['type']})" for x in sp['assets']) if 'assets' in sp else a.get('type', '–')
            rows.append([sp.get('name', p.stem), kind,
                         f"{sup.get('type', '–')} z {sup.get('z', '–')}" + (f" r {sup['radius']}" if 'radius' in sup else ''), sup.get('mu', '–'),
                         ', '.join(f'{k} {v}' for k, v in m.items()) or '–'])
        items.append({'kind': 'table', 'title': 'Scene specs (latest first)', 'columns': ['spec', 'asset', 'support', 'support μ', 'material'], 'rows': rows})
        # previews of the most recently built scene: joints over their range, close-ups of every connection
        built = _latest([d for d in ws.path('sim').glob('v_*') if (d / 'preview').is_dir()] if ws.path('sim').exists() else [], 1)
        if built:
            imgs = [{'url': _url(ws, f), 'caption': f"{built[0].name[2:]}: {f.stem.replace('_', ' ')}"} for f in sorted((built[0] / 'preview').glob('*.png'))]
            if imgs: items.append({'kind': 'images', 'title': f'Build previews ({built[0].name[2:]})', 'images': imgs})
    elif stage in ('baseline', 'tune'):
        from .. import tune
        res = [r for r in tune.results(ws) if r.get('score') is not None][:8]
        items.append({'kind': 'table', 'title': 'Best trials (ranked)', 'columns': ['run #', 'trial', 'IoU', 'realism penalty', 'objective', 'coverage', 'valid'],
                      'rows': [[f"#{r.get('iteration', '?')}", r['trial'], r['score'], (r.get('realism') or {}).get('penalty', '–'), r.get('objective', '–'), r.get('coverage'),
                                {True: 'pass', False: 'fail', None: '–'}[(r.get('validation') or {}).get('valid')]] for r in res]})
        imgs = [{'url': _url(ws, p), 'caption': p.stem.replace('overlay_', '') + ': sim outline red, SAM object cyan'}
                for p in _latest(list(ws.path('renders').glob('overlay_*.jpg')) if ws.path('renders').exists() else [], 6) if p.stem != 'overlay_botonly']
        if imgs: items.append({'kind': 'images', 'title': 'Latest overlays', 'images': imgs})
    elif stage == 'validate':
        from .. import tune
        rows = [[f"#{r.get('iteration', '?')}", r['trial'], r['validation']['frames_checked'], len(r['validation']['bad_frames']),
                 ', '.join(f'{k} {v}' for k, v in (r['validation'].get('summary') or {}).items() if v) or 'clean']
                for r in tune.results(ws) if r.get('validation')][:12]
        items.append({'kind': 'table', 'title': 'Penetration checks', 'columns': ['run #', 'trial', 'frames', 'bad frames', 'failures'], 'rows': rows})
    elif stage == 'render':
        vids = [[k, Path(v).name] for k, v in (s.get('artifacts') or {}).items() if str(v).endswith('.mp4') and Path(v).exists()]
        items.append({'kind': 'table', 'title': 'Videos (played above; Export video downloads the 2×2)', 'columns': ['video', 'file'], 'rows': vids})
    notes = [n['text'] for n in s.get('notes', []) if stage in n['text'][:60].lower()][-2:]   # notes that lead with this stage
    if notes: items.append({'kind': 'text', 'title': 'Agent notes on this stage', 'text': '\n\n'.join(notes)})
    return {'stage': stage, 'status': st.get('status', 'pending'), 'info': st.get('info') or st.get('note') or '', 'error': st.get('error'), 'items': items}
