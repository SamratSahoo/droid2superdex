"""DROID episode catalog: search the language annotations, resolve raw folders on the public GCS bucket,
download an episode and extract the replay signals + frames.

Episode ids are DROID's annotation keys, e.g. 'REAL+4f8ca688+2023-07-11-14h-32m-01s'.
"""
import json, re, datetime, subprocess, urllib.request, urllib.parse
from pathlib import Path
import numpy as np
from . import config
from .workspace import Workspace

ANN = config.CACHE / 'aggregated-annotations-030724.json'
RAW_INDEX = config.CACHE / 'raw_index_1.0.1.json'
_raw_index = None


def raw_index(refresh=False) -> dict:
    """{episode id: GCS folder} for every episode in the raw release, from its metadata_<id>.json file.

    DROID's language annotations also cover episodes whose raw data (full-resolution MP4s + trajectory.h5) was
    never published, so an annotated id is not necessarily fetchable. Built once (about a minute) and cached."""
    global _raw_index
    if _raw_index is not None and not refresh: return _raw_index
    if RAW_INDEX.exists() and not refresh:
        _raw_index = json.loads(RAW_INDEX.read_text()); return _raw_index
    out, tok = {}, None
    while True:
        u = (f'{config.GCS}/storage/v1/b/gresearch/o?prefix=' + urllib.parse.quote(config.DROID_PREFIX + '/')
             + '&matchGlob=' + urllib.parse.quote('**/metadata_*.json') + '&fields=items(name),nextPageToken&maxResults=5000'
             + (f'&pageToken={urllib.parse.quote(tok)}' if tok else ''))
        d = json.load(urllib.request.urlopen(u, timeout=120))
        for i in d.get('items', []):
            n = i['name']; out[n.rsplit('/metadata_', 1)[1][:-len('.json')]] = n.rsplit('/', 1)[0] + '/'
        tok = d.get('nextPageToken')
        if not tok: break
    RAW_INDEX.parent.mkdir(parents=True, exist_ok=True); RAW_INDEX.write_text(json.dumps(out)); _raw_index = out
    return out


def annotations() -> dict:
    if not ANN.exists():
        ANN.parent.mkdir(parents=True, exist_ok=True); urllib.request.urlretrieve(config.ANNOTATIONS_URL, ANN)
    return json.loads(ANN.read_text())


def search(query: str, exclude: str = '', limit: int = 50, lab: str = '', fetchable_only: bool = True) -> list:
    """Episodes whose instructions match every word/regex in `query` (case-insensitive) and none in `exclude`.
    By default only episodes whose raw data is published (see raw_index); the rest cannot be fetched."""
    a = annotations(); words = [w for w in query.split() if w]; ex = [w for w in exclude.split() if w]
    idx = raw_index() if fetchable_only else None
    out = []
    for k, v in a.items():
        if lab and not k.startswith(lab + '+'): continue
        if idx is not None and k not in idx: continue
        txt = ' | '.join(str(x).strip() for x in v.values())
        if all(re.search(w, txt, re.I) for w in words) and not any(re.search(w, txt, re.I) for w in ex):
            out.append({'episode': k, 'instructions': [str(x).strip() for x in v.values()]})
            if len(out) >= limit: break
    return out


def raw_prefix(eid: str):
    """GCS prefix of the raw episode folder (success, else failure) or None."""
    pre = raw_index().get(eid)   # exact folder from the release's own metadata files
    if pre:
        items = _list(pre)
        if items: return pre, items
    lab, _, ts = eid.split('+'); d = datetime.datetime.strptime(ts, '%Y-%m-%d-%Hh-%Mm-%Ss')
    folder = d.ctime().replace(' ', '_')   # DROID folders are ctime() with spaces -> '_': days 1-9 are space-padded ('Thu_Jun__8_...')
    for s in ('success', 'failure'):
        pre = f'{config.DROID_PREFIX}/{lab}/{s}/{d:%Y-%m-%d}/{folder}/'
        items = _list(pre)
        if items: return pre, items
    return None, []


def _list(prefix):
    u = f'{config.GCS}/storage/v1/b/gresearch/o?prefix=' + urllib.parse.quote(prefix)
    return json.load(urllib.request.urlopen(u, timeout=60)).get('items', [])


def describe(eid: str) -> dict:
    pre, items = raw_prefix(eid)
    files = {i['name'][len(pre):]: int(i['size']) for i in items} if pre else {}
    return {'episode': eid, 'prefix': pre, 'instructions': list(annotations().get(eid, {}).values()), 'files': files,
            'recorded_task': recorded_task(pre, items)}


def recorded_task(pre, items):
    """The task the operator typed when recording (metadata 'current_task'). DROID's language annotations are a
    separate, later file and are occasionally attached to the wrong episode, so compare the two before a run."""
    meta = next((i['name'] for i in items if '/metadata_' in i['name'] and i['name'].endswith('.json')), None) if pre else None
    if not meta: return None
    try:
        with urllib.request.urlopen(f'{config.GCS}/gresearch/' + urllib.parse.quote(meta), timeout=60) as r:
            return json.load(r).get('current_task')
    except Exception:
        return None


PREVIEW_CAMS = ('ext1', 'ext2', 'wrist')


def preview(eid: str, n: int = 8) -> dict:
    """Look at an episode before adding it: facts plus one frame strip per camera, read straight from the bucket
    (each MP4 is a few MB) and cached under CACHE/previews/. Does not create a workspace."""
    import cv2, tempfile
    from concurrent.futures import ThreadPoolExecutor
    pre, items = raw_prefix(eid)
    if not pre: raise FileNotFoundError(f'{eid} is not in the DROID raw release')
    out = config.CACHE / 'previews' / eid.replace('+', '_'); out.mkdir(parents=True, exist_ok=True)
    mf = out / 'metadata.json'
    if not mf.exists():
        name = next(i['name'] for i in items if '/metadata_' in i['name'] and i['name'].endswith('.json'))
        urllib.request.urlretrieve(f'{config.GCS}/gresearch/' + urllib.parse.quote(name), mf)
    meta = json.loads(mf.read_text())

    def sheet(cam):
        dst = out / f'{cam}.jpg'
        if dst.exists(): return cam, dst
        mp4 = pre + f'recordings/MP4/{meta[f"{cam}_cam_serial"]}.mp4'
        with tempfile.NamedTemporaryFile(suffix='.mp4') as tmp:
            urllib.request.urlretrieve(f'{config.GCS}/gresearch/' + urllib.parse.quote(mp4), tmp.name)
            cap = cv2.VideoCapture(tmp.name); total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); tiles = []
            for i in np.linspace(0, max(total - 1, 0), n).astype(int):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, im = cap.read()
                if not ok: continue
                im = cv2.resize(im, (320, 180)); cv2.putText(im, str(i), (6, 20), 0, 0.6, (255, 255, 255), 2); tiles.append(im)
            cap.release()
        if not tiles: return cam, None
        while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(dst), np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
        return cam, dst

    with ThreadPoolExecutor(3) as ex:
        sheets = dict(ex.map(sheet, PREVIEW_CAMS))
    return {'episode': eid, 'instructions': list(annotations().get(eid, {}).values()), 'recorded_task': meta.get('current_task'),
            'success': '/success/' in pre, 'frames': meta.get('trajectory_length'), 'building': meta.get('building'),
            'sheets': {c: str(p) for c, p in sheets.items() if p}}


def fetch(eid: str) -> dict:
    """Download trajectory.h5, metadata and the three mono MP4s into the workspace; write episode.json."""
    ws = Workspace(eid); ws.stage('fetch', 'running')
    pre, items = raw_prefix(eid)
    if not pre:
        why = (f'{eid} has a language annotation but is not in the DROID raw release ({config.DROID_PREFIX}): its full-resolution '
               'videos and trajectory were never published, so it cannot be fetched. Pick another episode (search only lists fetchable ones).')
        ws.stage('fetch', 'failed', error=why); raise FileNotFoundError(why)
    want = [i['name'] for i in items if i['name'].endswith('trajectory.h5') or ('/metadata_' in i['name'] and i['name'].endswith('.json'))
            or ('/MP4/' in i['name'] and i['name'].endswith('.mp4') and 'stereo' not in i['name'])]
    for n in want:
        rel = n[len(pre):]; dst = ws.path('raw', 'metadata.json' if '/metadata_' in '/' + rel else Path(rel).name)
        if not dst.exists():
            urllib.request.urlretrieve(f'{config.GCS}/gresearch/' + urllib.parse.quote(n), dst)
    ep = extract_signals(ws.path('raw', 'trajectory.h5'))
    ws.path('episode.json').write_text(json.dumps(ep))
    ann = annotations().get(eid, {})
    task = json.loads(ws.path('raw', 'metadata.json').read_text()).get('current_task') if ws.path('raw', 'metadata.json').exists() else None
    ws.update(lambda s: s.update(instructions=[str(x).strip() for x in ann.values()], recorded_task=task, success='/success/' in pre,
                                 n_frames=len(ep['t']), duration=ep['t'][-1], cams=ws.cams()))
    ws.stage('fetch', 'done', files=sorted(p.name for p in ws.path('raw').iterdir()))
    return ws.state()


def extract_signals(h5path) -> dict:
    import h5py
    f = h5py.File(h5path)
    o = f['observation/robot_state']
    ts = f['observation/timestamp/robot_state/robot_timestamp_seconds'][:] + 1e-9 * f['observation/timestamp/robot_state/robot_timestamp_nanos'][:]
    cam = {k: f['observation/camera_extrinsics'][k][:].tolist() for k in f['observation/camera_extrinsics']}
    return dict(q=o['joint_positions'][:].tolist(), g=o['gripper_position'][:].tolist(), t=(ts - ts[0]).tolist(),
                cartesian=o['cartesian_position'][:].tolist(), cam_extrinsics=cam)


def extract_frames(eid: str) -> dict:
    """PNG frames for ext1 / ext2 / wrist (named 0001.png ...)."""
    ws = Workspace(eid); ws.stage('frames', 'running'); counts = {}
    for name, serial in ws.cams().items():
        out = ws.path('frames', name); out.mkdir(exist_ok=True)
        if not any(out.iterdir()):
            subprocess.check_call(['ffmpeg', '-loglevel', 'error', '-y', '-i', str(ws.path('raw', f'{serial}.mp4')), str(out / '%04d.png')])
        counts[name] = len(list(out.glob('*.png')))
    ws.stage('frames', 'done', counts=counts)
    return counts


def contact_sheet(eid: str, cam='ext2', n=8, out=None) -> str:
    """Grid of n evenly spaced frames (for the agent / UI to look at)."""
    import cv2
    ws = Workspace(eid); fr = sorted(ws.path('frames', cam).glob('*.png'))
    idx = np.linspace(0, len(fr) - 1, n).astype(int); tiles = []
    for i in idx:
        im = cv2.resize(cv2.imread(str(fr[i])), (480, 270)); cv2.putText(im, str(i), (6, 24), 0, 0.8, (0, 0, 255), 2); tiles.append(im)
    while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
    img = np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)])
    out = out or ws.path('renders', f'sheet_{cam}.jpg'); cv2.imwrite(str(out), img); return str(out)
