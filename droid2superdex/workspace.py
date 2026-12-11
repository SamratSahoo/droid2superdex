"""Per-episode workspace: a directory plus a state.json that records every stage's status, outputs and
notes, so the pipeline (and the agent driving it) can resume, inspect and report at any point.

Layout of <ROOT>/episodes/<episode_id>/:
  raw/        trajectory.h5, metadata.json, <serial>.mp4
  frames/     ext1/ ext2/ wrist/ PNGs (1-based names, as the masks)
  masks/      SAM 3 masks: <kind>_<cam>_<frame>.png  (kind: object, robot, table)
  calib/      camera choice, table fit, object placement
  sim/        generated SuperDex scenes, one dir per parameter set (v_<name>/)
  runs/       superdex_asset_tuner run dirs
  renders/    videos and stills
  state.json
"""
import json, time, fcntl, os
from pathlib import Path
from . import config

STAGES = ['fetch', 'frames', 'segment', 'calibrate', 'build', 'baseline', 'tune', 'validate', 'render']


class Workspace:
    def __init__(self, eid: str, create: bool = True):
        """create=False opens an existing workspace only (raises FileNotFoundError): use it on read paths, so
        looking at a deleted episode cannot bring it back."""
        self.eid = eid
        self.dir = config.episode_dir(eid)
        if not create and not (self.dir / 'state.json').exists():
            raise FileNotFoundError(f'no workspace for {eid}')
        for d in ('raw', 'frames', 'masks', 'calib', 'sim', 'runs', 'renders', 'params', 'logs'):
            (self.dir / d).mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / 'state.json'
        if not self.state_path.exists():
            self._write({'episode': eid, 'created': time.time(), 'stages': {s: {'status': 'pending'} for s in STAGES},
                         'notes': [], 'artifacts': {}, 'best': None})

    # -- state --------------------------------------------------------------------------------------------
    def _write(self, s):
        tmp = self.state_path.with_suffix('.tmp'); tmp.write_text(json.dumps(s, indent=1)); os.replace(tmp, self.state_path)

    def state(self) -> dict:
        return json.loads(self.state_path.read_text())

    def update(self, fn):
        """Atomic read-modify-write of state.json (fn mutates the dict)."""
        lock = open(self.dir / '.state.lock', 'w'); fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            s = self.state(); fn(s); self._write(s); return s
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN); lock.close()

    def stage(self, name, status, **info):
        def f(s):
            st = s['stages'].setdefault(name, {}); st.update(info); st['status'] = status; st['t'] = time.time()
        return self.update(f)

    def note(self, text):
        return self.update(lambda s: s['notes'].append({'t': time.time(), 'text': text}))

    def artifact(self, key, path):
        return self.update(lambda s: s['artifacts'].__setitem__(key, str(path)))

    # -- convenience --------------------------------------------------------------------------------------
    def path(self, *p) -> Path:
        return self.dir.joinpath(*p)

    def episode(self) -> dict:
        return json.loads(self.path('episode.json').read_text())

    def meta(self) -> dict:
        return json.loads(self.path('raw', 'metadata.json').read_text())

    def cams(self) -> dict:
        """{'ext1': serial, 'ext2': serial, 'wrist': serial} from the DROID metadata."""
        m = self.meta()
        return {'ext1': m['ext1_cam_serial'], 'ext2': m['ext2_cam_serial'], 'wrist': m['wrist_cam_serial']}

    def n_frames(self) -> int:
        return len(self.episode()['t'])


def list_workspaces():
    out = []
    for d in sorted(config.EPISODES.glob('*/state.json')):
        try:
            s = json.loads(d.read_text()); out.append(s)
        except Exception:
            pass
    return out
