"""Realism probes for any asset: defaults per category plus object-specific probes from the asset spec.

Cloth keeps its textile bench tests (probes.py). Every other asset is measured here, in a live superdex.physics
scene built from the asset as it is in the trial (its built prefab with the trial's values), on its own (plus the
asset it is plugged into, for pull-out). A probe is a dict:

  {"kind": "...", "label": "...", "band": [lo, hi] | null, "assumed": true, ...kind parameters}

Kinds
  mass            total mass from the built geometry (kg)                       (asset)
  mass_per_length cable mass per metre (kg/m)                                    (cable)
  bending_length  cable bending length c = (EI / (w g))^(1/3) (cm): the overhang at which a cantilever tip line
                  reaches 41.5 deg is 2c (ASTM D1388, as for cloth), computed exactly from the material
  slide           tilt-to-slide friction on the support: gravity is tilted until the asset slips (tan of the angle)
  joint_hold      drift of a movable joint set to mid-range, base held, gravity on, after 1 s (deg or mm)
  joint_torque    torque (N m) or force (N) needed to start moving a joint, ramped on the moving part, base held
  pull_out        force (N) to pull a connector out of the port it is inserted in, host held
Defaults come from the asset type and its `category`; an asset's "probes" list adds probes or overrides a default
with the same kind (and joint). Bands from DEFAULT_BANDS are assumed priors for the category, not measurements.
"""
import hashlib, json, math, time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R

G = 9.81
# Assumed ranges (priors) by category and quantity. None = report the value, no penalty.
DEFAULT_BANDS = {
    'cable': {'mass_per_length': (0.008, 0.045), 'bending_length': (3.0, 15.0), 'slide': (0.25, 0.8)},
    'wall_charger': {'mass': (0.02, 0.15), 'slide': (0.2, 0.8)},
    'usb_plug': {'mass': (0.003, 0.02), 'pull_out': (10.0, 30.0)},      # USB-A: 10 N min / 30 N max withdrawal
    'phone_connector': {'mass': (0.0005, 0.01), 'pull_out': (5.0, 25.0)},
    'rigid': {'slide': (0.2, 0.9)},
    'object': {'slide': (0.2, 0.9)},
    'joint': {'joint_hold': (0.0, 2.0)},
}
LABELS = {'mass': 'Mass (kg)', 'mass_per_length': 'Mass per length (kg/m)', 'bending_length': 'Bending length (cm)',
          'slide': 'Tilt-to-slide friction', 'joint_hold': 'Joint drift when left alone', 'joint_torque': 'Force to move joint',
          'pull_out': 'Force to unplug (N)'}


def _band(cat, kind, typ=None):
    """The category's prior for a quantity, else the generic one for the asset type ('object' / 'rigid')."""
    b = (DEFAULT_BANDS.get(cat) or {}).get(kind)
    if b is None and typ: b = (DEFAULT_BANDS.get({'object': 'object', 'rigid_box': 'rigid'}.get(typ, '')) or {}).get(kind)
    return b


def default_probes(asset: dict, info: dict) -> list:
    """Probes for one asset of a multi-asset (or single-asset) spec: category defaults + its own 'probes'."""
    t = asset['type']; cat = asset.get('category') or ('cable' if t == 'cable' else 'rigid' if t == 'rigid_box' else 'object')
    out = []
    def add(kind, **kw):
        out.append(dict({'kind': kind, 'label': LABELS[kind], 'band': _band(cat, kind, t), 'assumed': True}, **kw))
    if t == 'cable':
        add('mass_per_length'); add('bending_length'); add('slide')
    elif t == 'rigid_box':
        add('mass'); add('slide')
    elif t == 'object':
        add('mass'); add('slide')
        for jn, j in (info.get('joints') or {}).items():
            add('joint_hold', joint=jn, label=f'{jn}: drift when left alone ({"deg" if j["type"] == "revolute" else "mm"})', band=_band('joint', 'joint_hold'))
            add('joint_torque', joint=jn, label=f'{jn}: {"torque (N m)" if j["type"] == "revolute" else "force (N)"} to start moving')
        if (asset.get('pose') or {}).get('insert') or asset.get('mate'):
            if (asset.get('pose') or {}).get('insert'): add('pull_out')
    for p in asset.get('probes', []):   # object-specific: add, or replace a default of the same kind (and joint)
        p = dict({'label': LABELS.get(p['kind'], p['kind']), 'assumed': False}, **p)
        out = [q for q in out if not (q['kind'] == p['kind'] and q.get('joint') == p.get('joint'))] + [p]
    return out


# ------------------------------------------------------------------------------------------------ physics scene
def _scene(sup):
    import superdex.physics as sdp
    from .viewer.sim import _init
    from .scene import tet_box
    _init(); sc = sdp.create_scene('probe'); sc.set_gravity([0, 0, -G])
    sp = sc.get_solver_params(); sp.linear_solver.verbosity = sdp.VerbosityLevel.ERROR; sp.non_linear_solver.verbosity = sdp.VerbosityLevel.ERROR
    sc.set_solver_params(sp)
    import tempfile
    f = Path(tempfile.mkdtemp()) / 'floor.mochi.json'; json.dump(tet_box([-1, -1, -0.04], [1, 1, 0], 0.1), open(f, 'w'))
    c = sdp.ContactParams(); c.coulomb_friction_coefficient = float(sup.get('mu', 1.25))
    sc.create_rigid_actor(name='floor', shape=sdp.load_shape_from_file(str(f)), is_static=True, collider_type=sdp.ColliderType.SDF, contact=c,
                          world_from_local=sdp.TransformRT(rotation=[0, 0, 0, 1], translation=list(sup.get('center', [0.6, 0])) + [sup.get('z', 0.0)]))
    return sdp, sc


def _subset(pre, names):
    """The merged prefab restricted to some assets (their actors, and constraints among them)."""
    keep = lambda n: n.split('/')[0] in names
    act = {k: [a for a in v if keep(a['name'])] for k, v in pre.get('actors', {}).items()}
    from .scene import ACTOR_FIELDS
    con = {k: [c for c in v if all(keep(c[f]) for f in ACTOR_FIELDS if f in c)] for k, v in (pre.get('constraints') or {}).items()}
    out = {'actors': {k: v for k, v in act.items() if v}}
    con = {k: v for k, v in con.items() if v}
    if con: out['constraints'] = con
    return out


class _Bench:
    """One or more assets of a built scene loaded alone on a flat support, with holds and part lookups."""
    def __init__(self, simdir: Path, names, values):
        from .viewer.sim import _set_path
        simdir = Path(simdir); spec = json.loads((simdir / 'spec.json').read_text())
        pre = json.loads((simdir / 'obj/obj.mochi_prefab').read_text()); tun = json.loads((simdir / 'tunables.json').read_text())
        for k, v in (values or {}).items():
            if k in tun: _set_path(pre, tun[k]['path'], [float(v)] * 2 if tun[k].get('vec2') else float(v))
        self.sdp, self.sc = _scene(spec.get('support') or {'z': 0.0})
        p = self.sdp.prefab.load_from_json_string(json.dumps(_subset(pre, names)), str(simdir / 'obj'))
        pp = self.sdp.prefab.PrefabParams(); pp.name = 'obj'
        task = json.loads((simdir / 'replay.superdex_task').read_text())['resetState'][0]['parentFromSpawn']
        pp.rotation = task.get('rotation', [0, 0, 0, 1]); pp.translation = task['translation']
        self.res = self.sdp.prefab.add_to_scene(p, self.sc, pp); self.actors = {}
        for a in self.res.actors:
            self.actors[a.get_name()] = a
            if str(a.get_type()).endswith('ARTICULATED'):
                for h in a.get_nested_link_actors(): la = self.sc.get_actor(h); self.actors[la.get_name()] = la
        self.holds = []; self.pre = pre; self.objdir = simdir / 'obj'; self._rests = {}; self.sc.step(0.0)

    def pos(self, name):
        a = self.actors[name]; T = a.get_root_transform()
        if str(a.get_type()).endswith('ROD'):   # a cable: mean of its nodes (the root transform does not move with it)
            n = a.get_num_dofs() // 4; d = np.zeros(3 * n, np.float32); ax = np.zeros(3 * max(n - 1, 1), np.float32); a.get_rod_pose(d, ax)
            return np.array(list(T.translation), float) + R.from_quat(list(T.rotation)).apply(self._rest(name) + d.reshape(-1, 3)).mean(0)
        return np.array(list(T.translation), float)

    def _rest(self, name):
        if name not in self._rests:
            from .rrd import mesh_nodes
            rod = next(x for x in self.pre['actors']['rod'] if f"obj/{x['name']}" == name)
            self._rests[name] = mesh_nodes(json.loads((self.objdir / rod['shape'][2:]).read_text()))
        return self._rests[name]

    def hold(self, name):
        """A clamp on a rigid part: a 20 Hz, critically damped spring sized by the part's mass (stable at the probe step)."""
        m = float(self.actors[name].get_mass()) if hasattr(self.actors[name], 'get_mass') else 0.05
        w = 2 * math.pi * 20.0; self.holds.append((name, self.pos(name), m * w * w, 2 * m * w))

    def step(self, dt, extra=None, n=1):
        """extra: {actor name: force vector}. Holds are stiff springs (a test fixture, like a hand or a clamp)."""
        for _ in range(n):
            F = {}
            for name, p0, k, c in self.holds:
                a = self.actors[name]; v = np.array(list(a.get_linear_velocity()), float) if hasattr(a, 'get_linear_velocity') else 0
                F[name] = k * (p0 - self.pos(name)) - c * v
            for k, f in (extra or {}).items(): F[k] = F.get(k, 0) + np.asarray(f, float)
            for k, f in F.items(): self.actors[k].set_external_forces_on_dofs([0, 1, 2], np.asarray(f, float).tolist())
            self.sc.step(dt)

    def joint(self, asset, jname):
        a = self.actors[f'obj/{asset}']; q = np.zeros(a.get_num_dofs(), np.float32); a.get_articulated_pose(q)
        return a, q


# ------------------------------------------------------------------------------------------------ measurements
def _mass(info): return info.get('mass')


def _bending_length(rod_actor_json, info):
    m = rod_actor_json['material']; EI = float(m['flexuralStiffness'][0]); w = float(m['linearDensity']) * G
    return 100.0 * (EI / w) ** (1 / 3)


def _slide(simdir, asset, values, ref):
    """Tilt gravity (= tilting the support) 0 -> 70 deg over 7 s; the angle where `ref` slips > 5 mm gives mu."""
    b = _Bench(simdir, [asset], values); dt = 1 / 240
    for _ in range(120): b.step(dt)                           # settle
    p0 = b.pos(ref); t, th = 0.0, 0.0
    while th < math.radians(70):
        th = math.radians(70) * t / 7.0
        b.sc.set_gravity([G * math.sin(th), 0.0, -G * math.cos(th)]); b.step(dt); t += dt
        d = b.pos(ref) - p0
        if d[0] > 0.005: return round(math.tan(th), 3)
    return None


def _joint_info(simdir, asset):
    pre = json.loads((Path(simdir) / 'obj/obj.mochi_prefab').read_text())
    art = next(a for a in pre['actors'].get('articulated', []) if a['name'] == asset)
    k, out = 0, {}
    for j, l in zip(art['joints'], art['links']):
        if j['type'] == 'Free': k += 6
        elif j['type'] == 'Spherical': k += 3
        elif j['type'] in ('Revolute', 'Prismatic'):
            out[j['name']] = {'index': k, 'lo': j['minLimit'][0], 'hi': j['maxLimit'][0], 'type': j['type'], 'link': l['name'],
                              'origin': (j.get('parentLinkFromJoint') or {}).get('translation', [0, 0, 0]),
                              'rot': (j.get('parentLinkFromJoint') or {}).get('rotation', [0, 0, 0, 1])}; k += 1
    root = art['links'][0]['name']
    return out, root


def _joint_hold(simdir, asset, values, jname):
    J, root = _joint_info(simdir, asset); j = J[jname]
    b = _Bench(simdir, [asset], values); b.hold(f'obj/{asset}/{root}'); dt = 1 / 240
    a, q = b.joint(asset, jname); mid = (j['lo'] + j['hi']) / 2; q[j['index']] = mid; a.set_articulated_pose_from_joints(q)
    b.step(dt, n=240); _, q2 = b.joint(asset, jname); d = abs(float(q2[j['index']]) - mid)
    return round(math.degrees(d), 2) if j['type'] == 'Revolute' else round(d * 1000, 2)


def _joint_torque(simdir, asset, values, jname):
    """Ramp a force on the moving part (perpendicular to the joint axis for a hinge, along it for a slider) from the
    joint at its lower limit + 10 %; report torque about the axis (N m) / force (N) when it has moved 2 deg / 1 mm."""
    J, root = _joint_info(simdir, asset); j = J[jname]
    b = _Bench(simdir, [asset], values); b.hold(f'obj/{asset}/{root}'); dt = 1 / 480
    a, q = b.joint(asset, jname); q0 = j['lo'] + 0.1 * (j['hi'] - j['lo']); q[j['index']] = q0; a.set_articulated_pose_from_joints(q)
    b.sc.set_gravity([0, 0, 0]); b.step(dt, n=20)
    link = f'obj/{asset}/{j["link"]}'
    Rroot = R.from_quat(list(b.actors[f'obj/{asset}/{root}'].get_root_transform().rotation))
    axis = (Rroot * R.from_quat(j['rot'])).apply([1, 0, 0])                 # joint x axis in the world
    pivot = b.pos(f'obj/{asset}/{root}') + Rroot.apply(j['origin'])       # approx. (exact for parts on the root)
    for k in range(0, 470):   # geometric ramp: 1e-4 .. ~1 N m (hinge) or 1e-2 .. ~100 N (slider), 3 % per 4 steps
        level = (1e-4 if j['type'] == 'Revolute' else 1e-2) * 1.02 ** k
        if j['type'] == 'Revolute':   # the force acts at the part's centre of mass: lever from the hinge to it
            r = np.array(list(b.actors[link].get_center_of_mass_transform().translation), float) - pivot; r -= np.dot(r, axis) * axis
            if np.linalg.norm(r) < 1e-6: return None
            arm = np.linalg.norm(r); f = np.cross(axis, r); f = (level / arm) * f / np.linalg.norm(f)
        else:
            f = level * axis
        b.step(dt, {link: f}, n=4); _, qq = b.joint(asset, jname)
        if abs(float(qq[j['index']]) - q0) > (math.radians(2) if j['type'] == 'Revolute' else 0.001):
            return round(level, 5)
    return None


def _pull_out(simdir, asset, host_asset, host_part, values, depth, axis_world):
    """Hold the host part, ramp a force on the connector out of the port until it is out by more than `depth`."""
    b = _Bench(simdir, [asset, host_asset], values); dt = 1 / 480
    root = next(n for n in b.actors if n.startswith(f'obj/{asset}/') and n.count('/') == 2)
    b.hold(f'obj/{host_asset}/{host_part}'); b.step(dt, n=60)
    p0 = b.pos(root); out_dir = -np.asarray(axis_world, float); out_dir /= np.linalg.norm(out_dir)
    for k in range(1, 600):
        mag = 0.1 * k; b.step(dt, {root: mag * out_dir}, n=4)
        if np.dot(b.pos(root) - p0, out_dir) > depth: return round(mag, 2)
    return None


# ------------------------------------------------------------------------------------------------ runner
def asset_key(simdir, asset, values):
    spec = json.loads((Path(simdir) / 'spec.json').read_text())
    a = next(x for x in spec['assets'] if x['name'] == asset) if 'assets' in spec else spec['asset']
    vals = {k: v for k, v in (values or {}).items() if k.startswith(asset + '.') or '.' not in k}
    blob = json.dumps({'asset': a, 'values': vals, 'support_mu': (spec.get('support') or {}).get('mu')}, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def run_asset(simdir, asset, values=None) -> dict:
    """All probes of one non-cloth asset. Returns {asset, kind, key, summary: [rows], penalty, seconds}."""
    from .probes import penalty
    simdir = Path(simdir); spec = json.loads((simdir / 'spec.json').read_text())
    a = next(x for x in spec['assets'] if x['name'] == asset) if 'assets' in spec else dict(spec['asset'], name='obj')
    info = json.loads(((simdir / 'obj' / asset / 'info.json') if 'assets' in spec else (simdir / 'obj/info.json')).read_text())
    pre = json.loads((simdir / 'obj/obj.mochi_prefab').read_text()); t0 = time.time(); rows = []
    for p in default_probes(a, info):
        k = p['kind']; v = None
        try:
            if k == 'mass': v = _mass(info)
            elif k == 'mass_per_length':
                rod = next(x for x in pre['actors']['rod'] if x['name'] == asset); v = float(rod['material']['linearDensity'])
            elif k == 'bending_length':
                rod = next(x for x in pre['actors']['rod'] if x['name'] == asset)
                if values:   # trial values replace the built material
                    from .viewer.sim import _set_path
                    tun = json.loads((simdir / 'tunables.json').read_text()); pre2 = json.loads(json.dumps(pre))
                    for kk, vv in values.items():
                        if kk in tun: _set_path(pre2, tun[kk]['path'], [float(vv)] * 2 if tun[kk].get('vec2') else float(vv))
                    rod = next(x for x in pre2['actors']['rod'] if x['name'] == asset)
                v = round(_bending_length(rod, info), 2)
            elif k == 'slide':
                ref = (f'obj/{asset}/' + a['parts'][0]['name']) if a['type'] == 'object' else f'obj/{asset}'
                v = _slide(simdir, asset, values, ref)
            elif k == 'joint_hold': v = _joint_hold(simdir, asset, values, p['joint'])
            elif k == 'joint_torque': v = _joint_torque(simdir, asset, values, p['joint'])
            elif k == 'pull_out':
                ins = a['pose']['insert']; host, part, pname = ins['into'].split('/')
                from .assets import object as O
                hs = next(x for x in spec['assets'] if x['name'] == host); _, d0 = O.port(hs, part, pname)
                axis = R.from_euler('z', hs['pose'].get('yaw', 0.0)).apply(d0)
                v = _pull_out(simdir, asset, host, part, values, float(ins.get('depth', 0.01)) + 0.002, axis)
        except Exception as e:
            p = dict(p, error=f'{type(e).__name__}: {e}')
        band = p.get('band'); row = {'key': k + (f":{p['joint']}" if p.get('joint') else ''), 'label': p['label'], 'value': v,
                                     'lo': band[0] if band else None, 'hi': band[1] if band else None,
                                     'ok': (None if not band else (v is not None and band[0] <= v <= band[1])), 'assumed': p.get('assumed', True)}
        if p.get('error'): row['error'] = p['error']
        rows.append(row)
    banded = [r for r in rows if r['lo'] is not None]
    return {'asset': asset, 'kind': a.get('category') or a['type'], 'type': a['type'], 'key': asset_key(simdir, asset, values),
            'summary': rows, 'penalty': penalty(banded) if banded else 0.0, 'seconds': round(time.time() - t0)}


def scene_assets(spec):
    """[(asset name, kind)] for probing: 'cloth' assets use the textile bench (probes.py), others run_asset."""
    from .scene import CLOTH_TYPES
    if 'assets' in spec: return [(a['name'], 'cloth' if a['type'] in CLOTH_TYPES else 'other') for a in spec['assets']]
    t = (spec.get('asset') or {}).get('type', 'none')
    return [] if t == 'none' else [('obj', 'cloth' if t in CLOTH_TYPES else 'other')]


def key_for(simdir, asset, kind, values):
    from . import probes
    return probes.material_key(simdir, values, asset=None if asset == 'obj' else asset) if kind == 'cloth' else asset_key(simdir, asset, values)
