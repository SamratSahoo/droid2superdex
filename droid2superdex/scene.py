"""Build a SuperDex replay scene for one DROID episode from a JSON spec.

Output (<episode>/sim/v_<name>/), all standard SuperDex files:
  base.mochi_scene            support surface (static rigid actor)
  obj/obj.mochi_prefab        the asset (shell / soft / rigid / articulated), spawned by the task so that
                              superdex_asset_tuner prefabOverrides reach it
  bots/                       FR3 + Robotiq 2F-85 with the DROID 90 deg mount (+ rubber-pad friction)
  droid.superdex_scene        bot + controller + spawnable prefab
  replay.superdex_task        spawns the asset at its fitted pose
  replay.superdex_tuner       replays the recorded joints (BASIC_JSC_PD), probes, prefabOverrides
  tunables.json               name -> prefabOverrides index/path/value (what the tuner sweeps)

Spec (all lengths in metres, robot-base frame):
{ "name": "base",
  "asset":   {"type": "cloth_sheet" | "tshirt" | "rigid_box" | "drawer_cabinet", ...type params...},
  "pose":    {"xy": [x, y], "yaw": rad, "z": optional, "gap": 0.002},
  "support": {"type": "box" | "round" | "none", "z": top height, "center": [x, y], "size": [sx, sy] | "radius": r, "mu": 1.25},
  "material": {...}, "contact": {...},
  "robot":   {"mu_pad": 3.0, "grip_effort": 20, "mount_rot_deg": 90},
  "dt": 0.001 }

Several objects in one scene: replace "asset" + "pose" (+ "material" / "contact") by a list, each with a unique name
and its own pose (and optionally its own material / contact; otherwise the spec-level ones apply):
  "assets": [{"name": "towel", "type": "cloth_sheet", "length": 0.3, "width": 0.3, "pose": {"xy": [x, y], "yaw": 0}},
             {"name": "box", "type": "rigid_box", "size": [0.06, 0.06, 0.06], "pose": {"xy": [x2, y2], "yaw": 0.3}}],
  "constraints": {...}   optional SuperDex prefab constraint lists joining assets (actor names = asset names)
All assets go into ONE prefab (the tuner applies every prefabOverride to every spawned prefab): actors are named
after their asset ('obj/<name>' in the scene, 'obj.<name>' in the recording), files live in obj/<name>/, and tunable
keys are '<name>.<param>' (e.g. "towel.bend", "box.mass"). Scoring renders every asset against the one object mask;
validation checks each deformable; probes test each cloth asset (pass its name). The interactive viewer is
single-asset only for now.
"""
import json, os, shutil, numpy as np, trimesh
from pathlib import Path
from scipy.spatial.transform import Rotation as R
from . import config
from .workspace import Workspace
from .assets import cloth, shirt, rigid, cabinet

ARM = [f'fr3_joint{i}' for i in range(1, 8)]
GR = ['2f_85_left_knuckle_joint', '2f_85_right_knuckle_joint']
DEFAULT_CONTROLLER = {
    'Kp': [3000, 3000, 3000, 3000, 1500, 1000, 500, 0, 30, 0, 0, 30, 0],
    'Kd': [120, 120, 120, 120, 50, 30, 15, 0, 0.3, 0, 0, 0.3, 0],
    'deadband': [0] * 13,
    'saturation': [87, 87, 87, 87, 12, 12, 12, 0, 20, 0, 0, 20, 0]}
REQUIRED = {'cloth_sheet': ['length', 'width'], 'tshirt': ['body_len', 'body_width', 'sleeve_len'], 'rigid_box': ['size'], 'drawer_cabinet': []}
OPTIONAL = {'cloth_sheet': ['res'], 'tshirt': ['sleeve_angle', 'armhole', 'res', 'layer_gap', 'fold_lengthwise', 'fold_radius', 'neck_width', 'shoulder_width'],
            'rigid_box': ['mass', 'mu', 'rgb'], 'drawer_cabinet': ['W', 'H', 'D', 'split', 'h_handle', 'drawer_mass', 'coulomb', 'viscous', 'travel', 'mu_handle']}
BUILDERS = {'cloth_sheet': cloth.build, 'tshirt': shirt.build, 'rigid_box': rigid.build, 'drawer_cabinet': cabinet.build}


def tet_box(lo, hi, h):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float); n = np.maximum(1, np.ceil((hi - lo) / h).astype(int))
    g = [np.linspace(lo[i], hi[i], n[i] + 1) for i in range(3)]; X, Y, Z = np.meshgrid(*g, indexing='ij'); P = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    idx = lambda i, j, k: (i * (n[1] + 1) + j) * (n[2] + 1) + k; tets = []
    for i in range(n[0]):
        for j in range(n[1]):
            for k in range(n[2]):
                v = [idx(i + a, j + b, k + c) for a, b, c in [(0,0,0),(1,0,0),(1,1,0),(0,1,0),(0,0,1),(1,0,1),(1,1,1),(0,1,1)]]
                for t in [(0,1,2,6),(0,2,3,6),(0,3,7,6),(0,7,4,6),(0,4,5,6),(0,5,1,6)]:
                    q = [v[x] for x in t]; a, b, c, d = P[q]
                    if np.dot(np.cross(b - a, c - a), d - a) < 0: q[2], q[3] = q[3], q[2]
                    tets.append(q)
    return {'element_size': 4, 'coordinates': np.round(P, 6).ravel().tolist(), 'connectivity': np.asarray(tets).ravel().tolist()}


SDF_VOXEL = 0.002   # [m] grid SDF voxel for round supports


def tet_cylinder(r, h, n=64):
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False); ring = np.c_[r * np.cos(ang), r * np.sin(ang)]
    P = np.r_[[[0, 0, 0], [0, 0, -h]], np.c_[ring, np.zeros(n)], np.c_[ring, np.full(n, -h)]]; tets = []
    for i in range(n):
        j = (i + 1) % n; a, b, c, d = 2 + i, 2 + j, 2 + n + i, 2 + n + j
        for q in ([0, a, b, 1], [1, a, b, d], [1, a, d, c]):
            x0, x1, x2, x3 = P[q]
            if np.dot(np.cross(x1 - x0, x2 - x0), x3 - x0) < 0: q = [q[0], q[2], q[1], q[3]]
            tets.append(q)
    return {'element_size': 4, 'coordinates': np.round(P, 6).ravel().tolist(), 'connectivity': np.asarray(tets).ravel().tolist()}


def save_glb(mesh: trimesh.Trimesh, path, rgb=(0.9, 0.9, 0.9)):
    m = mesh.copy(); m.visual.face_colors = np.r_[np.asarray(rgb) * 255, 255].astype(np.uint8)
    m.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])); m.export(path)   # Z-up -> glTF Y-up


def support(spec, out: Path):
    s = spec.get('support', {'type': 'none'})
    (out / 'support').mkdir(exist_ok=True)
    if s['type'] == 'none':
        return {'actors': {}, 'scene': {'description': 'no support', 'gravity': [0, 0, -9.81]}}
    if s['type'] == 'round':
        json.dump(tet_cylinder(s['radius'], 0.04, n=128), open(out / 'support/table.mochi.json', 'w'))
        m = trimesh.creation.cylinder(radius=s['radius'], height=0.04, sections=64); m.apply_translation([0, 0, -0.02])
    else:
        sx, sy = s.get('size', [1.2, 1.6])
        json.dump(tet_box([-sx / 2, -sy / 2, -0.04], [sx / 2, sy / 2, 0], 0.05), open(out / 'support/table.mochi.json', 'w'))
        m = trimesh.creation.box(extents=[sx, sy, 0.04]); m.apply_translation([0, 0, -0.02])
    save_glb(m, out / 'support/table.glb', s.get('rgb', (0.92, 0.92, 0.92)))
    return {'actors': {'rigid': [{'name': 'table', 'isStatic': True, 'colliderType': 'Sdf' if s['type'] == 'round' else 'Box', 'density': 700,
                                  'shape': './support/table.mochi.json', 'renderModel': './support/table.glb',
                                  'translation': list(s.get('center', [0.7, 0.0])) + [s['z']],
                                  'contact': {'coulombFrictionCoefficient': s.get('mu', 1.25)},
                                  # explicit fine SDF grid: the default (0.25 x mean tet edge, ~6 cm for this long thin mesh) rounds the
                                  # table edge off by about a centimetre, so cloth draped over the rim sank into the measured table
                                  **({'sdf': {'resolutionMode': 'Explicit', 'resolutionDelta': [SDF_VOXEL] * 3}} if s['type'] == 'round' else {})}]},
            'scene': {'description': f'{s["type"]} support surface, DROID robot base frame', 'gravity': [0, 0, -9.81]}}


def robot(spec, out: Path):
    rb = spec.get('robot', {}); (out / 'bots').mkdir(exist_ok=True)
    g = json.load(open(config.DROID_BOTS / '2f_85_base.superdex_bot'))
    for l in g['links']:
        l.pop('layer', None)
        if rb.get('mu_pad') and l['name'].endswith('finger_tip_link'): l['contact'] = {'coulombFrictionCoefficient': rb['mu_pad']}
    json.dump(g, open(out / 'bots/2f_85_droid.superdex_bot', 'w'), indent=1)
    arm = json.load(open(config.DROID_BOTS / 'fr3_v2_2f_85_droid.superdex_bot'))
    j = arm['modifications'][0]['AttachBot']
    j['path'] = './2f_85_droid.superdex_bot'
    j['joint']['parentLinkFromJoint']['rotation'] = R.from_euler('z', rb.get('mount_rot_deg', 90), degrees=True).as_quat().tolist()
    json.dump(arm, open(out / 'bots/fr3_v2_2f_85_droid.superdex_bot', 'w'), indent=1)
    ctl = json.loads(json.dumps(DEFAULT_CONTROLLER))
    ctl['saturation'][8] = ctl['saturation'][11] = rb.get('grip_effort', 20)
    (out / 'controllers').mkdir(exist_ok=True); json.dump(ctl, open(out / 'controllers/replay_jsc.superdex_controller', 'w'), indent=1)


def replay_tuner(ws: Workspace, out: Path, spec, prefab_overrides, extra_probes=()):
    ep = ws.episode(); keys = []
    for t, q, g in zip(ep['t'], ep['q'], ep['g']):
        keys.append({'time': t + config.REPLAY_OFFSET_S, 'values': list(q) + [0.8 * g, -0.8 * g], 'interpolation': 'Linear'})
    keys.insert(0, dict(keys[0], time=0.0))
    from .simrender import BOT, LINKS
    probes = [{'kind': 'BodyPose', 'target': f'{BOT}/{l}'} for l in LINKS] + list(extra_probes)
    probes += [{'kind': 'JointState', 'target': f'{BOT}/{j}'} for j in ARM + ['2f_85_left_knuckle_joint']]
    probes += [{'kind': 'SolverStats', 'target': ''}]
    st = ws.state()
    return {'comment': f'Replays DROID {ws.eid} ({"; ".join(st.get("instructions", [])[:1])}) through a joint PD controller '
                       f'against {"assets " + ", ".join(a["name"] + " (" + a["type"] + ")" for a in spec["assets"]) if "assets" in spec else "a " + spec["asset"]["type"] + " asset"}. '
                       f'Keys offset by {config.REPLAY_OFFSET_S} s so the bot settles. '
                       'Generated by droid2superdex.',
            'scene': './droid.superdex_scene', 'task': './replay.superdex_task', 'assetsRoot': str(config.ASSETS),
            'loads': [{'name': 'replay', 'type': 'ControllerInput', 'target': 'fr3/jsc', 'enabled': True, 'joints': ARM + GR, 'inputKeys': keys}],
            'probes': probes, 'stopConditions': [], 'prefabOverrides': prefab_overrides,
            'run': {'dt': spec.get('dt', 0.001), 'duration': ep['t'][-1] + 1.0, 'singleThreaded': True, 'groundPlane': False,
                    'record': {'enabled': True, 'contactForces': False}}}


def asset_list(spec: dict) -> list:
    """The spec's assets as [{name, type, ...}]. A single-asset spec ('asset') is one asset named 'obj', built
    exactly as before (same files, actor 'obj/obj', bare tunable keys). A multi-asset spec lists 'assets',
    each with a unique 'name' and its own 'pose' (and optionally 'material' / 'contact')."""
    if 'assets' in spec: return spec['assets']
    a = spec.get('asset') or {'type': 'none'}
    return [] if a.get('type') == 'none' else [dict(a, name='obj')]


def is_multi(spec: dict) -> bool:
    return 'assets' in spec


def _check_asset(a, where):
    t = a.get('type')
    if t not in BUILDERS: raise ValueError(f'{where}: unknown asset type {t!r}; one of {sorted(BUILDERS)}')
    miss = [k for k in REQUIRED[t] if k not in a]
    if miss: raise ValueError(f'{where} ({t!r}) needs {miss} (optional: {OPTIONAL[t]}); see the scene.py docstring')


def _yaw_quat(yaw):
    return R.from_euler('z', yaw).as_quat().tolist()


CLOTH_TYPES = ('cloth_sheet', 'tshirt')


def deformables(simdir: Path) -> list:
    """Deformable actors of a built scene, read from its prefab: [{name, entity (rrd), mesh (path), kind}].
    Single-asset scenes give one entry, entity 'obj.obj' and obj/obj.mochi.json, exactly as before."""
    simdir = Path(simdir); f = simdir / 'obj/obj.mochi_prefab'
    if not f.exists(): return []
    pre = json.loads(f.read_text()); out = []
    for kind in ('shell', 'soft'):
        for a in pre.get('actors', {}).get(kind, []):
            out.append({'name': a['name'], 'entity': f"obj.{a['name']}", 'mesh': simdir / 'obj' / a['shape'][2:], 'kind': kind})
    return out


def cloth_assets(spec: dict, values: dict = None) -> list:
    """[(name, single-asset spec, that asset's values)] for every cloth asset (what the realism probes test).
    Multi-asset values are '<name>.<param>'; each asset gets its own, un-prefixed."""
    values = values or {}
    if not is_multi(spec):
        return [('obj', spec, values)] if spec.get('asset', {}).get('type') in CLOTH_TYPES else []
    out = []
    for a in spec['assets']:
        if a['type'] not in CLOTH_TYPES: continue
        sub = {'name': spec.get('name'), 'asset': a, 'material': a.get('material', spec.get('material', {})),
               'contact': a.get('contact', spec.get('contact', {})), 'support': spec.get('support', {})}
        out.append((a['name'], sub, {k[len(a['name']) + 1:]: v for k, v in values.items() if k.startswith(a['name'] + '.')}))
    return out


FILE_KEYS = ('shape', 'renderModel', 'shapeFile', 'renderModelFile')


def _retarget(node, sub):
    """Copy of a builder's prefab JSON with './x' file paths moved to './<sub>/x'."""
    if isinstance(node, dict):
        return {k: (f'./{sub}/' + v[2:] if k in FILE_KEYS and isinstance(v, str) and v.startswith('./') else _retarget(v, sub)) for k, v in node.items()}
    if isinstance(node, list): return [_retarget(v, sub) for v in node]
    return node


def _rename_refs(node, names):
    """Constraint JSON with actor-name fields (actorName, rigidActorName, ...) mapped through `names`."""
    if isinstance(node, dict):
        return {k: (names.get(v, v) if k.lower().endswith('name') and isinstance(v, str) else _rename_refs(v, names)) for k, v in node.items()}
    if isinstance(node, list): return [_rename_refs(v, names) for v in node]
    return node


def _place(actor, pose_t, pose_r):
    """Compose an asset pose (translation, scipy Rotation) onto an actor's own prefab pose."""
    r0 = R.from_quat(actor.get('rotation', [0, 0, 0, 1])); t0 = np.asarray(actor.get('translation', [0, 0, 0]), float)
    actor['rotation'] = (pose_r * r0).as_quat().tolist(); actor['translation'] = (pose_r.apply(t0) + pose_t).tolist()
    return actor


def _build_multi(spec: dict, out: Path):
    """Several assets in ONE spawned prefab. The tuner applies every prefabOverride to every spawned prefab (and
    cannot reach into nested prefab references when spawning a task), so all assets' actors are merged into
    obj/obj.mochi_prefab: each asset's actors are renamed from 'obj' to the asset name ('obj/<name>' in the scene),
    its files live in obj/<name>/, and its pose is composed into each actor's pose. Overrides address
    actors.<kind>[name=<name>]; tunable keys are '<name>.<param>'. Spec 'constraints' (SuperDex prefab
    constraint lists, actor names = asset names) join assets, e.g. a cable end held in a plug."""
    assets = spec['assets']; names = [a.get('name') for a in assets]
    if not assets: raise ValueError("'assets' is empty")
    if any(not n or '/' in n or '.' in n or '[' in n or ']' in n for n in names) or len(set(names)) != len(names):
        raise ValueError(f"every asset needs a unique 'name' without '/', '.', '[' or ']': got {names}")
    sup_z = spec.get('support', {}).get('z', 0.0)
    actors, constraints, overrides, tunables, probes, info = {}, {}, [], {}, [], {}
    for a in assets:
        n = a['name']; _check_asset(a, f'asset {n!r}')
        if 'pose' not in a or 'xy' not in a['pose']: raise ValueError(f'asset {n!r} needs pose.xy (and yaw) in the robot base frame')
        sub = {'asset': {k: v for k, v in a.items() if k not in ('name', 'pose', 'material', 'contact')},
               'material': a.get('material', spec.get('material', {})), 'contact': a.get('contact', spec.get('contact', {}))}
        d = out / 'obj' / n; d.mkdir(parents=True)
        r = BUILDERS[a['type']](sub, d)
        json.dump(r.get('info', {}), open(d / 'info.json', 'w'), indent=1)
        pz = a['pose'].get('z', sup_z + a['pose'].get('gap', 0.002))
        pt, pr = np.array(list(a['pose']['xy']) + [pz], float), R.from_euler('z', a['pose'].get('yaw', 0.0))
        pre = _retarget(r['prefab'], n)
        rename = {}
        for kind, lst in pre.get('actors', {}).items():
            for act in lst:
                new = n if act['name'] == 'obj' else f"{n}_{act['name']}"; rename[act['name']] = new; act['name'] = new
                actors.setdefault(kind, []).append(_place(act, pt, pr))
        for kind, lst in pre.get('constraints', {}).items():
            constraints.setdefault(kind, []).extend(_rename_refs(lst, rename))
        sel = lambda path: path.replace('[name=obj]', f'[name={n}]', 1)
        base = len(overrides)
        overrides += [dict(o, path=sel(o['path'])) for o in r['overrides']]
        for k, t in r['tunables'].items():
            t = dict(t, path=sel(t['path']))
            if 'index' in t: t['index'] += base
            tunables[f'{n}.{k}'] = t
        probes += [dict(p, target=f'obj/{n}' + p['target'][len('obj/obj'):]) if p['target'].startswith('obj/obj') else p for p in r.get('probes', [])]
        info[n] = dict(r.get('info', {}), type=a['type'])
    for kind, lst in (spec.get('constraints') or {}).items():
        constraints.setdefault(kind, []).extend(lst)
    prefab = {'_comment': f'{len(assets)} assets ({", ".join(names)}) generated by droid2superdex.', 'actors': actors}
    if constraints: prefab['constraints'] = constraints
    return {'prefab': prefab, 'overrides': overrides, 'tunables': tunables, 'probes': probes, 'info': {'assets': info}}


def build(ws: Workspace, spec: dict) -> Path:
    """Write the scene for `spec` into <episode>/sim/v_<name>/ and return that path."""
    out = ws.path('sim', f'v_{spec["name"]}')
    if out.exists(): shutil.rmtree(out)
    (out / 'obj').mkdir(parents=True)
    json.dump(spec, open(out / 'spec.json', 'w'), indent=1)
    base = support(spec, out); json.dump(base, open(out / 'base.mochi_scene', 'w'), indent=1)
    robot(spec, out)
    (out / '.superdex_root').write_text(json.dumps({'@bots': str(config.ASSETS / 'bots'), '@prefabs': str(config.ASSETS / 'prefabs')}))
    multi = is_multi(spec)
    none = not multi and spec['asset']['type'] == 'none'          # bot-only replay (no object)
    if not none and not multi:
        _check_asset(spec['asset'], 'asset')
        if 'pose' not in spec or 'xy' not in spec['pose']: raise ValueError('spec needs pose.xy (and yaw) in the robot base frame')
    a = ({'prefab': {'actors': {}}, 'overrides': [], 'tunables': {}} if none
         else _build_multi(spec, out) if multi else BUILDERS[spec['asset']['type']](spec, out / 'obj'))
    json.dump(a['prefab'], open(out / 'obj/obj.mochi_prefab', 'w'), indent=1)
    json.dump(a.get('info', {}), open(out / 'obj/info.json', 'w'), indent=1)
    ep = ws.episode()
    scene = {'bots': [{'controllers': [{'name': 'jsc', 'params': 'controllers/replay_jsc.superdex_controller', 'type': 'BASIC_JSC_PD'}],
                       'hasGravity': False, 'initialPose': ep['q'][0] + [0] * 6, 'name': 'fr3',
                       'parentFromBot': {'translation': [0, 0, 0]}, 'path': './bots/fr3_v2_2f_85_droid.superdex_bot'}],
             'metadata': {'name': f'DROID {ws.eid} replay', 'version': '1.0'},
             'scene': {'baseScene': 'base.mochi_scene', 'spawnablePrefabs': [] if none else [{'name': 'obj', 'path': './obj/obj.mochi_prefab'}],
                       'taskRoot': {'translation': [0, 0, 0]}}}
    json.dump(scene, open(out / 'droid.superdex_scene', 'w'), indent=1)
    # multi-asset: each asset is placed by its prefab reference, so the combined prefab spawns at the origin
    pose = {'xy': [0, 0], 'z': 0.0, 'yaw': 0.0} if multi else spec.get('pose', {'xy': [0, 0]})
    z = pose.get('z', spec.get('support', {}).get('z', 0.0) + pose.get('gap', 0.002))
    task = {'metadata': {'name': (ws.state().get('instructions') or ['DROID task'])[0], 'version': '1.0',
                         'description': 'Spawns the asset at its pose fitted to the DROID cameras. No termination criteria.'},
            'timeLimitS': 120.0,
            'resetState': [] if none else [{'name': 'obj', 'prefabName': 'obj',
                            'parentFromSpawn': {'translation': list(pose['xy']) + [z], 'rotation': R.from_euler('z', pose.get('yaw', 0.0)).as_quat().tolist()}}]}
    json.dump(task, open(out / 'replay.superdex_task', 'w'), indent=1)
    t = replay_tuner(ws, out, spec, a['overrides'], a.get('probes', []))
    json.dump(t, open(out / 'replay.superdex_tuner', 'w'), indent=1)
    json.dump(a['tunables'], open(out / 'tunables.json', 'w'), indent=1)
    return out
