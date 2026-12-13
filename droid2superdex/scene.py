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
  "asset":   {"type": "cloth_sheet" | "tshirt" | "rigid_box" | "drawer_cabinet" | "cable", ...type params...},
  "pose":    {"xy": [x, y], "yaw": rad, "z": optional, "gap": 0.002},
  "support": {"type": "box" | "round" | "none", "z": top height, "center": [x, y], "size": [sx, sy] | "radius": r, "mu": 1.25},
  "material": {...}, "contact": {...},
  "robot":   {"mu_pad": 3.0, "grip_effort": 20, "mount_rot_deg": 90, "contact": {...}},
             (robot.contact: SuperDex ContactParams for the finger links. Default: a 0.2 mm penalty smoothing band when the
              scene has a rigid_box / object / drawer_cabinet, so gripped parts are not entered; engine defaults otherwise.
              grip_effort caps the knuckle torque, but in replay the knuckle sits at its commanded angle, so it rarely binds.)
  ("contact" at spec level is the cloth contact block; rigid assets and object parts take their own "contact".)
  "dt": 0.001 }

Several objects in one scene: replace "asset" + "pose" (+ "material" / "contact") by a list, each with a unique name
and its own pose (and optionally its own material / contact; otherwise the spec-level ones apply):
  "assets": [{"name": "towel", "type": "cloth_sheet", "length": 0.3, "width": 0.3, "pose": {"xy": [x, y], "yaw": 0}},
             {"name": "box", "type": "rigid_box", "size": [0.06, 0.06, 0.06], "pose": {"xy": [x2, y2], "yaw": 0.3}}],
  "constraints": {...}   optional SuperDex prefab constraint lists joining assets, using the JSON field names
                         (actorA / actorB, rigidActor, deformableActor, rodActor, actor; values = asset names), e.g.
                         {"rigidSphericalJoint": [{"actorA": "lid", "actorB": "box", "localPosA": [..], "localPosB": [..]}]}.
                         Kinds that hold an object to the world (deformableNodePosition, rigidPivot*, *Target,
                         jointRotationTracking) are assists and are refused. A cable joins its plug with
                         "attach": [{"end": "end", "to": "<rigid asset>"}] on the cable asset instead.
Every built scene is loaded once with `superdex_asset_tuner describe`; any load error or 'Unknown field' warning
(SuperDex drops unknown JSON keys silently) fails the build.
All assets go into ONE prefab (the tuner applies every prefabOverride to every spawned prefab): actors are named
after their asset ('obj/<name>' in the scene, 'obj.<name>' in the recording), files live in obj/<name>/, and tunable
keys are '<name>.<param>' (e.g. "towel.bend", "box.mass"). Scoring renders every asset against the one object mask;
validation checks each deformable; probes test each cloth asset (pass its name). The interactive viewer is
single-asset only for now.
"""
import json, math, os, shutil, time, numpy as np, trimesh
from pathlib import Path
from scipy.spatial.transform import Rotation as R
from . import config
from .workspace import Workspace
from .assets import cloth, shirt, rigid, cabinet, cable, object as objasset

ARM = [f'fr3_joint{i}' for i in range(1, 8)]
GR = ['2f_85_left_knuckle_joint', '2f_85_right_knuckle_joint']
DEFAULT_CONTROLLER = {
    'Kp': [3000, 3000, 3000, 3000, 1500, 1000, 500, 0, 30, 0, 0, 30, 0],
    'Kd': [120, 120, 120, 120, 50, 30, 15, 0, 0.3, 0, 0, 0.3, 0],
    'deadband': [0] * 13,
    'saturation': [87, 87, 87, 87, 12, 12, 12, 0, 20, 0, 0, 20, 0]}
REQUIRED = {'cloth_sheet': ['length', 'width'], 'tshirt': ['body_len', 'body_width', 'sleeve_len'], 'rigid_box': ['size'], 'drawer_cabinet': [],
            'cable': ['length'], 'object': ['parts']}
OPTIONAL = {'cloth_sheet': ['res'], 'tshirt': ['sleeve_angle', 'armhole', 'res', 'layer_gap', 'fold_lengthwise', 'fold_radius', 'neck_width', 'shoulder_width'],
            'rigid_box': ['mass', 'mu', 'rgb', 'contact'], 'drawer_cabinet': ['W', 'H', 'D', 'split', 'h_handle', 'drawer_mass', 'coulomb', 'viscous', 'travel', 'mu_handle', 'contact'],
            'cable': ['radius', 'res', 'shape', 'coil_radius', 'path', 'attach'], 'object': ['category', 'fixed_to_world', 'probes', 'contact']}
BUILDERS = {'cloth_sheet': cloth.build, 'tshirt': shirt.build, 'rigid_box': rigid.build, 'drawer_cabinet': cabinet.build, 'cable': cable.build,
            'object': objasset.build}

# SuperDex prefab constraint lists (mochi_prefab.h ConstraintLists) that may join assets, with their actor-name fields.
# The prefab loader ignores unknown keys, so a misspelt kind would silently drop the joint: every kind is checked.
CONSTRAINT_KINDS = {   # JSON field names (prefab reflection), not the C++ member names
    'deformableNodeToRigid': ('deformableActor', 'rigidActor'),          # node tied to a body (cord in its plug)
    'rodElementRotationToRigid': ('rodActor', 'rigidActor'),             # rod end orientation held by a body
    'deformableNodeToDeformableNode': ('actorA', 'actorB'),
    'rigidSphericalJoint': ('actorA', 'actorB'),
    'rigidPrismaticJoint': ('actorA', 'actorB'),
    'jointRotationRange': ('actorA', 'actorB'),
    'rodElementRotation': ('actor',),
}
ACTOR_FIELDS = {f for fs in CONSTRAINT_KINDS.values() for f in fs}
# These hold an object to a fixed point or target in the world: an assist, not physics of the scene.
ASSIST_KINDS = ('deformableNodePosition', 'rigidPivotPosition', 'rigidPivotToRigidTarget', 'rigidPivotRotation',
                'jointRotationTracking', 'articulatedSingleDofTarget', 'articulated3dRotationTarget')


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


# Finger contact when the scene has a rigid part to grip. With the engine's default 5 mm penalty smoothing band the
# fingers settle about 2 mm inside a gripped rigid part (the replayed gripper reaches its commanded closure: the knuckle
# PD torque stays ~0.03 N m, so grip_effort never binds). A 0.2 mm band keeps them outside (charger episode: 129 -> 0
# bad frames on the charger alone, 143 -> 0 with plug, cable and connector; 0.5 mm still left a 0.5-0.6 mm pinch of the
# small connector). The band on the object side has no effect. Cloth-only scenes keep the defaults their tuning used.
GRIP_CONTACT = {'penaltySmoothingHalfDistance': 0.0002}
RIGID_TYPES = ('rigid_box', 'object', 'drawer_cabinet')


def finger_contact(spec) -> dict:
    rb = spec.get('robot', {})
    if 'contact' in rb: return objasset.check_contact(rb['contact'], 'robot')
    return dict(GRIP_CONTACT) if any(a.get('type') in RIGID_TYPES for a in asset_list(spec)) else {}


def robot(spec, out: Path):
    rb = spec.get('robot', {}); (out / 'bots').mkdir(exist_ok=True)
    g = json.load(open(config.DROID_BOTS / '2f_85_base.superdex_bot')); fc = finger_contact(spec)
    for l in g['links']:
        l.pop('layer', None)
        if 'finger' in l['name'] and fc:   # finger and fingertip links (see object.CONTACT_KEYS)
            l['contact'] = dict(l.get('contact', {}), **fc)
        if rb.get('mu_pad') and l['name'].endswith('finger_tip_link'): l['contact'] = dict(l.get('contact', {}), coulombFrictionCoefficient=rb['mu_pad'])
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
    for kind in ('shell', 'soft', 'rod'):
        for a in pre.get('actors', {}).get(kind, []):
            out.append({'name': a['name'], 'entity': f"obj.{a['name']}", 'mesh': simdir / 'obj' / a['shape'][2:], 'kind': kind,
                        'radius': (a.get('pointCloudCollider') or {}).get('radius', 0.002) if kind == 'rod' else None})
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
        return {k: (names.get(v, v) if (k in ACTOR_FIELDS or k.endswith('ActorName')) and isinstance(v, str) else _rename_refs(v, names)) for k, v in node.items()}
    if isinstance(node, list): return [_rename_refs(v, names) for v in node]
    return node


def _place(actor, pose_t, pose_r):
    """Compose an asset pose (translation, scipy Rotation) onto an actor's own prefab pose."""
    r0 = R.from_quat(actor.get('rotation', [0, 0, 0, 1])); t0 = np.asarray(actor.get('translation', [0, 0, 0]), float)
    actor['rotation'] = (pose_r * r0).as_quat().tolist(); actor['translation'] = (pose_r.apply(t0) + pose_t).tolist()
    return actor


def _resolve_inserts(assets, sup_z):
    """Pose a connector asset ({"insert": {"into": "<asset>/<part>/<port>", "depth": d}}) so its mate tip sits `depth`
    inside the port, its insertion axis along the port's. Horizontal axes only (asset poses are xy + yaw + z)."""
    by = {a['name']: a for a in assets}
    for a in assets:
        ins = (a.get('pose') or {}).get('insert')
        if not ins: continue
        host, part, pname = ins['into'].split('/')
        h = by.get(host)
        if not h or h['type'] != 'object': raise ValueError(f"asset {a['name']!r}: insert.into must be '<object asset>/<part>/<port>'")
        if a['type'] != 'object': raise ValueError(f"asset {a['name']!r}: only 'object' assets (with a mate) can be inserted")
        if 'insert' in (h.get('pose') or {}): raise ValueError('a port host cannot itself be inserted (chain inserts are not supported)')
        hp = h['pose']; Rh = R.from_euler('z', hp.get('yaw', 0.0))
        hpos = np.array(list(hp['xy']) + [hp.get('z', sup_z + hp.get('gap', 0.002))])
        p0, d0 = objasset.port(h, part, pname); m0, md = objasset.mate(a)
        pw, dw = Rh.apply(p0) + hpos, Rh.apply(d0)
        if abs(dw[2]) > 1e-6 or abs(md[2]) > 1e-6: raise ValueError('insert supports horizontal port / mate axes only')
        yaw = math.atan2(dw[1], dw[0]) - math.atan2(md[1], md[0]); Ra = R.from_euler('z', yaw)
        target = pw + dw * float(ins.get('depth', 0.0))
        pos = target - Ra.apply(m0)
        a['pose'] = {'xy': [float(pos[0]), float(pos[1])], 'z': float(pos[2]), 'yaw': float(yaw), 'inserted_into': ins['into']}


def _asset_world(a, sup_z):
    """(scipy Rotation, translation) of an asset frame in the world, from its (resolved) pose."""
    pz = a['pose'].get('z', sup_z + a['pose'].get('gap', 0.002))
    return R.from_euler('z', a['pose'].get('yaw', 0.0)), np.array(list(a['pose']['xy']) + [pz], float)


def _part_mesh_asset(a, part):
    """A rigid part's collision mesh in its asset frame (joints at zero)."""
    if a['type'] == 'object': return objasset.posed(a)[part]
    sx, sy, sz = a['size']; m = trimesh.creation.box(extents=[sx, sy, sz]); m.apply_translation([0, 0, sz / 2]); return m


def _cable_exit(by, to, toward_world, sup_z):
    """World (point on the part's surface, unit outward direction) where an attached cable leaves `to`."""
    base, _, part = to.partition('/'); a = by[base]; Ra, ta = _asset_world(a, sup_z)
    m = _part_mesh_asset(a, part); c = (m.bounds[0] + m.bounds[1]) / 2
    ex = a.get('cable_exit') if a['type'] == 'object' else None
    if ex and ex.get('part', part) == part:
        T = objasset.posed_tf(a, part, {q['name']: objasset.part_mesh(q) for q in a['parts']})
        pt = (T @ np.r_[ex['origin'], 1])[:3]; d = np.asarray(ex['axis'], float)
    else:
        if a['type'] == 'object' and a.get('mate'): d = -objasset.mate(a)[1]                      # back of a connector
        else:
            d = Ra.inv().apply(np.asarray(toward_world, float) - ta) - c; d[2] = 0.0              # face toward the cable
        d = d / np.linalg.norm(d)
        pt = c + d * float(((m.vertices - c) @ d).max())
    d = d / np.linalg.norm(d)
    return Ra.apply(pt) + ta, Ra.apply(d)


def _snap_cable(cab, by, sup_z, report):
    """Rewrite an attached cable's centreline (world) so each attached end starts at its part's cable exit."""
    r = float(cab.get('radius', 0.0018)); res = float(cab.get('res', 0.01))
    Rc, tc = _asset_world(cab, sup_z); pts = Rc.apply(cable.centerline(cab)) + tc
    table = sup_z + r + 0.0005
    for at in cab.get('attach', []):
        end = at.get('end', 'end'); seq = pts[::-1] if end == 'end' else pts
        E, d = _cable_exit(by, at['to'], seq[0], sup_z)
        gap = float(np.linalg.norm((seq[0] - E)[:2]))
        if gap > 0.05:
            raise ValueError(f"cable {cab['name']!r}: its {end} is {gap * 100:.1f} cm (horizontally) from where it leaves "
                             f"{at['to']!r}; trace the path so that end finishes next to the part")
        E = E + d * r                                                     # node one radius out: the cord's surface meets the face
        dh = np.array([d[0], d[1], 0.0]); dh = dh / np.linalg.norm(dh) if np.linalg.norm(dh) > 0.3 else d
        lead = max(0.008, 4 * r); L1 = E + dh * lead
        hd = np.linalg.norm(seq[:, :2] - E[:2], axis=1); i = int(np.argmax(hd > lead + 0.004)) if (hd > lead + 0.004).any() else len(seq)
        new = np.vstack([E, L1, seq[i:]])
        s_h = np.r_[0, np.cumsum(np.linalg.norm(np.diff(new[:, :2], axis=0), axis=1))]
        S = 0.03; ramp = np.clip((s_h - lead) / S, 0, 1)                   # straight lead, then ease down to the support
        z_end = np.maximum(new[:, 2], table)
        new[:, 2] = np.where(s_h <= lead, E[2], E[2] + (z_end - E[2]) * (1 - np.cos(np.pi * ramp)) / 2)
        report.append({'cable': cab['name'], 'end': end, 'to': at['to'], 'gap_before_mm': round(gap * 1000, 1),
                       'height_before_mm': round(float((seq[0][2] - E[2]) * 1000), 1), 'exit': np.round(E, 4).tolist(), 'direction': np.round(d, 3).tolist()})
        pts = new[::-1] if end == 'end' else new
    s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    n = max(2, int(math.ceil(s_[-1] / res)) + 1); sq = np.linspace(0, s_[-1], n)
    pts = np.c_[[np.interp(sq, s_, pts[:, k]) for k in range(3)]].T
    loc = Rc.inv().apply(pts - tc)
    return dict(cab, shape='path', path=np.round(loc, 6).tolist())


def _spawn_overlaps(assets, sup_z, tol=0.0005):
    """Rigid parts of different assets overlapping at spawn (an inserted connector may be a press fit, up to 0.3 mm),
    and cable centreline nodes inside a rigid part. Returns problem strings."""
    from .penetration import winding, dist_to_mesh
    by = {a['name']: a for a in assets}; solids = []
    for a in assets:
        if a['type'] not in ('object', 'rigid_box'): continue
        Ra, ta = _asset_world(a, sup_z)
        names = [p['name'] for p in a['parts']] if a['type'] == 'object' else ['']
        M = objasset.posed(a) if a['type'] == 'object' else {'': _part_mesh_asset(a, '')}
        for n in names:
            m = M[n].copy(); T = np.eye(4); T[:3, :3] = Ra.as_matrix(); T[:3, 3] = ta; m.apply_transform(T)
            solids.append((a['name'], f"{a['name']}/{n}" if n else a['name'], m))
    probs = []
    def depth(X, Y):
        lo, hi = Y.bounds[0] - tol, Y.bounds[1] + tol
        pts = np.vstack([X.vertices, X.sample(300, seed=0)]); pts = pts[np.all((pts > lo) & (pts < hi), 1)]
        if not len(pts): return 0.0
        ins = np.abs(winding(pts, Y.vertices, Y.faces)) > 0.5
        return float(dist_to_mesh(pts[ins], Y.vertices, Y.faces).max()) if ins.any() else 0.0
    for i in range(len(solids)):
        for j in range(i + 1, len(solids)):
            (a1, n1, m1), (a2, n2, m2) = solids[i], solids[j]
            if a1 == a2: continue
            pair = {a1, a2}; fit = any(((by[x].get('pose') or {}).get('inserted_into') or '').split('/')[0] in pair for x in pair)
            d = max(depth(m1, m2), depth(m2, m1))
            if d > (0.0003 + tol if fit else tol): probs.append(f"{n1} and {n2} overlap by {d * 1000:.1f} mm at spawn")
    for a in assets:
        if a['type'] != 'cable': continue
        Rc, tc = _asset_world(a, sup_z); c = Rc.apply(cable.centerline(a)) + tc; r = float(a.get('radius', 0.0018))
        for _, n, m in solids:
            lo, hi = m.bounds[0] - r, m.bounds[1] + r; sel = np.all((c > lo) & (c < hi), 1)
            if not sel.any(): continue
            ins = np.abs(winding(c[sel], m.vertices, m.faces)) > 0.5
            if ins.any(): probs.append(f"cable {a['name']!r}: {int(ins.sum())} centreline nodes inside {n} at spawn")
    return probs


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
    _resolve_inserts(assets, sup_z)
    by = {a['name']: a for a in assets}; attach_report = []
    for k, a in enumerate(assets):   # attached cable ends start where the cord leaves its part (no gap, right height)
        if a['type'] == 'cable' and a.get('attach'):
            for at in a['attach']:
                base, _, part = (at.get('to') or '').partition('/')
                if base not in by or (by[base]['type'] == 'object' and part not in [q['name'] for q in by[base]['parts']]) \
                        or by[base]['type'] not in ('object', 'rigid_box'):
                    raise ValueError(f"asset {a['name']!r}: attach.to must be a rigid_box asset or '<object>/<part>', got {at.get('to')!r}")
            assets[k] = by[a['name']] = _snap_cable(a, by, sup_z, attach_report)
    overlaps = _spawn_overlaps(assets, sup_z)
    if overlaps: raise ValueError('assets overlap at spawn:\n' + '\n'.join(overlaps))
    actors, constraints, overrides, tunables, probes, info = {}, {}, [], {}, [], {}
    for a in assets:
        n = a['name']; _check_asset(a, f'asset {n!r}')
        if 'pose' not in a or 'xy' not in a['pose']: raise ValueError(f'asset {n!r} needs pose.xy (and yaw) in the robot base frame')
        # a rigid asset's 'contact' is SuperDex ContactParams for its own parts; for cloth it is the cloth contact block
        sub = {'asset': {k: v for k, v in a.items() if k not in ('name', 'pose', 'material') and (k != 'contact' or a['type'] in RIGID_TYPES)},
               'material': a.get('material', spec.get('material', {})), 'contact': a.get('contact', spec.get('contact', {}))}
        d = out / 'obj' / n; d.mkdir(parents=True)
        try:
            r = BUILDERS[a['type']](sub, d)
        except ValueError as e:
            raise ValueError(f'asset {n!r}: {e}') from None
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
            if 'follows' in t: t['follows'] = f"{n}.{t['follows']}"
            tunables[f'{n}.{k}'] = t
        probes += [dict(p, target=f'obj/{n}' + p['target'][len('obj/obj'):]) if p['target'].startswith('obj/obj') else p for p in r.get('probes', [])]
        info[n] = dict(r.get('info', {}), type=a['type'])
    kinds = {x['name']: x['type'] for x in assets}
    parts_of = {x['name']: [q['name'] for q in x.get('parts', [])] for x in assets if x['type'] == 'object'}
    for a in assets:   # cable 'attach': cord end moulded into a rigid asset or an object part, joined where they are built
        for at in a.get('attach', []) if a['type'] == 'cable' else []:
            to = at.get('to'); base, _, part = (to or '').partition('/')
            ok = kinds.get(to) == 'rigid_box' or (kinds.get(base) == 'object' and part in parts_of.get(base, []))
            if not ok: raise ValueError(f"asset {a['name']!r}: attach.to must be a rigid_box asset or '<object>/<part>', got {to!r}")
            end = at.get('end', 'end')
            if end not in ('start', 'end'): raise ValueError(f"asset {a['name']!r}: attach.end must be 'start' or 'end'")
            nn = info[a['name']]['nodes']; node, elem = (0, 0) if end == 'start' else (nn - 1, nn - 2)
            constraints.setdefault('deformableNodeToRigid', []).append(
                {'deformableActor': a['name'], 'rigidActor': to, 'deformableNodeIndex': node, 'fixToDeformablePos': True,
                 'stiffness': at.get('stiffness', 1e6)})
            constraints.setdefault('rodElementRotationToRigid', []).append(
                {'rodActor': a['name'], 'rigidActor': to, 'elementIndex': elem, 'stiffness': at.get('rot_stiffness', 1e3)})
    actor_names = {x['name'] for lst in actors.values() for x in lst}
    actor_names |= {f"{x['name']}/{l['name']}" for x in actors.get('articulated', []) for l in x.get('links', [])}   # object parts
    for kind, lst in (spec.get('constraints') or {}).items():
        if kind in ASSIST_KINDS: raise ValueError(f'constraint {kind!r} holds an object to the world: that is an assist, not allowed')
        if kind not in CONSTRAINT_KINDS: raise ValueError(f'unknown constraint kind {kind!r}; one of {sorted(CONSTRAINT_KINDS)}')
        for c in lst:
            for f in CONSTRAINT_KINDS[kind]:
                if c.get(f) not in actor_names: raise ValueError(f'constraint {kind}.{f} = {c.get(f)!r} is not an actor; actors: {sorted(actor_names)}')
        constraints.setdefault(kind, []).extend(lst)
    prefab = {'_comment': f'{len(assets)} assets ({", ".join(names)}) generated by droid2superdex.', 'actors': actors}
    if constraints: prefab['constraints'] = constraints
    return {'prefab': prefab, 'overrides': overrides, 'tunables': tunables, 'probes': probes,
            'info': {'assets': info, **({'attachments': attach_report} if attach_report else {})}}


def build(ws: Workspace, spec: dict) -> Path:
    """Write the scene for `spec` into <episode>/sim/v_<name>/ and return that path."""
    out = ws.path('sim', f'v_{spec["name"]}')
    if out.exists():
        # an open file on NFS (the viewer, a probe) leaves .nfs placeholders that make rmtree fail with 'busy' /
        # 'not empty': move the old scene aside instead; the stale copy is removed on a later build
        old = out.with_name(f'.old_{out.name}_{int(time.time())}')
        try:
            shutil.rmtree(out)
        except OSError:
            out.rename(old)
    for stale in out.parent.glob('.old_v_*'):
        shutil.rmtree(stale, ignore_errors=True)
    (out / 'obj').mkdir(parents=True)
    json.dump(spec, open(out / 'spec.json', 'w'), indent=1)
    base = support(spec, out); json.dump(base, open(out / 'base.mochi_scene', 'w'), indent=1)
    robot(spec, out)
    (out / '.superdex_root').write_text(json.dumps({'@bots': str(config.ASSETS / 'bots'), '@prefabs': str(config.ASSETS / 'prefabs')}))
    multi = is_multi(spec)
    none = not multi and spec['asset']['type'] == 'none'          # bot-only replay (no object)
    if 'contact' in spec and not any(a.get('type') in CLOTH_TYPES for a in asset_list(spec)):
        raise ValueError("spec-level 'contact' is the cloth contact block and this scene has no cloth: put rigid contact "
                         "parameters on the asset ('contact'), an object part ('parts[].contact') or the robot fingers ('robot.contact')")
    bad = sorted(set(spec.get('robot', {})) - {'mu_pad', 'grip_effort', 'mount_rot_deg', 'contact'})
    if bad: raise ValueError(f"unknown robot keys {bad}; valid: mu_pad, grip_effort, mount_rot_deg, contact")
    if not multi and (spec.get('constraints') or spec.get('asset', {}).get('attach')):
        raise ValueError("'constraints' and cable 'attach' join assets: use a multi-asset spec ('assets': [...])")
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
    if not none:
        check_with_tuner(out)
        if multi: json.dump(spec, open(out / 'spec_resolved.json', 'w'), indent=1)   # inserts posed, cables snapped
        from . import preview
        pv = preview.scene_previews(spec, out)
        if pv:
            info = json.loads((out / 'obj/info.json').read_text()); info['previews'] = pv
            json.dump(info, open(out / 'obj/info.json', 'w'), indent=1)
    return out


def check_with_tuner(out: Path):
    """Load the built scene with `superdex_asset_tuner describe` and fail on any load error or schema warning.
    SuperDex's JSON loader only *warns* about unknown fields and drops them, so a misspelt constraint or material
    key would otherwise silently vanish from the simulation."""
    import subprocess
    r = subprocess.run([str(config.TUNER), 'describe', str(out / 'replay.superdex_tuner')], capture_output=True, text=True, timeout=600)
    log = (r.stderr or '') + ('' if r.returncode == 0 else r.stdout or '')
    bad = [ln.strip() for ln in log.splitlines() if 'Unknown field' in ln or '[ERROR]' in ln or ln.startswith('superdex_asset_tuner:')]
    if r.returncode != 0 or bad:
        raise ValueError(f'SuperDex rejected the built scene {out.name}:\n' + '\n'.join(bad[:12] or [log[-1500:]]))
