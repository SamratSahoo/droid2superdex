"""Any rigid or articulated object, described as parts joined by joints (a SuperDex articulated actor).

asset params: {"type": "object", "category": "wall_charger",          (free text; used to pick probe defaults)
  "parts": [
    {"name": "body", "shape": "rounded_box", "size": [0.03, 0.03, 0.03], "radius": 0.004,
     "color": [0.95, 0.95, 0.95], "density": 1100, "mu": 0.5,
     "cut": [{"shape": "box", "size": [0.012, 0.007, 0.004], "offset": [0.015, 0, 0.012]}]},      (a port / socket)
    {"name": "prong_l", "parent": "body", "shape": "box", "size": [0.016, 0.0016, 0.006], "offset": [0.008, 0, 0.003],
     "color": "#c8c8cc", "density": 8500,
     "joint": {"type": "revolute", "origin": [-0.011, -0.006, 0.03], "axis": [0, -1, 0], "range": [0, 90],
               "friction": 0.002, "damping": 0.0005}}],
  "fixed_to_world": false}

Part shapes (metres; each built around its own frame, then moved by "offset" [x, y, z] and "rpy" [deg]):
  box {size}, rounded_box {size, radius}, cylinder {radius, height}, capsule {radius, height}, sphere {radius},
  extrude {profile: [[x, y], ...], height}  (profile in the part's xy plane, extruded along +z),
  lathe {profile: [[r, z], ...]}             (revolved about the part's z axis),
  mesh {file, scale}                          (a supplied OBJ / STL / GLB)
"cut": shapes subtracted from the part (same keys), for ports, sockets, holes, recesses.
"ports": [{"name", "origin" (mouth centre, part frame), "axis" (into the cavity)}] on a part marks where a connector fits.
"mate": {"part", "origin" (tip centre, part frame), "axis" (insertion direction)} on a connector object lets a scene
place it into a port: asset pose {"insert": {"into": "<asset>/<part>/<port>", "depth": m}}. Whether it stays in is
physics: make the connector a little larger than the port (0.05-0.2 mm) so contact and friction hold it.
Joints: the part's frame sits at joint.origin in its parent's frame. Types: "fixed", "revolute" (range in degrees,
friction N m), "prismatic" (range in metres, friction N), "free" (another loose body). The joint turns or slides
about `axis` (a direction in the parent frame); positive values follow the right-hand rule about it.
"end_dir": [x, y, z] (optional) is where the part should point at the top of its range (e.g. [0, 0, 1] for a prong
that stands up when unfolded); the build fails if it does not, and says whether reversing the axis fixes it.
Every build sweeps each joint over its range: if a moving part goes more than 0.5 mm into another part (beyond any
overlap it already has at zero) or below the surface the object rests on, the build fails with the joint, angle,
depth and whether the reversed axis is clear. Fix the axis, the hinge origin, or cut a recess for a folding part.
The build info lists, per joint, where the part points at each end of its range: check that against the video.
The root part (no parent) has a free joint: the object can be picked up, pushed and tipped. "fixed_to_world": true
welds it to the world instead (only for furniture that does not move in the episode).

Collision: every part collides through an SDF of its own triangle mesh (cuts included), subdivided to <= 1.5 mm
edges so the SDF resolves features such as a port. Mass and inertia follow from the shape and density (or "mass").
Contact: "mu" sets a part's friction. "contact" on a part (or on the asset, for all parts) sets any SuperDex
ContactParams field (CONTACT_KEYS below, e.g. penaltyCoefficient, penaltySmoothingHalfDistance); unknown keys are an
error. How deep the robot's fingers sit in a gripped part is set by the fingers' contact (robot.contact), not the part's.
"""
import json, math, numpy as np, trimesh
from scipy.spatial.transform import Rotation as R

MAX_EDGE = 0.0015


def _color(c):
    if c is None: return [0.7, 0.7, 0.72]
    if isinstance(c, str):
        c = c.lstrip('#'); return [int(c[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return [float(x) for x in c[:3]]


def shape_mesh(s):
    """trimesh.Trimesh for one shape dict, in the part frame (offset / rpy applied)."""
    k = s.get('shape', 'box')
    if k == 'box':
        m = trimesh.creation.box(extents=s['size'])
    elif k == 'rounded_box':
        sx, sy, sz = s['size']; r = min(float(s.get('radius', 0.1 * min(s['size']))), 0.499 * min(s['size']))
        ball = trimesh.creation.icosphere(subdivisions=2, radius=r); pts = []
        for cx in (-1, 1):
            for cy in (-1, 1):
                for cz in (-1, 1): pts.append(ball.vertices + [cx * (sx / 2 - r), cy * (sy / 2 - r), cz * (sz / 2 - r)])
        m = trimesh.convex.convex_hull(np.vstack(pts))
    elif k == 'cylinder':
        m = trimesh.creation.cylinder(radius=s['radius'], height=s['height'], sections=s.get('sections', 32))
    elif k == 'capsule':
        m = trimesh.creation.capsule(radius=s['radius'], height=s['height'], count=[16, 16])
    elif k == 'sphere':
        m = trimesh.creation.icosphere(subdivisions=3, radius=s['radius'])
    elif k == 'extrude':
        from shapely.geometry import Polygon
        m = trimesh.creation.extrude_polygon(Polygon(s['profile']), s['height'])
    elif k == 'lathe':
        m = trimesh.creation.revolve(np.asarray(s['profile'], float), sections=s.get('sections', 48))
    elif k == 'mesh':
        m = trimesh.load(s['file'], force='mesh'); m.apply_scale(s.get('scale', 1.0))
    else:
        raise ValueError(f"part shape must be box, rounded_box, cylinder, capsule, sphere, extrude, lathe or mesh, not {k!r}")
    T = np.eye(4); T[:3, :3] = R.from_euler('xyz', s.get('rpy', [0, 0, 0]), degrees=True).as_matrix(); T[:3, 3] = s.get('offset', [0, 0, 0])
    m.apply_transform(T)
    return m


def part_mesh(p):
    m = shape_mesh(p)
    for c in p.get('cut', []):
        m = m.difference(shape_mesh(c))
    if not m.is_watertight: raise ValueError(f"part {p['name']!r}: its mesh is not closed after cuts (check the cut shapes)")
    return m


def _align_x(axis):
    """Rotation taking +x to `axis` (the joint moves about / along its own x)."""
    a = np.asarray(axis, float); a /= np.linalg.norm(a)
    if np.allclose(a, [1, 0, 0]): return R.identity()
    if np.allclose(a, [-1, 0, 0]): return R.from_euler('z', 180, degrees=True)
    v = np.cross([1, 0, 0], a); return R.from_rotvec(v / np.linalg.norm(v) * math.acos(np.clip(a[0], -1, 1)))


def _tf(rot, t):
    return {'rotation': rot.as_quat().tolist(), 'translation': [float(x) for x in t]}


def frames(a):
    """Asset-frame position of every part's frame with all joints at zero (joint frames keep the parent's
    orientation, see build), plus the root lift that puts the object on z = 0."""
    parts = {p['name']: p for p in a['parts']}; root = [p for p in a['parts'] if not p.get('parent')][0]
    lift = -float(part_mesh(root).bounds[0, 2]); out = {}
    def pos(n):
        if n in out: return out[n]
        p = parts[n]
        out[n] = np.array([0, 0, lift]) if not p.get('parent') else pos(p['parent']) + np.asarray(p.get('joint', {}).get('origin', [0, 0, 0]), float)
        return out[n]
    for n in parts: pos(n)
    return out


def port(a, part, name):
    """(mouth point, unit direction into the cavity) of a named port, in the asset frame."""
    p = next((q for q in a['parts'] if q['name'] == part), None)
    if p is None: raise ValueError(f'no part {part!r}')
    pt = next((q for q in p.get('ports', []) if q['name'] == name), None)
    if pt is None: raise ValueError(f"part {part!r} has no port {name!r}; ports: {[q['name'] for q in p.get('ports', [])]}")
    d = np.asarray(pt['axis'], float); return frames(a)[part] + np.asarray(pt['origin'], float), d / np.linalg.norm(d)


def mate(a):
    """(tip point, unit insertion direction) of an object that plugs into a port, in its asset frame."""
    m = a.get('mate')
    if not m: raise ValueError('this object has no "mate" (part, origin, axis): it cannot be inserted into a port')
    d = np.asarray(m['axis'], float); return frames(a)[m['part']] + np.asarray(m['origin'], float), d / np.linalg.norm(d)


def joint_name(p):
    return (p.get('joint') or {}).get('name', f"{p['name']}_joint")


def _joint_range(jd):
    jt = jd.get('type', 'fixed').lower(); lo, hi = jd.get('range', [0, 90] if jt == 'revolute' else [0, 0.01])
    return (math.radians(lo), math.radians(hi)) if jt == 'revolute' else (float(lo), float(hi))


def posed(a, q=None, meshes=None, flip=()):
    """Asset-frame meshes of every part with movable joints at q ({joint name: rad or m}, default 0). Joints in
    `flip` use the reversed axis (for diagnosis)."""
    q = q or {}; parts = {p['name']: p for p in a['parts']}
    meshes = meshes or {n: part_mesh(p) for n, p in parts.items()}
    root = [p for p in a['parts'] if not p.get('parent')][0]; lift = -float(meshes[root['name']].bounds[0, 2]); T = {}
    def tf(n):
        if n in T: return T[n]
        p = parts[n]
        if not p.get('parent'):
            M = np.eye(4); M[2, 3] = lift; T[n] = M; return M
        jd = p.get('joint', {'type': 'fixed'}); jt = jd.get('type', 'fixed').lower(); J = np.eye(4); J[:3, 3] = jd.get('origin', [0, 0, 0])
        v = q.get(joint_name(p), 0.0); ax = np.asarray(jd.get('axis', [1, 0, 0]), float); ax /= np.linalg.norm(ax)
        if joint_name(p) in flip: ax = -ax
        K = np.eye(4)
        if jt == 'revolute': K[:3, :3] = R.from_rotvec(ax * v).as_matrix()
        elif jt == 'prismatic': K[:3, 3] = ax * v
        T[n] = tf(p['parent']) @ J @ K; return T[n]
    return {n: meshes[n].copy().apply_transform(tf(n)) for n in parts}


def _subtree(a, n):
    kids = [p['name'] for p in a['parts'] if p.get('parent') == n]
    return [n] + [k for c in kids for k in _subtree(a, c)]


DIRS = {'+x': (1, 0, 0), '-x': (-1, 0, 0), '+y': (0, 1, 0), '-y': (0, -1, 0), 'up (+z)': (0, 0, 1), 'down (-z)': (0, 0, -1)}


def _dir_words(v):
    v = np.asarray(v, float); v = v / (np.linalg.norm(v) + 1e-12)
    k = max(DIRS, key=lambda d: float(np.dot(v, DIRS[d]))); return k if np.dot(v, DIRS[k]) > 0.9 else f"{k}-ish {np.round(v, 2).tolist()}"


def _overlap(A, B, tol):
    """Deepest point of mesh A inside closed mesh B and of B inside A (m), 0 if none beyond tol."""
    from ..penetration import winding, dist_to_mesh
    best = 0.0
    for X, Y in ((A, B), (B, A)):
        lo, hi = Y.bounds[0] - tol, Y.bounds[1] + tol
        pts = np.vstack([X.vertices, X.sample(400, seed=0) if hasattr(X, 'sample') else X.vertices])
        pts = pts[np.all((pts > lo) & (pts < hi), 1)]
        if not len(pts): continue
        ins = np.zeros(len(pts), bool)
        for i in range(0, len(pts), 512): ins[i:i + 512] = np.abs(winding(pts[i:i + 512], Y.vertices, Y.faces)) > 0.5
        if ins.any(): best = max(best, float(dist_to_mesh(pts[ins], Y.vertices, Y.faces).max()))
    return best


def check_joints(a, meshes, tol=0.0005, n=7):
    """Sweep every movable joint over its range (others at 0) and check the moving parts against every other part of
    the object and against the surface it rests on (z = 0 of the asset frame). Overlap already present at zero (a
    hinge pin seated in its parent) is allowed; any extra beyond `tol` is an error. Returns {joint: description} and
    a list of problems; for a problem, also says whether the reversed axis would be clear."""
    parts = {p['name']: p for p in a['parts']}; out, problems = {}, []
    base = posed(a, {}, meshes)
    for p in a['parts']:
        jd = p.get('joint') or {}; jt = jd.get('type', 'fixed').lower()
        if not p.get('parent') or jt not in ('revolute', 'prismatic'): continue
        jn = joint_name(p); lo, hi = _joint_range(jd); moving = _subtree(a, p['name']); others = [o for o in parts if o not in moving]
        joint_point = lambda: (posed_tf(a, p['parent'], meshes) @ np.r_[jd.get('origin', [0, 0, 0]), 1])[:3]
        d0 = {(c, o): _overlap(base[c], base[o], tol) for c in moving for o in others}   # designed-in overlap at zero
        def run(flip):
            bad = []
            for v in np.linspace(lo, hi, n):
                M = posed(a, {jn: v}, meshes, flip=(jn,) if flip else ())
                for c in moving:
                    for o in others:
                        d = _overlap(M[c], M[o], tol)
                        if d - d0[(c, o)] > tol: bad.append((v, c, o, d))
                    below = -float(M[c].vertices[:, 2].min())
                    below0 = -float(base[c].vertices[:, 2].min())
                    if below > tol and below - max(below0, 0) > tol: bad.append((v, c, 'the surface it rests on', below))
            return bad
        def ends(flip):
            jp = joint_point(); res = []
            for v in (lo, hi):
                M = posed(a, {jn: v}, meshes, flip=(jn,) if flip else ()); res.append(_dir_words(M[p['name']].centroid - jp))
            return res
        bad = run(False); at_lo, at_hi = ends(False)
        unit = (lambda v: f'{math.degrees(v):.0f} deg') if jt == 'revolute' else (lambda v: f'{v * 1000:.1f} mm')
        desc = {'type': jt, 'part': p['name'], 'range': [unit(lo), unit(hi)], f'points at {unit(lo)}': at_lo, f'points at {unit(hi)}': at_hi}
        want = jd.get('end_dir')
        if want is not None:
            fl = ends(True)[1]; ok = lambda w: np.dot(np.asarray(DIRS.get(w.split('-ish')[0], (0, 0, 0)), float), np.asarray(want, float) / np.linalg.norm(want)) > 0.7
            desc['end_dir'] = _dir_words(want)
            if not ok(at_hi):
                problems.append(f"joint {jn}: at {unit(hi)} {p['name']} points {at_hi}, but end_dir asks for {_dir_words(want)}"
                                + (" - reverse the joint axis" if ok(fl) else " - neither axis sign does that: check the axis direction"))
        if bad:
            v, c, o, d = max(bad, key=lambda b: b[3])
            msg = (f"joint {jn}: at {unit(v)} part {c} goes {d * 1000:.1f} mm into {o} "
                   f"(it points {at_lo} at {unit(lo)} and {at_hi} at {unit(hi)})")
            clear_flipped = not run(True)
            msg += (" - the reversed axis is clear over the whole range: reverse the axis if the real part moves that way"
                    if clear_flipped else " - the reversed axis collides too: check the axis direction, the hinge origin, or cut a recess (slot) for the folded part")
            problems.append(msg); desc['sweep'] = 'COLLIDES'
        else:
            desc['sweep'] = 'clear'
        out[jn] = desc
    return out, problems


def posed_tf(a, name, meshes):
    """4x4 asset-frame transform of a part's frame with all joints at zero."""
    parts = {p['name']: p for p in a['parts']}; root = [p for p in a['parts'] if not p.get('parent')][0]
    lift = -float(meshes[root['name']].bounds[0, 2])
    def tf(n):
        p = parts[n]
        if not p.get('parent'):
            M = np.eye(4); M[2, 3] = lift; return M
        J = np.eye(4); J[:3, 3] = (p.get('joint') or {}).get('origin', [0, 0, 0]); return tf(p['parent']) @ J
    return tf(name)


# SuperDex ContactParams fields (mochi_core/contact/contact_params.h). Anything else is refused rather than silently ignored.
RIGID_CONTACT = {}   # set from the contact-depth experiments below
CONTACT_KEYS = ('penaltyCoefficient', 'penaltySmoothingHalfDistance', 'penaltyThresholdDefault', 'penaltyThresholdExtraPadding',
                'collidingPenaltyThresholdPadding', 'frictionWithColliderNormal', 'maxAlignmentNormals', 'alignmentSmoothingFraction',
                'viscousFrictionCoefficient', 'coulombFrictionCoefficient', 'preferElastoPlasticFriction', 'frictionFalloffVel',
                'preslidingDisplacement', 'normalViscousDampingCoefficient', 'distanceErrorBound', 'objScale', 'collidingPenaltyLengthScale')


def check_contact(c: dict, where: str) -> dict:
    bad = sorted(set(c) - set(CONTACT_KEYS))
    if bad: raise ValueError(f'{where}: unknown contact keys {bad}; valid keys: {list(CONTACT_KEYS)}')
    return dict(c)


def contact_block(p: dict, a: dict) -> dict:
    """Link contact for a part: rigid-contact defaults, then the asset's 'contact', then the part's; 'mu' sets friction."""
    c = dict(RIGID_CONTACT); c.update(check_contact(a.get('contact', {}), f"asset {a.get('name')}"))
    c.update(check_contact(p.get('contact', {}), f"part {p.get('name')}")); c.setdefault('coulombFrictionCoefficient', float(p.get('mu', 0.5)))
    if 'mu' in p: c['coulombFrictionCoefficient'] = float(p['mu'])
    return c


def build(spec, objdir):
    from ..scene import save_glb
    a = spec['asset']; parts = a['parts']; names = [p['name'] for p in parts]
    if len(set(names)) != len(names) or any(not n or '/' in n or '.' in n for n in names):
        raise ValueError(f'object parts need unique names without "/" or ".": {names}')
    roots = [p for p in parts if not p.get('parent')]
    if len(roots) != 1: raise ValueError(f'an object needs exactly one root part (no parent); got {[p["name"] for p in roots]}')
    order = []; todo = list(parts)
    while todo:   # parents before children
        nxt = [p for p in todo if not p.get('parent') or p['parent'] in [q['name'] for q in order]]
        if not nxt: raise ValueError(f'parts with unknown or cyclic parents: {[p["name"] for p in todo]}')
        order += nxt; todo = [p for p in todo if p not in nxt]
    (objdir / 'render').mkdir(exist_ok=True); (objdir / 'collision').mkdir(exist_ok=True)
    meshes = {p['name']: part_mesh(p) for p in order}
    motion, problems = check_joints(a, meshes)       # sweep every joint: no part through another or the support
    if problems: raise ValueError("articulation check failed:\n" + '\n'.join(problems))
    lift = -float(meshes[roots[0]['name']].bounds[0, 2])           # root rests on z = 0 of the asset frame
    joints, links, tun, ov, probes, info_parts, info_joints = [], [], {}, [], [], {}, {}
    P = 'actors.articulated[name=obj]'
    def tunable(key, path, value, lo, hi, log):
        tun[key] = {'index': len(ov), 'path': f'{P}.{path}', 'value': value, 'lo': lo, 'hi': hi, 'log': log}
        ov.append({'path': tun[key]['path'], 'value': json.dumps(value)})
    for i, p in enumerate(order):
        n = p['name']; m = meshes[n]
        save_glb(m, objdir / 'render' / f'{n}.glb', _color(p.get('color')))
        c = m.copy()
        c = c.subdivide_to_size(MAX_EDGE) if hasattr(c, 'subdivide_to_size') else trimesh.Trimesh(*trimesh.remesh.subdivide_to_size(c.vertices, c.faces, MAX_EDGE))
        json.dump({'element_size': 3, 'coordinates': np.round(c.vertices, 7).ravel().tolist(), 'connectivity': c.faces.ravel().tolist()},
                  open(objdir / 'collision' / f'{n}.mochi.json', 'w'))
        vol = float(m.volume); dens = float(p['mass']) / vol if 'mass' in p else float(p.get('density', 1000.0))
        link = {'name': n, 'parentLink': -1 if not p.get('parent') else [q['name'] for q in order].index(p['parent']),
                'colliderType': 'Sdf', 'density': dens, 'shape': f'./collision/{n}.mochi.json', 'renderModel': f'./render/{n}.glb',
                'contact': contact_block(p, a)}
        if not p.get('parent'):
            j = {'name': f'{n}_joint', 'type': 'Hard' if a.get('fixed_to_world') else 'Free'}
            link['parentJointFromLink'] = {'translation': [0, 0, lift]}
        else:
            jd = p.get('joint', {'type': 'fixed'}); jt = jd.get('type', 'fixed').lower()
            Rx = _align_x(jd.get('axis', [1, 0, 0]))
            j = {'name': jd.get('name', f'{n}_joint'), 'type': {'fixed': 'Hard', 'revolute': 'Revolute', 'prismatic': 'Prismatic', 'free': 'Free'}[jt],
                 'parentLinkFromJoint': _tf(Rx, jd.get('origin', [0, 0, 0]))}
            link['parentJointFromLink'] = _tf(Rx.inv(), [0, 0, 0])   # the part keeps its own (parent-aligned) frame
            if jt in ('revolute', 'prismatic'):
                lo, hi = jd.get('range', [0, 90] if jt == 'revolute' else [0, 0.01])
                if jt == 'revolute': lo, hi = math.radians(lo), math.radians(hi)
                j.update({'axis': [1, 0, 0], 'minLimit': [lo, 0, 0], 'maxLimit': [hi, 0, 0],
                          'friction': {'coulomb': float(jd.get('friction', 0.0)), 'viscous': float(jd.get('damping', 0.0))},
                          'limitStiffness': float(jd.get('limit_stiffness', 100.0)), 'limitDamping': float(jd.get('limit_damping', 1.0))})
                tunable(f"{j['name']}.friction", f"joints[name={j['name']}].friction.coulomb", float(jd.get('friction', 0.0)),
                        0.0, 10 * max(1e-4, float(jd.get('friction', 0.0))), False)
                probes.append({'kind': 'JointState', 'target': f"obj/obj/{j['name']}"})
                info_joints[j['name']] = {'type': jt, 'part': n, 'parent': p['parent'], 'range': [lo, hi],
                                          'units': 'rad' if jt == 'revolute' else 'm', 'motion': motion.get(j['name'])}
        joints.append(j); links.append(link)
        tunable(f'{n}.density', f'links[name={n}].density', dens, dens / 4, dens * 4, True)
        tunable(f'{n}.mu', f'links[name={n}].contact.coulombFrictionCoefficient', float(p.get('mu', 0.5)), 0.05, 1.5, False)
        probes.append({'kind': 'BodyPose', 'target': f'obj/obj/{n}'})
        info_parts[n] = {'mass': round(vol * dens, 5), 'volume_cm3': round(vol * 1e6, 3), 'color': _color(p.get('color')),
                         'bounds': np.round(m.bounds, 4).tolist(), 'parent': p.get('parent')}
    prefab = {'_comment': f'{a.get("category", "object")}: {len(parts)} parts, {len(info_joints)} movable joints (droid2superdex object).',
              'actors': {'articulated': [{'name': 'obj', 'joints': joints, 'links': links}]}}
    return {'prefab': prefab, 'overrides': ov, 'tunables': tun, 'probes': probes,
            'info': {'kind': 'articulated', 'category': a.get('category', 'object'), 'parts': info_parts, 'joints': info_joints,
                     'mass': round(sum(v['mass'] for v in info_parts.values()), 5)}}
