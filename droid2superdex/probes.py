"""Realism probes: standard textile tests run in SuperDex on a tuned cloth asset's material.

Matching one video leaves some parameters weakly determined (a towel lying flat says little about how it hangs).
These probes put the asset's material through the bench tests a textile lab would use and compare the results with
typical ranges for real fabrics of that kind:

  cantilever  bending length c (ASTM D1388: overhang at which the tip line reaches 41.5 deg = 2c) and flexural
              rigidity G = w c^3 (w = weight per area)
  stretch     strain of a 5 cm wide strip under a 1 N pull (in-plane stiffness)
  hang        the asset held by one corner: sag of the hanging diagonal (stretch under its own weight)
  drape       Cusick drape coefficient: 30 cm disc of fabric on an 18 cm pedestal, DC = (A_proj - A_disk) / (A_cloth - A_disk)
  slide       tilt-to-slide angle of a 15 cm square on the support surface -> effective static friction tan(theta)

All run in superdex.physics (the engine the tuner uses) with the asset's shell material, Z-up gravity.
"""
import hashlib, json, math, tempfile, time
from pathlib import Path
import numpy as np

# Approximate ranges for real fabrics. Sources: textile handbooks / Kawabata-Peirce style measurements; they vary
# with weight, weave and direction, so treat them as bands, not targets.
REFERENCE = {
    'towel': {'bending_length_cm': (2.5, 5.0), 'stretch_pct_1N_5cm': (1.0, 8.0), 'hang_sag_pct': (0.0, 3.0),
              'drape_coefficient': (0.55, 0.85), 'slide_mu': (0.4, 0.9)},
    'tshirt': {'bending_length_cm': (1.2, 2.8), 'stretch_pct_1N_5cm': (3.0, 25.0), 'hang_sag_pct': (0.0, 6.0),
               'drape_coefficient': (0.25, 0.5), 'slide_mu': (0.3, 0.7)},
}
LABELS = {'bending_length_cm': 'Bending length (cm)', 'stretch_pct_1N_5cm': 'Stretch at 1 N per 5 cm (%)', 'hang_sag_pct': 'Sag hung by a corner (%)',
          'drape_coefficient': 'Drape coefficient', 'slide_mu': 'Tilt-to-slide friction'}


# Second objective next to IoU: how far the material sits outside the real-fabric bands, in band widths.
# Positive ranges use log distance (a factor of 2 too stiff counts the same whatever the units); ranges starting at
# 0 use linear distance. 0 = every probe in band.
REALISM_WEIGHT = 0.1   # objective = IoU - REALISM_WEIGHT * penalty: one band width outside costs 0.1 IoU


def _out_of_band(v, lo, hi):
    if v is None: return 1.0
    if lo > 0 and v > 0:
        return max(math.log(lo / v), math.log(v / hi), 0.0) / math.log(hi / lo)
    return max(lo - v, v - hi, 0.0) / (hi - lo)


def penalty(summary) -> float:
    return round(sum(_out_of_band(r.get('value'), r['lo'], r['hi']) for r in summary if r.get('lo') is not None and r.get('hi') is not None), 3)   # rows without a range carry no penalty


def _cloth(simdir, values, asset):
    """(single-asset spec, values) of the cloth asset to probe; `asset` names it in a multi-asset scene."""
    from .scene import cloth_assets
    spec = json.loads((Path(simdir) / 'spec.json').read_text()); cl = cloth_assets(spec, values)
    if not cl: raise ValueError('this scene has no cloth asset to probe')
    if asset is None:
        if len(cl) > 1: raise ValueError(f'several cloth assets ({[c[0] for c in cl]}): pass asset=<name>')
        asset = cl[0][0]
    hit = [c for c in cl if c[0] == asset]
    if not hit: raise ValueError(f'no cloth asset named {asset!r}; cloth assets: {[c[0] for c in cl]}')
    return hit[0]


def material_key(simdir: Path, values: dict = None, asset: str = None) -> str:
    """Identity of what the probes measure: shell material + cloth friction + support friction (+ asset kind)."""
    _, spec, vals = _cloth(simdir, values, asset); m = _material(spec, vals)
    return _key(m, spec.get('support', {}).get('mu', 1.25), _kind(spec))


def _kind(spec):
    return 'tshirt' if spec['asset']['type'] == 'tshirt' else 'towel'


def _key(m, support_mu, kind):
    d = {k: float(f'{float(m[k]):.6g}') for k in ('mu_m', 'lam', 'bend', 'bend_ratio', 'area_density', 'damping', 'mu')}
    d['support_mu'] = float(f'{float(support_mu):.3g}'); d['kind'] = kind   # 3 s.f.: older results only keep it via a rounded pair mu
    return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]


def stored_key(r: dict):
    """Key of a saved probe result (older files lack it: support mu is recovered from the slide test's pair mu)."""
    if r.get('key'): return r['key']
    m = r.get('material'); sl = r.get('slide') or {}
    if not m or not sl.get('pair_mu_set'): return None
    return _key(m, sl['pair_mu_set'] ** 2 / m['mu'], r.get('kind', 'towel'))


def cached(probe_dir: Path, key: str):
    """(name, result) of the newest saved probe run for this material key, or (None, None)."""
    best = (None, None)
    for f in sorted(Path(probe_dir).glob('*.json'), key=lambda f: f.stat().st_mtime) if Path(probe_dir).exists() else []:
        try: r = json.loads(f.read_text())
        except Exception: continue
        if stored_key(r) == key and r.get('summary'): best = (f.stem, r)
    return best


def _sdp():
    import superdex.physics as sdp
    from .viewer import sim as V
    V._init(); return sdp


def _material(spec, values):
    m = {'mu_m': 120.0, 'lam': 120.0, 'bend': 1e-5, 'bend_ratio': 3.5, 'area_density': 0.3, 'damping': 0.01, 'mu': 0.8}
    m.update(spec.get('material', {})); m.update({k: float(v) for k, v in (values or {}).items() if k in m})
    return m


def _scene(sdp, gravity=(0, 0, -9.81), iters=6):
    s = sdp.create_scene('probe'); s.set_gravity(list(gravity))
    sp = s.get_solver_params(); sp.non_linear_solver.max_iter = iters
    sp.linear_solver.verbosity = sdp.VerbosityLevel.ERROR; sp.non_linear_solver.verbosity = sdp.VerbosityLevel.ERROR
    s.set_solver_params(sp); return s


def _shell(sdp, scene, nodes, tris, m, tmp: Path, name='cloth', contact=False, mass_damping=0.0, pc_radius=0.002):
    f = tmp / f'{name}.mochi.json'
    f.write_text(json.dumps({'element_size': 3, 'coordinates': np.round(nodes, 7).ravel().tolist(), 'connectivity': np.asarray(tris).ravel().tolist()}))
    p = sdp.experimental.ShellActorParams(); p.name = name; p.shape = sdp.load_shape_from_file(str(f))
    mm = p.material; mm.membrane_mu, mm.membrane_lambda = m['mu_m'], m['lam']
    mm.bending_alpha, mm.bending_beta, mm.density = m['bend'], m['bend'] * m['bend_ratio'], m['area_density']
    mm.stiffness_damping_coefficient = m['damping']; mm.mass_damping_coefficient = mass_damping; p.material = mm
    pc = p.point_cloud_collider; pc.radius = pc_radius; pc.self_contact = bool(contact); p.point_cloud_collider = pc
    ct = p.contact; ct.coulomb_friction_coefficient = m['mu']; p.contact = ct
    if not contact: p.collider_type = sdp.ColliderType.NONE
    a = sdp.experimental.create_shell_actor(scene, p); a.register_query(sdp.QueryType.NODE_POSITIONS); scene.step(0.0)
    return a


def _x(a):
    return np.asarray(a.get_node_positions_local(), float).reshape(-1, 3)


def _strip(L, W, h):
    nx, ny = max(2, int(round(L / h))), max(2, int(round(W / h)))
    X, Y = np.meshgrid(np.linspace(0, L, nx + 1), np.linspace(-W / 2, W / 2, ny + 1), indexing='ij')
    P = np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)]; T = []; idx = lambda i, j: i * (ny + 1) + j
    for i in range(nx):
        for j in range(ny):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            T += [[a, b, c], [a, c, d]] if (i + j) % 2 == 0 else [[a, b, d], [b, c, d]]
    return P, np.asarray(T)


def _disc(R, h):
    """Unstructured-ish disc mesh: rings of nodes, triangulated by Delaunay."""
    from scipy.spatial import Delaunay
    pts = [[0.0, 0.0]]
    for r in np.arange(h, R + 1e-9, h):
        n = max(6, int(round(2 * np.pi * r / h)))
        a = np.linspace(0, 2 * np.pi, n, endpoint=False) + (r / h) * 0.37
        pts += np.c_[r * np.cos(a), r * np.sin(a)].tolist()
    P = np.asarray(pts); T = Delaunay(P).simplices
    return np.c_[P, np.zeros(len(P))], T


def _settle(scene, a, seconds, dt, tol=2e-5, min_s=1.5, still=50):
    """Step until every node moves < tol per step for `still` consecutive steps (after min_s), or `seconds` pass."""
    prev = _x(a); n = int(seconds / dt); quiet = 0
    for k in range(n):
        scene.step(dt); x = _x(a)
        quiet = quiet + 1 if np.abs(x - prev).max() < tol else 0
        if k * dt > min_s and quiet >= still: break
        prev = x
    return _x(a)


# ------------------------------------------------------------------------------------------------- probes
def cantilever(m, overhangs=(0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.13), dt=0.002):
    """Clamped strip (2.5 cm wide) with free overhang L; tip-line angle vs L -> overhang at 41.5 deg = 2c."""
    sdp = _sdp(); rows = []
    with tempfile.TemporaryDirectory() as td:
        for L in overhangs:
            clamp = 0.02; P, T = _strip(clamp + L, 0.025, 0.004)
            sc = _scene(sdp); a = _shell(sdp, sc, P, T, m, Path(td), mass_damping=15.0)
            fix = np.nonzero(P[:, 0] <= clamp + 1e-9)[0]
            a.add_boundary_condition_nodes_world_permanent(fix.tolist(), P[fix].ravel().tolist())
            x = _settle(sc, a, 8.0, dt, tol=2e-7, min_s=2.0)
            tip = x[P[:, 0] >= P[:, 0].max() - 1e-9].mean(0)
            ang = math.degrees(math.atan2(-tip[2], max(1e-6, tip[0] - clamp)))
            rows.append({'overhang_cm': round(L * 100, 1), 'tip_angle_deg': round(ang, 1), 'tip_drop_cm': round(-tip[2] * 100, 2)})
    A = np.array([r['tip_angle_deg'] for r in rows]); Ls = np.array([r['overhang_cm'] for r in rows])
    if A.max() < 41.5: O = None
    elif A.min() > 41.5: O = Ls.min()
    else:
        k = int(np.argmax(A >= 41.5)); O = float(np.interp(41.5, A[k - 1:k + 1], Ls[k - 1:k + 1])) if k > 0 else float(Ls[0])
    c = O / 2 if O else None
    G = m['area_density'] * 9.81 * (c / 100) ** 3 if c else None
    return {'bending_length_cm': round(c, 2) if c else None, 'flexural_rigidity_uNm': round(G * 1e6, 2) if G else None, 'sweep': rows,
            'note': None if c else 'tip never reached 41.5 deg: bending length longer than the sweep'}


def stretch(m, force=1.0, dt=0.002):
    """5 x 20 cm strip, one end clamped, `force` N spread over the other end; strain of the middle 10 cm. No gravity."""
    sdp = _sdp()
    with tempfile.TemporaryDirectory() as td:
        P, T = _strip(0.20, 0.05, 0.005); sc = _scene(sdp, gravity=(0, 0, 0)); a = _shell(sdp, sc, P, T, m, Path(td), mass_damping=8.0)
        fix = np.nonzero(P[:, 0] <= 1e-9)[0]; end = np.nonzero(P[:, 0] >= 0.2 - 1e-9)[0]
        a.add_boundary_condition_nodes_world_permanent(fix.tolist(), P[fix].ravel().tolist())
        dofs = (end[:, None] * 3 + np.arange(3)).ravel(); f = np.zeros((len(end), 3)); f[:, 0] = force / len(end)
        a.set_external_forces_on_dofs(dofs.tolist(), f.ravel().tolist())
        x = _settle(sc, a, 6.0, dt, tol=1e-6)
    mid = np.abs(P[:, 1]) < 1e-9
    i0, i1 = [np.nonzero(mid & np.isclose(P[:, 0], v))[0][0] for v in (0.05, 0.15)]
    strain = (np.linalg.norm(x[i1] - x[i0]) - 0.10) / 0.10
    return {'stretch_pct_1N_5cm': round(strain * 100, 2), 'force_N': force}


def hang(m, nodes, tris, dt=0.002):
    """Hold the asset by one corner cluster (r 1.5 cm); sag = stretch of the hanging diagonal under its own weight."""
    sdp = _sdp()
    with tempfile.TemporaryDirectory() as td:
        P = nodes.copy(); P -= P.mean(0); P[:, 2] -= P[:, 2].min()
        sc = _scene(sdp); a = _shell(sdp, sc, P, tris, m, Path(td), contact=True, mass_damping=3.0)
        d = P[:, 0] + P[:, 1]; corner = int(np.argmin(d)); far = int(np.argmax(d))
        fix = np.nonzero(np.linalg.norm(P[:, :2] - P[corner, :2], axis=1) < 0.015)[0]
        # hold the corner where it is and let the rest fall (a teleported pin flings the cloth into a crumple)
        a.add_boundary_condition_nodes_world_permanent(fix.tolist(), P[fix].ravel().tolist())
        x = _settle(sc, a, 6.0, dt, tol=2e-6)
    L0 = np.linalg.norm(P[far, :2] - P[corner, :2]); L1 = np.linalg.norm(x[far] - x[corner])
    E = np.unique(np.sort(np.r_[tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [0, 2]]], 1), axis=0)
    s = np.linalg.norm(x[E[:, 0]] - x[E[:, 1]], axis=1) / np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1) - 1
    # stretch of the material along the hanging diagonal: geodesic-ish length = sum of edge stretches is noisy, so use the
    # median strain of edges whose rest direction is within 30 deg of the corner-to-corner diagonal
    dvec = (P[far, :2] - P[corner, :2]) / L0; er = P[E[:, 1], :2] - P[E[:, 0], :2]; ln = np.linalg.norm(er, axis=1)
    along = np.abs((er @ dvec) / np.maximum(ln, 1e-9)) > np.cos(np.radians(30))
    return {'hang_sag_pct': round(float(np.median(s[along])) * 100, 2), 'max_edge_strain_pct': round(float(s.max()) * 100, 2),
            'hang_length_cm': round(float(x[:, 2].max() - x[:, 2].min()) * 100, 1), 'diagonal_cm': round(L0 * 100, 1),
            'nodes': x.tolist(), 'tris': np.asarray(tris).tolist()}


def drape(m, dt=0.002):
    """Cusick: 30 cm disc on an 18 cm pedestal (static rigid cylinder, SDF), settle, projected area."""
    sdp = _sdp()
    from .scene import tet_cylinder
    with tempfile.TemporaryDirectory() as td:
        R, r = 0.15, 0.09; P, T = _disc(R, 0.008); P[:, 2] = 0.003
        sc = _scene(sdp)
        (Path(td) / 'ped.mochi.json').write_text(json.dumps(tet_cylinder(r, 0.2, 64)))
        c = sdp.ContactParams(); c.coulomb_friction_coefficient = 0.8
        sc.create_rigid_actor(name='pedestal', shape=sdp.load_shape_from_file(str(Path(td) / 'ped.mochi.json')), is_static=True,
                              collider_type=sdp.ColliderType.SDF, contact=c)
        a = _shell(sdp, sc, P, T, m, Path(td), contact=True, mass_damping=3.0)
        x = _settle(sc, a, 6.0, dt, tol=2e-6)
    import cv2
    S = 2000; img = np.zeros((int(2 * R * S) + 4, int(2 * R * S) + 4), np.uint8)
    for t in T: cv2.fillConvexPoly(img, np.int32((x[t, :2] + R) * S + 2), 1)
    A_proj = img.sum() / S ** 2; A_disk = math.pi * r * r; A_cloth = math.pi * R * R
    return {'drape_coefficient': round((A_proj - A_disk) / (A_cloth - A_disk), 3), 'nodes': x.tolist(), 'tris': np.asarray(T).tolist()}


def slide(m, mu_support, dt=0.002, max_deg=70.0, ramp_s=6.0):
    """15 cm square on a static plane; gravity tilted from 0 to max_deg over ramp_s; slide onset -> tan(theta)."""
    sdp = _sdp()
    from .scene import tet_box
    with tempfile.TemporaryDirectory() as td:
        P, T = _strip(0.15, 0.15, 0.01); P[:, 0] -= 0.075; P[:, 2] = 0.003
        sc = _scene(sdp)
        (Path(td) / 'plate.mochi.json').write_text(json.dumps(tet_box([-0.5, -0.5, -0.04], [0.5, 0.5, 0], 0.1)))
        c = sdp.ContactParams(); c.coulomb_friction_coefficient = mu_support
        sc.create_rigid_actor(name='plate', shape=sdp.load_shape_from_file(str(Path(td) / 'plate.mochi.json')), is_static=True,
                              collider_type=sdp.ColliderType.SDF, contact=c)
        a = _shell(sdp, sc, P, T, m, Path(td), contact=True)
        _settle(sc, a, 1.0, dt); x0 = _x(a).mean(0); theta_s = None
        for k in range(int(ramp_s / dt)):
            th = math.radians(max_deg * k * dt / ramp_s)
            sc.set_gravity([9.81 * math.sin(th), 0.0, -9.81 * math.cos(th)]); sc.step(dt)
            if k % 10 == 0 and np.linalg.norm(_x(a).mean(0)[:2] - x0[:2]) > 0.005:
                theta_s = math.degrees(th); break
    return {'slide_angle_deg': round(theta_s, 1) if theta_s else None, 'slide_mu': round(math.tan(math.radians(theta_s)), 3) if theta_s else None,
            'pair_mu_set': round(math.sqrt(m['mu'] * mu_support), 3)}


def run_all(simdir: Path, values: dict = None, kind: str = None, which=('cantilever', 'stretch', 'drape', 'slide', 'hang'), asset: str = None) -> dict:
    simdir = Path(simdir); name, spec, values = _cloth(simdir, values, asset); m = _material(spec, values)
    kind = kind or _kind(spec); sup_mu = spec.get('support', {}).get('mu', 1.25)
    out = {'kind': kind, 'asset': name, 'material': m, 'support_mu': sup_mu, 'key': _key(m, sup_mu, kind), 't': time.time()}
    t0 = time.time()
    if 'cantilever' in which: out['cantilever'] = cantilever(m)
    if 'stretch' in which: out['stretch'] = stretch(m)
    if 'drape' in which: out['drape'] = drape(m)
    if 'slide' in which: out['slide'] = slide(m, spec.get('support', {}).get('mu', 1.25))
    if 'hang' in which:
        objdir = simdir / 'viewer_obj' if (simdir / 'viewer_obj/obj.mochi.json').exists() and name == 'obj' else \
                 simdir / 'obj' if name == 'obj' else simdir / 'obj' / name
        mj = json.loads((objdir / 'obj.mochi.json').read_text())
        out['hang'] = hang(m, np.asarray(mj['coordinates'], float).reshape(-1, 3), np.asarray(mj['connectivity']).reshape(-1, 3))
    out['seconds'] = round(time.time() - t0)
    flat = {k: v for p in ('cantilever', 'stretch', 'drape', 'slide', 'hang') for k, v in out.get(p, {}).items() if k in LABELS}
    ref = REFERENCE[kind]
    out['summary'] = [{'key': k, 'label': LABELS[k], 'value': flat.get(k), 'lo': ref[k][0], 'hi': ref[k][1],
                       'ok': (flat.get(k) is not None and ref[k][0] <= flat[k] <= ref[k][1])} for k in LABELS if k in ref]
    out['penalty'] = penalty(out['summary'])
    return out


def render_png(nodes, tris, path, view='side', support=None, size=(640, 480)):
    """Small offscreen picture of a probe result (pyrender, EGL)."""
    import pyrender, trimesh, imageio.v2 as iio
    x = np.asarray(nodes, float); T = np.asarray(tris)
    sc = pyrender.Scene(bg_color=[0.078, 0.086, 0.106, 1.0], ambient_light=[0.45, 0.45, 0.45])   # #14161b, the UI viewport
    mat = pyrender.MetallicRoughnessMaterial(baseColorFactor=[0.88, 0.75, 0.25, 1.0], roughnessFactor=0.9, doubleSided=True)
    sc.add(pyrender.Mesh.from_trimesh(trimesh.Trimesh(x, T, process=False), material=mat, smooth=True))
    if support is not None: sc.add(support)
    c = x.mean(0); r = float(np.linalg.norm(x - c, axis=1).max()) + 0.02
    eye = c + (np.array([0.0, -2.6 * r, 0.25 * r]) if view == 'side' else np.array([-1.4 * r, -1.8 * r, 1.6 * r]))
    f = c - eye; f /= np.linalg.norm(f); rt = np.cross(f, [0, 0, 1]); rt /= np.linalg.norm(rt); up = np.cross(rt, f)
    P = np.eye(4); P[:3, 0], P[:3, 1], P[:3, 2], P[:3, 3] = rt, up, -f, eye
    sc.add(pyrender.PerspectiveCamera(yfov=0.7), pose=P); sc.add(pyrender.DirectionalLight(intensity=3.0), pose=P)
    rd = pyrender.OffscreenRenderer(*size); col, _ = rd.render(sc); rd.delete(); iio.imwrite(path, col)
