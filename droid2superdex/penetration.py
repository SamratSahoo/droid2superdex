"""Physical-validity checks for a deformable-object run (sim.rrd + signals.csv), every frame:
  self_intersections         cloth edges passing through a non-adjacent cloth triangle
  nodes_in_robot             cloth nodes inside a gripper / wrist link collision mesh (winding number + exact distance)
  finger_edges_through_cloth fingertip / finger collision-mesh edges crossing cloth triangles
  nodes_below_support        cloth nodes below the support top while over it
"""
import json, numpy as np, pandas as pd, h5py
from pathlib import Path
from . import config
from .simrender import pose_at, BOT_MESHES
from .rrd import load_surface
from .workspace import Workspace

COLL = {}
for l, f in BOT_MESHES.items():
    if l.startswith('2f_85') or l in ('fr3_link6', 'fr3_link7'):
        cf = str(config.ASSETS / f.replace('/render/', '/collision/').replace('_render.glb', '_collision.mochi.h5').replace('.glb', '.mochi.h5'))
        h = h5py.File(cf); COLL[l] = (np.array(h['mesh/coordinates'], float).reshape(-1, 3), np.array(h['mesh/connectivity']).reshape(-1, 3))


def winding(pts, V, F):
    a, b, c = V[F[:, 0]][None] - pts[:, None], V[F[:, 1]][None] - pts[:, None], V[F[:, 2]][None] - pts[:, None]
    la, lb, lc = [np.linalg.norm(x, axis=2) for x in (a, b, c)]
    num = (a * np.cross(b, c)).sum(2)
    den = la * lb * lc + (a * b).sum(2) * lc + (b * c).sum(2) * la + (c * a).sum(2) * lb
    return np.arctan2(num, den).sum(1) / (2 * np.pi)


def _pt_tri(p, a, b, c):
    """Exact point-triangle distance (Ericson), p (N,3) vs one set of triangles a,b,c (M,3) -> (N,M)."""
    p = p[:, None]; ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = p - b; d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = p - c; d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va = d3 * d6 - d5 * d4; vb = d5 * d2 - d1 * d6; vc = d1 * d4 - d3 * d2
    den = np.where(np.abs(va + vb + vc) < 1e-30, 1e-30, va + vb + vc)
    v = vb / den; w = vc / den; q = a + ab * v[..., None] + ac * w[..., None]          # interior
    def seg(x, y):
        e = y - x; tt = np.clip(((p - x) * e).sum(-1) / np.maximum((e * e).sum(-1), 1e-30), 0, 1); return x + e * tt[..., None]
    qab, qac, qbc = seg(a, b), seg(a, c), seg(b, c)
    inside = (va >= 0) & (vb >= 0) & (vc >= 0)
    dist = np.where(inside, np.linalg.norm(p - q, axis=-1), np.inf)
    for qq in (qab, qac, qbc):
        dist = np.minimum(dist, np.linalg.norm(p - qq, axis=-1))
    return dist


def dist_to_mesh(pts, V, F):
    a, b, c = V[F[:, 0]][None], V[F[:, 1]][None], V[F[:, 2]][None]
    return _pt_tri(pts, a, b, c).min(1)


def seg_tri(p0, p1, a, b, c):
    """Segments (N,3)-(N,3) vs triangles (N,3)x3: boolean, proper crossing (Moller-Trumbore on segments)."""
    e1, e2, d = b - a, c - a, p1 - p0
    h = np.cross(d, e2); det = (e1 * h).sum(1); ok = np.abs(det) > 1e-12
    f = np.where(ok, 1.0 / np.where(ok, det, 1), 0); s = p0 - a
    u = f * (s * h).sum(1); q = np.cross(s, e1); v = f * (d * q).sum(1); t = f * (e2 * q).sum(1)
    return ok & (u > 1e-6) & (v > 1e-6) & (u + v < 1 - 1e-6) & (t > 1e-6) & (t < 1 - 1e-6)


def self_intersections(V, tris, cell=0.012):
    E = np.unique(np.sort(np.r_[tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [0, 2]]], 1), axis=0)
    tmin = V[tris].min(1); tmax = V[tris].max(1)
    grid = {}
    for ti in range(len(tris)):
        lo = np.floor(tmin[ti] / cell).astype(int); hi = np.floor(tmax[ti] / cell).astype(int)
        for i in range(lo[0], hi[0] + 1):
            for j in range(lo[1], hi[1] + 1):
                for k in range(lo[2], hi[2] + 1):
                    grid.setdefault((i, j, k), []).append(ti)
    P, Q = [], []
    for ei, (a, b) in enumerate(E):
        lo = np.floor(np.minimum(V[a], V[b]) / cell).astype(int); hi = np.floor(np.maximum(V[a], V[b]) / cell).astype(int)
        cand = set()
        for i in range(lo[0], hi[0] + 1):
            for j in range(lo[1], hi[1] + 1):
                for k in range(lo[2], hi[2] + 1):
                    cand.update(grid.get((i, j, k), ()))
        for ti in cand:
            if a in tris[ti] or b in tris[ti]: continue
            P.append(ei); Q.append(ti)
    if not P: return 0
    P, Q = np.array(P), np.array(Q)
    hit = seg_tri(V[E[P, 0]], V[E[P, 1]], V[tris[Q, 0]], V[tris[Q, 1]], V[tris[Q, 2]])
    return int(hit.sum())

def check(ws: Workspace, run, simdir, frames=None):
    run, simdir = Path(run), Path(simdir); ep = ws.episode(); t = np.array(ep['t']) + config.REPLAY_OFFSET_S
    frames = frames if frames is not None else list(range(ws.n_frames()))
    spec = json.loads((simdir / 'spec.json').read_text()); sup = spec.get('support', {'type': 'none'})
    from .scene import deformables
    surfaces = []
    from .rrd import load_surface as _ls, mesh_nodes
    for d in deformables(simdir):   # each deformable checked on its own (contact between two assets is not checked)
        mj = json.loads(Path(d['mesh']).read_text()); nodes = mesh_nodes(mj)
        if d['kind'] == 'rod':      # a line: check its centreline nodes (inside a robot link, below the support)
            _, _, V = _ls(str(run / 'sim.rrd'), d['entity'], t[frames], mesh={'coordinates': nodes.ravel().tolist(), 'connectivity': []}, node_rest=nodes)
            surfaces.append((None, V))
        else:
            tris, _, V = load_surface(str(run / 'sim.rrd'), d['entity'], t[frames], mesh=mj, node_rest=nodes); surfaces.append((tris, V))
    df = pd.read_csv(run / 'signals.csv'); rows = []
    bodies = rigid_bodies(simdir, df)
    zero = dict(self_intersections=0, nodes_in_robot=0, max_robot_depth_mm=0.0, finger_edges_through_cloth=0, nodes_below_support=0)
    for n, i in enumerate(frames):
        per = [_check_surface(v[n], tris, df, t[i], sup) for tris, v in surfaces if n in v]
        if not per and not bodies: continue
        row = dict(frame=int(i), **{k: (max if k == 'max_robot_depth_mm' else sum)(r[k] for r in per) for k in zero}) if per else dict(frame=int(i), **zero)
        row['robot_in_object'] = sum(_robot_vs_body(b, df, t[i]) for b in bodies)
        rows.append(row)
    keys = ('self_intersections', 'nodes_in_robot', 'finger_edges_through_cloth', 'nodes_below_support', 'robot_in_object')
    bad = [r for r in rows if any(r.get(k) for k in keys)]
    return {'frames_checked': len(rows), 'bad_frames': [r['frame'] for r in bad], 'valid': not bad, 'rows': rows,
            'summary': {k: sum(r.get(k, 0) > 0 for r in rows) for k in keys}}


def rigid_bodies(simdir, df):
    """Rigid assets and object parts with a recorded pose: [{name, V (local surface vertices), F}]."""
    from .rrd import mesh_nodes
    pre = json.loads((Path(simdir) / 'obj/obj.mochi_prefab').read_text()); out = []
    def add(name, shape):
        if f'{name}.pos.x' not in df.columns: return
        mj = json.loads((Path(simdir) / 'obj' / shape[2:]).read_text()); V = mesh_nodes(mj); m = mj.get('mesh', mj)
        el = np.asarray(m['connectivity']).reshape(-1, m.get('nodesPerElement', m.get('element_size', 4)))
        if el.shape[1] == 4:
            from .viewer.sim import _tet_surface
            el = _tet_surface(el)
        if el.shape[1] == 3: out.append({'name': name, 'V': V, 'F': np.asarray(el, np.int64)})
    for a in pre['actors'].get('rigid', []):
        if a.get('shape'): add(f"obj/{a['name']}", a['shape'])
    for art in pre['actors'].get('articulated', []):
        for l in art['links']:
            if l.get('shape') and l.get('colliderType', 'None') != 'None': add(f"obj/{art['name']}/{l['name']}", l['shape'])
    return out


def _robot_vs_body(b, df, ti_time):
    """Robot collision-mesh vertices inside a rigid part, plus part vertices inside a robot link (> 0.5 mm deep)."""
    Pb = pose_at(df, b['name'], ti_time); Pinv = np.linalg.inv(Pb); W = (Pb @ np.c_[b['V'], np.ones(len(b['V']))].T)[:3].T
    lo, hi = W.min(0) - 0.002, W.max(0) + 0.002; hits = 0
    for l, (CV, CF) in COLL.items():
        Pl = pose_at(df, f'fr3_v2_2f_85/{l}', ti_time); RW = (Pl @ np.c_[CV, np.ones(len(CV))].T)[:3].T
        if np.any(RW.max(0) < lo) or np.any(RW.min(0) > hi): continue          # bounding boxes apart
        near = np.all((RW > lo) & (RW < hi), 1)
        if near.any():                                                      # robot points inside the part
            q = (Pinv @ np.c_[RW[near], np.ones(near.sum())].T)[:3].T; ins = np.abs(winding(q, b['V'], b['F'])) > 0.5
            if ins.any(): hits += int((dist_to_mesh(q[ins], b['V'], b['F']) > 0.0005).sum())
        loc = (np.linalg.inv(Pl) @ np.c_[W, np.ones(len(W))].T)[:3].T         # part points inside the robot link
        near = np.all((loc > CV.min(0) - 0.002) & (loc < CV.max(0) + 0.002), 1)
        if near.any():
            q = loc[near]; ins = np.abs(winding(q, CV, CF)) > 0.5
            if ins.any(): hits += int((dist_to_mesh(q[ins], CV, CF) > 0.0005).sum())
    return hits


def _check_surface(v, tris, df, ti_time, sup):
    """The four checks on one deformable surface at one time."""
    si = self_intersections(v, tris) if tris is not None else 0; in_robot, depth = 0, 0.0
    for l, (CV, CF) in COLL.items():
        Pl = pose_at(df, f'fr3_v2_2f_85/{l}', ti_time); loc = (np.linalg.inv(Pl) @ np.c_[v, np.ones(len(v))].T)[:3].T
        near = np.all((loc > CV.min(0) - 0.002) & (loc < CV.max(0) + 0.002), 1)
        if near.any():
            q = loc[near]; ins = np.abs(winding(q, CV, CF)) > 0.5
            if ins.any():
                dd = dist_to_mesh(q[ins], CV, CF); in_robot += int((dd > 0.0005).sum()); depth = max(depth, float(dd.max()))
    edge_hits = 0
    for l in () if tris is None else ('2f_85_left_finger_tip_link', '2f_85_right_finger_tip_link', '2f_85_left_finger_link', '2f_85_right_finger_link'):
        CV, CF = COLL[l]; Pl = pose_at(df, f'fr3_v2_2f_85/{l}', ti_time); W = (Pl @ np.c_[CV, np.ones(len(CV))].T)[:3].T
        lo, hi = W.min(0) - 0.002, W.max(0) + 0.002; tc = v[tris].mean(1)
        nt = np.nonzero(np.all((tc > lo - 0.01) & (tc < hi + 0.01), 1))[0]
        if not len(nt): continue
        FE = np.unique(np.sort(np.r_[CF[:, [0, 1]], CF[:, [1, 2]], CF[:, [0, 2]]], 1), axis=0); k = len(FE)
        for ti in nt:
            A, B, C = v[tris[ti, 0]], v[tris[ti, 1]], v[tris[ti, 2]]
            edge_hits += int(seg_tri(W[FE[:, 0]], W[FE[:, 1]], np.repeat(A[None], k, 0), np.repeat(B[None], k, 0), np.repeat(C[None], k, 0)).sum())
    below = 0
    if sup['type'] != 'none':
        cx, cy = sup.get('center', [0, 0])
        over = (np.hypot(v[:, 0] - cx, v[:, 1] - cy) < sup['radius'] - 0.003) if sup['type'] == 'round' else \
               ((np.abs(v[:, 0] - cx) < sup['size'][0] / 2 - 0.003) & (np.abs(v[:, 1] - cy) < sup['size'][1] / 2 - 0.003))
        below = int(((v[:, 2] < sup['z'] - 0.001) & over).sum())
    return dict(self_intersections=int(si), nodes_in_robot=int(in_robot), max_robot_depth_mm=round(depth * 1000, 1),
                finger_edges_through_cloth=int(edge_hits), nodes_below_support=int(below))
