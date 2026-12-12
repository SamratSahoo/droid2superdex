"""Deformable (soft / shell) actor surface mesh from a superdex_asset_tuner sim.rrd, in the world frame.

world vertex = R_root * (rest_local + displacement) + t_root, where rest_local comes from
/world/<actor>/surface (vertex_positions, logged in the actor frame), and displacements / root pose
from /data/physics/actors/<actor>.
"""
import numpy as np, rerun as rr
from scipy.spatial.transform import Rotation as R


def _c(rb, suffix):
    for i, f in enumerate(rb.schema):
        if f.name.endswith(suffix): return rb.column(i)


def load_surface(rrd, entity, times, disp_in_world=False, node_rest=None, mesh=None):
    times = np.asarray(times, float)
    rec = rr.recording.load_recording(rrd)
    tris = rest = None; got = {}
    for ch in rec.chunks():
        ep = str(ch.entity_path)
        if ep == f'/world/{entity}/surface':
            rb = ch.to_record_batch(); tri = _c(rb, 'triangle_indices'); vp = _c(rb, 'vertex_positions')
            if tri is not None and tris is None and tri[0].is_valid: tris = np.array(tri[0].as_py(), np.int32)
            if vp is not None and rest is None and vp[0].is_valid: rest = np.array(vp[0].as_py(), np.float64)
        elif ep == f'/data/physics/actors/{entity}' and not ch.is_static:
            rb = ch.to_record_batch(); d = _c(rb, 'displacements'); st = _c(rb, 'sim_time')
            tr = _c(rb, 'root_translation_xyz'); qu = _c(rb, 'root_quaternion_xyzw')
            ts = np.array([x.total_seconds() for x in st.to_pylist()])
            for k, tk in enumerate(times):
                j = np.nonzero(ts >= tk - 1e-9)[0]
                if not len(j): continue
                r = int(j[0])
                if k in got and got[k][0] <= ts[r]: continue
                if not d[r].is_valid: continue
                got[k] = (ts[r], np.array(d[r].as_py(), float).reshape(-1, 3), np.array(tr[r].as_py(), float), np.array(qu[r].as_py(), float))
    if rest is None and mesh is not None:   # shell: no surface series, nodes are the triangle mesh
        rest = np.array(mesh['coordinates'], float).reshape(-1, 3)
        tris = np.array(mesh['connectivity'], np.int32).reshape(-1, 3)
    out = {}
    sel = None
    for k, (_, dd, t, q) in got.items():
        if dd.shape[0] != rest.shape[0]:
            # multi-layer mesh: surface vertices are a subset of the nodes; match them by rest position
            if sel is None:
                if node_rest is None:
                    raise ValueError('mesh has interior nodes: pass node_rest (the tet mesh coordinates)')
                from scipy.spatial import cKDTree
                dist, sel = cKDTree(node_rest).query(rest)
                assert dist.max() < 1e-3, f'surface/node mismatch {dist.max()}'
            dd = dd[sel]
        Rm = R.from_quat(q)
        out[k] = (Rm.apply(rest) + dd + t) if disp_in_world else (Rm.apply(rest + dd) + t)
    return tris, rest, out


def load_rigid_poses(signals_csv, targets, times):
    """{target: [4x4 per time]} from BodyPose probe channels."""
    import pandas as pd
    from .simrender import pose_at
    df = pd.read_csv(signals_csv); return {t: [pose_at(df, t, x) for x in times] for t in targets}


def mesh_nodes(mj):
    """Node coordinates of a shape file in either SuperDex format (legacy top-level, or under 'mesh')."""
    m = mj.get('mesh', mj)
    return np.asarray(m['coordinates'], float).reshape(-1, 3)


def load_deformable(rrd, d, times):
    """(tris, {time index: world vertices}) for one entry of scene.deformables. Shells / soft bodies give their
    surface; a rod gives a tube of its collision radius around the recorded centreline (node positions)."""
    import json
    mj = json.loads(open(d['mesh']).read()); nodes = mesh_nodes(mj)
    if d['kind'] != 'rod':
        tris, _, V = load_surface(str(rrd), d['entity'], times, mesh=mj, node_rest=nodes); return tris, V
    _, _, C = load_surface(str(rrd), d['entity'], times, mesh={'coordinates': nodes.ravel().tolist(), 'connectivity': []}, node_rest=nodes)
    tris = None; V = {}
    for k, c in C.items():
        verts, tris = tube(c, d['radius']); V[k] = verts
    return tris, V


def tube(c, radius, sides=8):
    """Triangle tube around polyline c (n x 3): ring of `sides` vertices per node, parallel-transported frames."""
    n = len(c); t = np.gradient(c, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    ref = np.array([0.0, 0.0, 1.0]) if abs(t[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(t[0], ref); u /= np.linalg.norm(u); U = [u]
    for i in range(1, n):   # parallel transport the normal along the centreline (no twisting artefacts)
        u = u - np.dot(u, t[i]) * t[i]; u /= np.linalg.norm(u) + 1e-12; U.append(u)
    U = np.array(U); W = np.cross(t, U); a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    verts = (c[:, None, :] + radius * (np.cos(a)[None, :, None] * U[:, None, :] + np.sin(a)[None, :, None] * W[:, None, :])).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(sides), indexing='ij'); i, j = i.ravel(), j.ravel(); j2 = (j + 1) % sides
    q0, q1, q2, q3 = i * sides + j, i * sides + j2, (i + 1) * sides + j2, (i + 1) * sides + j
    return verts, np.r_[np.c_[q0, q1, q2], np.c_[q0, q2, q3]].astype(np.int32)
