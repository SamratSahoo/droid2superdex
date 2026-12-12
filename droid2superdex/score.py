"""Fit metric: occlusion-aware silhouette IoU between the simulated object and the SAM 3 object mask.

For each sampled frame the sim scene (robot + object) is rendered from the chosen DROID camera. Pixels covered
by the real robot (SAM 3 'robot' mask) or the sim robot are excluded (dilated 5 px); IoU is taken over the rest.
Deformable objects come from sim.rrd, rigid/articulated links from their BodyPose probes + render models.
"""
import json, numpy as np, pandas as pd, cv2, trimesh, pyrender
from pathlib import Path
from . import config
from .workspace import Workspace
from .simrender import SimRenderer, bot_bodies, pose_at, load_meshes, droid_cam_pose, deformable_material
from .rrd import load_surface

S = 2   # score at half resolution


def calib(ws: Workspace):
    c = json.loads(ws.path('calib', 'camera.json').read_text())   # {'cam': 'ext2', 'serial':..., 'fx':..., 'ext6': [...] (optional override)}
    ext6 = c.get('ext6') or ws.episode()['cam_extrinsics'][f'{c["serial"]}_left'][0]
    return c, droid_cam_pose(np.asarray(ext6))


def mask(ws, kind, cam, i):
    m = cv2.imread(str(ws.path('masks', f'{kind}_{cam}_{i + 1:04d}.png')), 0)
    return (m > 127)[::S, ::S] if m is not None else None


def object_bodies(simdir: Path):
    """Probe targets -> meshes for rigid / articulated objects (render models in the prefab)."""
    pre = json.loads((simdir / 'obj/obj.mochi_prefab').read_text()); out = {}
    for a in pre['actors'].get('rigid', []):
        if a.get('renderModel'): out[f'obj/{a["name"]}'] = load_meshes(str(simdir / 'obj' / a['renderModel']))
    for art in pre['actors'].get('articulated', []):
        for l in art['links']:
            if l.get('renderModel'): out[f'obj/{art["name"]}/{l["name"]}'] = load_meshes(str(simdir / 'obj' / l['renderModel']))
    return out


def _mat(rgb):
    return pyrender.MetallicRoughnessMaterial(baseColorFactor=list(rgb[:3]) + [1.0], metallicFactor=0.0, roughnessFactor=0.9, doubleSided=True)


def _rgb(c):
    if isinstance(c, str):
        c = c.lstrip('#'); return [int(c[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return [float(x) for x in c[:3]]


def asset_colors(simdir: Path) -> dict:
    """{deformable actor name: rgb} from the spec ('color' or 'rgb' on an asset); deformables without one keep the
    render default."""
    spec = json.loads((Path(simdir) / 'spec.json').read_text()); out = {}
    for a in (spec.get('assets') or [dict(spec.get('asset') or {}, name='obj')]):
        c = a.get('color') or a.get('rgb')
        if c is not None: out[a.get('name', 'obj')] = _rgb(c)
    return out


def sample_color(ws: Workspace, cam=None, frames=None, kind='object', xy=None, radius=6):
    """Median real colour (rgb 0..1) inside the SAM `kind` mask over a few frames, or, with xy=[x, y] (full-res
    pixel), in a small disc there (one part of an object). Use it to colour assets like the real thing."""
    c, _ = calib(ws); cam = cam or c['cam']; n = ws.n_frames(); frames = frames or list(range(0, n, max(1, n // 8)))
    px = []
    for i in frames:
        img = cv2.imread(str(ws.path('frames', cam, f'{i + 1:04d}.png')))
        if img is None: continue
        if xy is not None:
            yy, xx = np.ogrid[:img.shape[0], :img.shape[1]]; m = (xx - xy[0]) ** 2 + (yy - xy[1]) ** 2 <= radius ** 2
        else:
            mm = cv2.imread(str(ws.path('masks', f'{kind}_{cam}_{i + 1:04d}.png')), 0)
            if mm is None: continue
            m = cv2.erode((cv2.resize(mm, (img.shape[1], img.shape[0])) > 127).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0   # away from edges
        if m.sum() >= 20: px.append(img[m][:, ::-1])
        if xy is not None: break
    if not px: return None
    allp = np.concatenate(px).astype(float) / 255
    return {'rgb': np.round(np.median(allp, axis=0), 3).tolist(), 'pixels': int(len(allp)), 'cam': cam, 'frames': frames if xy is None else frames[:1]}


def is_deformable(simdir: Path):
    from .scene import deformables
    return bool(deformables(simdir))


def obj_mesh_json(simdir: Path):
    f = simdir / 'obj/obj.mochi.json'
    m = json.loads(f.read_text()) if f.exists() else None
    return m if m and m.get('element_size') == 3 else None


def sim_frames(ws, run: Path, simdir: Path, frames, size=None, closeup=False, color=(0.85, 0.85, 0.25), with_support=True):
    """Yield (frame, rgb, depth_robot_only, depth_all, obj_only_mask) for each frame."""
    c, C = calib(ws); ep = ws.episode(); times = np.array(ep['t']) + config.REPLAY_OFFSET_S
    W, H = size or (config.IMG_W // S, config.IMG_H // S); sc = W / config.IMG_W
    df = pd.read_csv(run / 'signals.csv')
    from .scene import deformables
    surfaces = []   # one (tris, {frame index: vertices}) per deformable actor
    from .rrd import load_deformable
    cols = asset_colors(simdir)
    for d in deformables(simdir):   # shells / soft bodies: their surface; rods: a tube of their radius
        tris_d, V_d = load_deformable(run / 'sim.rrd', d, times[frames])
        surfaces.append((tris_d, V_d, cols.get(d['name'])))
    bodies = bot_bodies(); obodies = object_bodies(simdir)   # rigid / articulated assets (none in a cloth-only scene)
    static = []
    if with_support and (simdir / 'support/table.glb').exists():
        base = json.loads((simdir / 'base.mochi_scene').read_text())['actors']['rigid'][0]
        T = np.eye(4); T[:3, 3] = base['translation']; static = [(m, T) for m in load_meshes(str(simdir / 'support/table.glb'))]
    fx = c['fx']
    rd = SimRenderer((fx * sc, fx * sc, 640 * sc, 360 * sc), size=(W, H), bodies={**bodies, **obodies}, static_meshes=static, bg=(0.6, 0.62, 0.64))
    mat = pyrender.MetallicRoughnessMaterial(baseColorFactor=list(color) + [1.0], metallicFactor=0.0, roughnessFactor=0.9, doubleSided=True)
    hidden = {t: n for t, ns in rd.nodes.items() for n in ns}
    try:
        for n, i in enumerate(frames):
            P = {k: pose_at(df, k, times[i]) for k in bodies}
            Po = {k: pose_at(df, k, times[i]) for k in obodies}
            cam = C
            # robot-only depth: hide the object
            for k in obodies:
                for nd in rd.nodes[k]: nd.mesh.is_visible = False
            _, d_rob = rd.render(cam, P)
            for k in obodies:
                for nd in rd.nodes[k]: nd.mesh.is_visible = True
            added = [rd.scene.add(pyrender.Mesh.from_trimesh(trimesh.Trimesh(V[n], tris, process=False), smooth=True,
                                                            material=mat if c is None else _mat(c)))
                     for tris, V, c in surfaces if n in V]
            col, d_all = rd.render(cam, {**P, **Po})
            for node in added: rd.scene.remove_node(node)
            obj = (d_all > 0) & ((d_rob == 0) | (d_all < d_rob - 1e-4))
            if static:   # the support is in both renders; keep only pixels where the object is in front of it
                pass
            yield i, col, d_rob, d_all, obj
    finally:
        rd.close()


MIN_OBJECT_PX = 500   # below this the real object mask is a tracking dropout


def score(ws: Workspace, run, simdir, frames=None, stride=6):
    """Occlusion-aware IoU per frame -> (mean, {frame: iou})."""
    run, simdir = Path(run), Path(simdir); c, _ = calib(ws); cam = c['cam']
    frames = frames or list(range(0, ws.n_frames(), stride)); out = {}
    for i, col, d_rob, d_all, obj in sim_frames(ws, run, simdir, frames, with_support=False):
        real = mask(ws, 'object', cam, i); rob = mask(ws, 'robot', cam, i)
        if real is None or real.sum() < MIN_OBJECT_PX: continue   # SAM lost the object on this frame: no ground truth, not a 0
        occ = cv2.dilate(((rob if rob is not None else 0) | (d_rob > 0)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        a, b = obj & ~occ, real & ~occ
        out[i] = float((a & b).sum() / max(1, (a | b).sum()))
    return (float(np.mean(list(out.values()))) if out else 0.0), out


def phases(ws: Workspace, per_frame: dict):
    """Mean IoU per phase; phases come from state['phases'] (list of [name, lo, hi]) or gripper events."""
    ph = ws.state().get('phases') or default_phases(ws)
    F = np.array(sorted(per_frame)); v = np.array([per_frame[f] for f in F])
    return {n: round(float(v[(F >= lo) & (F < hi)].mean()), 3) for n, lo, hi in ph if ((F >= lo) & (F < hi)).any()}


def default_phases(ws: Workspace):
    """Untouched until the first gripper close, then one phase per grasp and the gaps between."""
    g = np.array(ws.episode()['g']); on = g > 0.5; n = len(g); edges = [0]
    for i in range(1, n):
        if on[i] != on[i - 1]: edges.append(i)
    edges.append(n); names = []
    k = 0
    for a, b in zip(edges[:-1], edges[1:]):
        if a == 0: names.append(['untouched', 0, max(0, b - 10)]); continue
        names.append([f'grasp{k // 2 + 1}' if on[a] else f'after{k // 2 + 1}', a - 10 if on[a] else a, b]); k += 1
    return names
