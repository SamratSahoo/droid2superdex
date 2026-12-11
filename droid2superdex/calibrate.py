"""Calibration helpers: camera choice/refinement, grasp anchors, support surface, object placement.

Lessons baked in (towel + t-shirt episodes):
- DROID exterior extrinsics can be off by cm; check them against the robot silhouette (forward kinematics is exact)
  and refine if needed. The wrist camera's ZED Mini fx is ~730 px at HD720 (not 530).
- The object must be placed relative to the fingers, not just to the camera: the grasp anchors (pad positions when
  the gripper closes) must land on the object.
- The support height is bounded by how low the fingertips go when they pinch the object.
"""
import json, numpy as np, pandas as pd, cv2
from pathlib import Path
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R
from . import config
from .workspace import Workspace
from .simrender import SimRenderer, bot_bodies, pose_at, droid_cam_pose, project, cam_world_to_cv

S = 2


def _robot_mask(ws, cam, i):
    m = cv2.imread(str(ws.path('masks', f'robot_{cam}_{i + 1:04d}.png')), 0)
    return None if m is None else (m > 127)[::S, ::S]


def robot_iou(ws: Workspace, botrun, cam: str, ext6=None, fx=config.EXT_FX, frames=None):
    """IoU between the replayed robot silhouette (DROID extrinsics or `ext6`) and the SAM 3 robot mask."""
    ep = ws.episode(); serial = ws.cams()[cam]; t = np.array(ep['t']) + config.REPLAY_OFFSET_S
    df = pd.read_csv(Path(botrun) / 'signals.csv'); frames = frames or list(range(0, ws.n_frames(), 10))
    rd = SimRenderer((fx / S, fx / S, 640 / S, 360 / S), size=(640, 360), bodies=bot_bodies()); out = {}
    try:
        for i in frames:
            m = _robot_mask(ws, cam, i)
            if m is None or m.sum() < 500: continue
            e = ext6 if ext6 is not None else ep['cam_extrinsics'][f'{serial}_left'][i]
            _, d = rd.render(droid_cam_pose(np.asarray(e)), {k: pose_at(df, k, t[i]) for k in rd.nodes})
            s = d > 0; out[i] = float((s & m).sum() / max(1, (s | m).sum()))
    finally:
        rd.close()
    return (float(np.mean(list(out.values()))) if out else 0.0), out


def choose_camera(ws: Workspace, botrun) -> dict:
    """Score both exterior cameras' DROID calibration by robot-silhouette IoU; keep the better one."""
    res = {}
    for cam in ('ext1', 'ext2'):
        if not any(ws.path('masks').glob(f'robot_{cam}_*.png')): continue
        res[cam] = robot_iou(ws, botrun, cam)[0]
    best = max(res, key=res.get); c = {'cam': best, 'serial': ws.cams()[best], 'fx': config.EXT_FX, 'robot_iou': res}
    ws.path('calib', 'camera.json').write_text(json.dumps(c, indent=1)); return c


def refine_camera(ws: Workspace, botrun, cam=None, iters=200) -> dict:
    """Small 6-DoF + fx refinement of an exterior camera to maximise robot-silhouette IoU (FK is exact)."""
    c = json.loads(ws.path('calib', 'camera.json').read_text()); cam = cam or c['cam']; serial = ws.cams()[cam]
    e0 = np.asarray(ws.episode()['cam_extrinsics'][f'{serial}_left'][0], float)
    frames = list(range(0, ws.n_frames(), 12))

    def ext(x):
        Rr = R.from_euler('xyz', e0[3:]).as_matrix() @ R.from_rotvec(np.asarray(x[:3]) * 0.01).as_matrix()
        return np.r_[e0[:3] + np.asarray(x[3:6]) * 0.01, R.from_matrix(Rr).as_euler('xyz')]

    def loss(x):
        return 1 - robot_iou(ws, botrun, cam, ext6=ext(x), fx=config.EXT_FX * (1 + 0.01 * x[6]), frames=frames)[0]
    x0 = np.zeros(7); l0 = loss(x0)
    r = minimize(loss, x0, method='Powell', options={'maxfev': iters, 'xtol': 0.05, 'ftol': 1e-4})
    if r.fun < l0 - 0.005:
        c.update(cam=cam, serial=serial, ext6=ext(r.x).tolist(), fx=config.EXT_FX * (1 + 0.01 * r.x[6]), refined={'iou_before': 1 - l0, 'iou_after': 1 - r.fun})
    else:
        c.update(refined={'iou_before': 1 - l0, 'iou_after': 1 - l0, 'kept_droid': True})
    ws.path('calib', 'camera.json').write_text(json.dumps(c, indent=1)); return c


def grasp_anchors(ws: Workspace, botrun) -> list:
    """For each gripper closing event: frame range, pad centre (flange + 0.142 m), fingertip collision-mesh min z."""
    from .penetration import COLL
    ep = ws.episode(); g = np.array(ep['g']); t = np.array(ep['t']) + config.REPLAY_OFFSET_S
    df = pd.read_csv(Path(botrun) / 'signals.csv'); out = []
    on = g > 0.5; starts = [i for i in range(1, len(g)) if on[i] and not on[i - 1]]; ends = [i for i in range(1, len(g)) if not on[i] and on[i - 1]]
    for k, s in enumerate(starts):
        e = next((x for x in ends if x > s), len(g) - 1)
        a = max(0, s - 15)
        rows = []
        for i in range(a, s + 6):
            pad = (pose_at(df, 'fr3_v2_2f_85/fr3_link8', t[i]) @ np.array([0, 0, 0.142, 1]))[:3]
            zmin = []
            for l in ('2f_85_left_finger_tip_link', '2f_85_right_finger_tip_link'):
                T = pose_at(df, f'fr3_v2_2f_85/{l}', t[i]); W = COLL[l][0] @ T[:3, :3].T + T[:3, 3]; zmin.append(W[:, 2].min())
            rows.append((i, pad, zmin))
        i_low = min(rows, key=lambda r: min(r[2]))
        close = next(r for r in rows if r[0] == s)
        out.append({'grasp': k + 1, 'close_frame': s, 'release_frame': e, 'pad_at_close': close[1].round(4).tolist(),
                    'lowest_tip_frame': i_low[0], 'lowest_tip_z': round(float(min(i_low[2])), 4), 'tip_z_at_close': [round(float(z), 4) for z in close[2]]})
    ws.path('calib', 'grasps.json').write_text(json.dumps(out, indent=1)); return out


def backproject(ws: Workspace, kind='object', frame=0, z=0.0, cam=None):
    """Mask pixels of `kind` -> points on the horizontal plane z (robot base frame)."""
    c = json.loads(ws.path('calib', 'camera.json').read_text()); cam = cam or c['cam']
    ext6 = np.asarray(c.get('ext6') or ws.episode()['cam_extrinsics'][f'{ws.cams()[cam]}_left'][frame]); fx = c['fx']
    m = cv2.imread(str(ws.path('masks', f'{kind}_{cam}_{frame + 1:04d}.png')), 0) > 127
    v, u = np.nonzero(m); Rc, C = cam_world_to_cv(ext6)
    d = np.c_[(u - 640) / fx, (v - 360) / fx, np.ones(len(u))] @ Rc.T; s = (z - C[2]) / d[:, 2]
    return (C + d * s[:, None])[:, :2]


def footprint_image(pts, x0=0.1, y0=-0.8, size=(1.2, 1.6), S_=500):
    img = np.zeros((int(size[0] * S_), int(size[1] * S_)), np.uint8)
    ij = np.int32(np.c_[(pts[:, 1] - y0) * S_, (pts[:, 0] - x0) * S_])
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < img.shape[1]) & (ij[:, 1] >= 0) & (ij[:, 1] < img.shape[0]); img[ij[ok, 1], ij[ok, 0]] = 1
    return cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0, (x0, y0, S_)


def fit_rectangle(pts):
    """Min-area rectangle of the footprint: centre, yaw, length (long side), width."""
    (cx, cy), (a, b), ang = cv2.minAreaRect(pts.astype(np.float32))
    yaw = np.radians(ang); L, W = (a, b) if a >= b else (b, a)
    if b > a: yaw += np.pi / 2
    return {'xy': [float(cx), float(cy)], 'yaw': float(yaw), 'length': float(L), 'width': float(W)}


def fit_outline(pts, poly_fn, x0, names, bounds_scale=None):
    """Fit a parametric outline (poly_fn(params) -> Nx2 polygon in asset frame) + pose (x, y, yaw) to the footprint IoU."""
    F, (ox, oy, S_) = footprint_image(pts)

    def poly_img(q):
        cx, cy, yaw = q[:3]; P = poly_fn(dict(zip(names, q[3:])))
        Rz = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]); w = P @ Rz.T + [cx, cy]
        m = np.zeros_like(F, np.uint8); cv2.fillPoly(m, [np.int32(np.c_[(w[:, 1] - oy) * S_, (w[:, 0] - ox) * S_])], 1); return m > 0
    loss = lambda q: 1 - (poly_img(q) & F).sum() / max(1, (poly_img(q) | F).sum())
    best = None
    for dyaw in (0, np.pi / 2, np.pi, -np.pi / 2):
        q0 = np.array(x0, float); q0[2] += dyaw
        r = minimize(loss, q0, method='Nelder-Mead', options={'xatol': 1e-4, 'fatol': 1e-6, 'maxfev': 5000})
        if best is None or r.fun < best.fun: best = r
    return dict(zip(['x', 'y', 'yaw'] + list(names), map(float, best.x))), 1 - best.fun


def fit_round_table(ws: Workspace, z: float, cam=None, frame=0):
    """Circle (centre, radius) at height z fitted to the SAM 3 table mask in one calibrated camera."""
    c = json.loads(ws.path('calib', 'camera.json').read_text()); cam = cam or c['cam']
    ext6 = np.asarray(c.get('ext6') or ws.episode()['cam_extrinsics'][f'{ws.cams()[cam]}_left'][frame])
    m = cv2.imread(str(ws.path('masks', f'table_{cam}_{frame + 1:04d}.png')), 0) > 127
    cnt, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = np.zeros_like(m, np.uint8); cv2.fillPoly(hull, [cv2.convexHull(np.vstack(cnt))], 1); hull = hull > 0
    ang = np.linspace(0, 2 * np.pi, 120, endpoint=False)

    def loss(q):
        P = np.c_[q[0] + q[2] * np.cos(ang), q[1] + q[2] * np.sin(ang), np.full(len(ang), z)]
        uv, zc = project(P, ext6, c['fx'])
        if (zc < 0.05).any(): return 1.0
        d = np.zeros_like(hull, np.uint8); cv2.fillPoly(d, [np.int32(np.clip(uv, -4000, 4000))], 1); d = d > 0
        return 1 - (d & hull).sum() / max(1, (d | hull).sum())
    r = min((minimize(loss, np.array(q0), method='Nelder-Mead', options={'xatol': 1e-4, 'fatol': 1e-5, 'maxfev': 2000})
             for q0 in ([0.65, 0.0, 0.45], [0.75, -0.1, 0.5], [0.6, 0.1, 0.4])), key=lambda r: r.fun)
    return {'type': 'round', 'center': r.x[:2].tolist(), 'radius': float(r.x[2]), 'z': z, 'iou': 1 - float(r.fun)}
