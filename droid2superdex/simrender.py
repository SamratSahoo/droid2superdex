"""Offscreen rendering of superdex_asset_tuner runs from DROID cameras (pyrender / EGL).

Robot link poses come from the run's BodyPose probe channels (signals.csv). Deformable meshes come from
sim.rrd (rrd.py). Cameras: DROID extrinsics (camera in robot base, euler xyz, OpenCV axes).
"""
import os
from . import _gl_platform   # noqa: F401  (the package __init__ sets PYOPENGL_PLATFORM before anything imports OpenGL)
import json, numpy as np, pandas as pd, trimesh, pyrender
from scipy.spatial.transform import Rotation as R
from . import config

BOT = 'fr3_v2_2f_85'
LINKS = ['fr3_link0', 'fr3_link1', 'fr3_link2', 'fr3_link3', 'fr3_link4', 'fr3_link5', 'fr3_link6', 'fr3_link7', 'fr3_link8',
         '2f_85_base_link', '2f_85_left_inner_knuckle_link', '2f_85_left_knuckle_link', '2f_85_left_finger_link', '2f_85_left_finger_tip_link',
         '2f_85_right_inner_knuckle_link', '2f_85_right_knuckle_link', '2f_85_right_finger_link', '2f_85_right_finger_tip_link']
BOT_MESHES = {**{f'fr3_link{i}': f'bots/arms/fr3_v2/render/fr3_link{i}_render.glb' for i in range(8)},
              '2f_85_base_link': 'bots/grippers/2f_85/render/2f_85_robotiq_base.glb',
              **{f'2f_85_{s}_{p}_link': f'bots/grippers/2f_85/render/2f_85_{s}_{p}.glb'
                 for s in ('left', 'right') for p in ('inner_knuckle', 'knuckle', 'finger', 'finger_tip')}}
YUP_TO_ZUP = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])   # glTF is Y-up
ZUP_TO_YUP = trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])


def load_meshes(path):
    sc = trimesh.load(path, force='scene'); out = []
    for name in sc.graph.nodes_geometry:
        T, g = sc.graph[name]; m = sc.geometry[g].copy(); m.apply_transform(YUP_TO_ZUP @ T)
        out.append(pyrender.Mesh.from_trimesh(m, smooth=False))
    return out


def droid_cam_pose(ext6):
    T = np.eye(4); T[:3, :3] = R.from_euler('xyz', ext6[3:]).as_matrix(); T[:3, 3] = ext6[:3]
    return T @ np.diag([1, -1, -1, 1])


def cam_world_to_cv(ext6):
    """(R_cw, t) such that x_cam = (x_world - t) @ R  (OpenCV camera axes)."""
    return R.from_euler('xyz', ext6[3:]).as_matrix(), np.asarray(ext6[:3])


def project(P, ext6, fx, cx=640.0, cy=360.0):
    Rc, t = cam_world_to_cv(ext6); c = (np.asarray(P) - t) @ Rc
    return np.c_[fx * c[:, 0] / c[:, 2] + cx, fx * c[:, 1] / c[:, 2] + cy], c[:, 2]


def pose_at(df, target, t):
    i = int(np.clip(np.searchsorted(df['t'].values, t), 0, len(df) - 1)); r = df.iloc[i]
    T = np.eye(4); T[:3, :3] = R.from_rotvec([r[f'{target}.rotvec.{a}'] for a in 'xyz']).as_matrix()
    T[:3, 3] = [r[f'{target}.pos.{a}'] for a in 'xyz']; return T


class SimRenderer:
    def __init__(self, K, size=(1280, 720), static_meshes=(), bodies=None, bg=(0.82, 0.82, 0.80)):
        self.W, self.H = size; self.r = pyrender.OffscreenRenderer(self.W, self.H)
        self.scene = pyrender.Scene(bg_color=list(bg) + [1.0], ambient_light=[0.35, 0.35, 0.35])
        fx, fy, cx, cy = K
        self.cam = pyrender.IntrinsicsCamera(fx, fy, cx, cy, znear=0.02, zfar=20); self.cam_node = self.scene.add(self.cam, pose=np.eye(4))
        self.light = self.scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=3.0), pose=np.eye(4))
        self.scene.add(pyrender.PointLight(color=np.ones(3), intensity=6.0), pose=trimesh.transformations.translation_matrix([0.3, 0.0, 1.6]))
        for m, P in static_meshes: self.scene.add(m, pose=P)
        self.nodes = {t: [self.scene.add(m, pose=np.eye(4)) for m in ms] for t, ms in (bodies or {}).items()}

    def render(self, cam_pose, poses, flags=0):
        self.scene.set_pose(self.cam_node, cam_pose); self.scene.set_pose(self.light, cam_pose)
        for t, P in poses.items():
            for n in self.nodes.get(t, []): self.scene.set_pose(n, P)
        return self.r.render(self.scene, flags=flags)

    def close(self):
        self.r.delete()


_BOT_CACHE = {}


def bot_bodies():
    if not _BOT_CACHE:
        _BOT_CACHE.update({f'{BOT}/{l}': load_meshes(os.path.join(config.ASSETS, p)) for l, p in BOT_MESHES.items()})
    return dict(_BOT_CACHE)


def deformable_material(rgb=(0.85, 0.85, 0.25)):
    return pyrender.MetallicRoughnessMaterial(baseColorFactor=list(rgb) + [1.0], metallicFactor=0.0, roughnessFactor=0.9, doubleSided=True)
