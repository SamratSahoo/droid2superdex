"""Build previews: pictures to check a scene against the video before any physics.

  joints_<asset>.png   every movable joint of an object at the start, middle and end of its range
  connections.png      a close-up of every cable attachment and every connector inserted into a port

Written to <scene>/preview/ by scene.build (multi-asset scenes). Rendering needs an OpenGL context (EGL or OSMesa,
see the package __init__); if there is none the build still succeeds and says so.
"""
import math, numpy as np
from pathlib import Path


def _look_at(eye, target, up=(0, 0, 1)):
    f = np.asarray(target, float) - eye; f /= np.linalg.norm(f)
    u = np.asarray(up, float); s = np.cross(f, u)
    if np.linalg.norm(s) < 1e-6: s = np.cross(f, [0, 1, 0])
    s /= np.linalg.norm(s); u = np.cross(s, f)
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = s, u, -f, eye
    return M


def render(items, center, extent, az=-50, el=35, size=(420, 330)):
    """items: [(trimesh, rgb)] in metres. Camera on a sphere around `center`, framing `extent` (m)."""
    import pyrender
    sc = pyrender.Scene(bg_color=[1, 1, 1, 1], ambient_light=[0.45] * 3)
    for m, c in items:
        mat = pyrender.MetallicRoughnessMaterial(baseColorFactor=list(c[:3]) + [1.0], metallicFactor=0.05, roughnessFactor=0.7)
        sc.add(pyrender.Mesh.from_trimesh(m, material=mat, smooth=False))
    a, e = math.radians(az), math.radians(el)
    d = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    yfov = 0.5; dist = extent / (2 * math.tan(yfov / 2)) * 1.25
    pose = _look_at(np.asarray(center) + d * dist, center)
    sc.add(pyrender.PerspectiveCamera(yfov=yfov, znear=dist / 50, zfar=dist * 10), pose=pose)
    sc.add(pyrender.DirectionalLight(intensity=3.0), pose=pose)
    r = pyrender.OffscreenRenderer(*size)
    try:
        col, _ = r.render(sc)
    finally:
        r.delete()
    return col


def _sheet(tiles, labels, cols, path, title=''):
    from PIL import Image, ImageDraw
    h, w = tiles[0].shape[:2]; rows = math.ceil(len(tiles) / cols); top = 26 if title else 0
    out = Image.new('RGB', (w * cols, h * rows + top), 'white'); dr = ImageDraw.Draw(out)
    if title: dr.text((8, 6), title, fill=(0, 0, 0))
    for k, (t, lab) in enumerate(zip(tiles, labels)):
        x, y = (k % cols) * w, (k // cols) * h + top; out.paste(Image.fromarray(t), (x, y))
        dr.rectangle([x, y, x + w - 1, y + h - 1], outline=(200, 200, 200)); dr.text((x + 6, y + 4), lab, fill=(0, 0, 0))
    Path(path).parent.mkdir(parents=True, exist_ok=True); out.save(path)
    return str(path)


def joint_sheet(a, path):
    """Object `a` (asset frame) with each movable joint at its range's start, middle and end (others at zero)."""
    from .assets import object as oa
    meshes = {p['name']: oa.part_mesh(p) for p in a['parts']}; color = {p['name']: oa._color(p.get('color')) for p in a['parts']}
    movable = [p for p in a['parts'] if p.get('parent') and (p.get('joint') or {}).get('type', 'fixed').lower() in ('revolute', 'prismatic')]
    if not movable: return None
    tiles, labels = [], []
    for p in movable:
        jd = p['joint']; jn = oa.joint_name(p); lo, hi = oa._joint_range(jd); rev = jd.get('type').lower() == 'revolute'
        mid = oa.posed(a, {jn: (lo + hi) / 2}, meshes); allm = np.vstack([m.vertices for m in mid.values()])
        oc = (allm.min(0) + allm.max(0)) / 2; side = mid[p['name']].centroid - oc
        az = math.degrees(math.atan2(side[1], side[0])) + 35     # look from the moving part's side, a little off-axis
        for v in (lo, (lo + hi) / 2, hi):
            M = oa.posed(a, {jn: v}, meshes); allv = np.vstack([m.vertices for m in M.values()])
            c = (allv.min(0) + allv.max(0)) / 2; ext = float(np.ptp(allv, axis=0).max()) * 1.2
            items = [(m, color[n] if n != p['name'] else [0.85, 0.3, 0.2]) for n, m in M.items()]
            floor = __import__('trimesh').creation.box(extents=[ext * 8, ext * 8, 0.0004]); floor.apply_translation([c[0], c[1], -0.0002])
            tiles.append(render(items + [(floor, [0.82, 0.82, 0.8])], c, ext, az=az, el=50))
            labels.append(f"{jn} = {math.degrees(v):.0f} deg" if rev else f"{jn} = {v * 1000:.1f} mm")
    return _sheet(tiles, labels, 3, path, f"{a.get('name', 'object')}: moving part in red, grey floor = the surface it rests on")


def connections_sheet(assets, sup_z, path):
    """Close-ups of every cable attachment and inserted connector, world frame (assets with resolved poses)."""
    import trimesh
    from . import scene as S
    from .assets import cable as C, object as oa
    from .rrd import tube
    items, focus = [], []
    for a in assets:
        if a['type'] in ('object', 'rigid_box'):
            Ra, ta = S._asset_world(a, sup_z); T = np.eye(4); T[:3, :3] = Ra.as_matrix(); T[:3, 3] = ta
            parts = oa.posed(a) if a['type'] == 'object' else {'': S._part_mesh_asset(a, '')}
            cols = {p['name']: oa._color(p.get('color')) for p in a.get('parts', [])}
            for n, m in parts.items():
                m = m.copy(); m.apply_transform(T); items.append((m, cols.get(n, oa._color(a.get('rgb')))))
            ins = (a.get('pose') or {}).get('inserted_into')
            if ins: focus.append((f"{a['name']} in {ins}", ta + Ra.apply(oa.mate(a)[0])))
        elif a['type'] == 'cable':
            Rc, tc = S._asset_world(a, sup_z); c = Rc.apply(C.centerline(a)) + tc; r = float(a.get('radius', 0.0018))
            v, f = tube(c, r, 12); items.append((trimesh.Trimesh(v, f, process=False), oa._color(a.get('color', [0.1, 0.1, 0.1]))))
            for at in a.get('attach', []):
                focus.append((f"{a['name']} {at.get('end', 'end')} -> {at['to']}", c[0] if at.get('end', 'end') == 'start' else c[-1]))
    if not focus: return None
    floor = trimesh.creation.box(extents=[2.0, 2.0, 0.0004]); floor.apply_translation([0.6, 0.0, sup_z - 0.0002])
    tiles, labels = [], []
    for lab, p in focus:
        for az in (-60, 30):
            tiles.append(render(items + [(floor, [0.85, 0.85, 0.83])], p, 0.05, az=az, el=30)); labels.append(f"{lab} (az {az})")
    return _sheet(tiles, labels, 2, path, 'connections: 5 cm close-ups, two views each')


def scene_previews(spec, out: Path) -> dict:
    """All previews for a built multi-asset spec (poses resolved, cables snapped). {name: path} or {'error': msg}."""
    from . import scene as S
    assets = S.asset_list(spec); sup_z = spec.get('support', {}).get('z', 0.0); res = {}
    try:
        for a in assets:
            if a['type'] == 'object':
                p = joint_sheet(a, out / 'preview' / f"joints_{a['name']}.png")
                if p: res[f"joints_{a['name']}"] = p
        if S.is_multi(spec):
            p = connections_sheet(assets, sup_z, out / 'preview' / 'connections.png')
            if p: res['connections'] = p
    except Exception as e:                      # no GL context: previews are a convenience, not part of the scene
        res['error'] = f'{type(e).__name__}: {e}'
    return res
