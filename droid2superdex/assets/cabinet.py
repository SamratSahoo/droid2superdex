"""Articulated drawer cabinet (filing cabinet with one sliding drawer + handle), from the DROID drawer episode.

asset params (all from make_cabinet): W, H, D, split, h_handle, handle_from_top, handle_bar [half-length, radius],
handle_standoff, handle_lat, post, color, drawer_mass, coulomb, viscous, travel, limit_stiffness, limit_damping,
mu_handle. Origin: bottom of the front face, centred; +x into the cabinet; the drawer opens along -x.
Tunables: drawer joint coulomb / viscous friction, drawer mass, handle friction.
"""
import json, os, numpy as np, trimesh

YUP = trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
DEFAULTS = {'W': 0.375, 'H': 0.71, 'D': 0.69, 'split': 0.36, 'h_handle': 0.19, 'handle_from_top': 0.09, 'handle_bar': [0.065, 0.0075],
            'handle_standoff': 0.032, 'handle_lat': 0.0, 'color': [0.69, 0.66, 0.53], 'drawer_mass': 8.0, 'coulomb': 20.0, 'viscous': 5.0,
            'travel': 0.6, 'limit_stiffness': 5000, 'limit_damping': 50, 'mu_handle': 0.5,
            'counter_len': 2.6, 'counter_depth': 0.65, 'counter_height': 0.92}


def tet_box(lo, hi, h):
    """Structured tet mesh of the box [lo, hi] with spacing <= h, as a .mochi.json dict."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = np.maximum(1, np.ceil((hi - lo) / h).astype(int))
    g = [np.linspace(lo[i], hi[i], n[i] + 1) for i in range(3)]
    X, Y, Z = np.meshgrid(*g, indexing='ij')
    P = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    idx = lambda i, j, k: (i * (n[1] + 1) + j) * (n[2] + 1) + k
    tets = []
    for i in range(n[0]):
        for j in range(n[1]):
            for k in range(n[2]):
                v = [idx(i + a, j + b, k + c) for a, b, c in
                     [(0,0,0),(1,0,0),(1,1,0),(0,1,0),(0,0,1),(1,0,1),(1,1,1),(0,1,1)]]
                for t in [(0,1,2,6),(0,2,3,6),(0,3,7,6),(0,7,4,6),(0,4,5,6),(0,5,1,6)]:
                    q = [v[x] for x in t]
                    a, b, c, d = P[q]
                    if np.dot(np.cross(b - a, c - a), d - a) < 0: q[2], q[3] = q[3], q[2]
                    tets.append(q)
    return {'element_size': 4, 'coordinates': np.round(P, 6).ravel().tolist(), 'connectivity': np.asarray(tets).ravel().tolist()}


def bx(lo, hi, color):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    m = trimesh.creation.box(extents=hi - lo, transform=trimesh.transformations.translation_matrix((lo + hi) / 2))
    m.visual.face_colors = np.r_[np.asarray(color) * 255, 255].astype(np.uint8)
    return m


def cyl(p0, p1, r, color):
    m = trimesh.creation.cylinder(radius=r, segment=[p0, p1], sections=16)
    m.visual.face_colors = np.r_[np.asarray(color) * 255, 255].astype(np.uint8)
    return m


def save_glb(meshes, path):
    m = trimesh.util.concatenate(meshes)
    m.apply_transform(YUP)
    m.export(path)


def box_inertia(m, e):
    a, b, c = e
    return [m * (b * b + c * c) / 12, 0, 0, m * (a * a + c * c) / 12, 0, m * (a * a + b * b) / 12]


def make(p, out):
    os.makedirs(f'{out}/render', exist_ok=True); os.makedirs(f'{out}/collision', exist_ok=True)
    W, H, D, S, hh = p['W'], p['H'], p['D'], p['split'], p['h_handle']
    t = 0.012                       # sheet thickness
    beige, dark, metal, white = p['color'], np.array(p['color']) * 0.8, [0.72, 0.72, 0.70], [0.95, 0.95, 0.93]
    # ---- body: shell, top drawer (fixed), divider rails; render only
    body = [bx([0, -W/2, 0], [D, -W/2 + t, H], beige), bx([0, W/2 - t, 0], [D, W/2, H], beige),
            bx([0, -W/2, H - t], [D, W/2, H], beige), bx([D - t, -W/2, 0], [D, W/2, H], beige),
            bx([0, -W/2, 0], [D, W/2, 0.012], beige),
            bx([0, -W/2, S - 0.006], [0.02, W/2, S + 0.006], dark)]                   # divider rail
    # top drawer (closed, part of the body): front, handle, label holder + card
    ztop0, ztop1 = S + 0.008, H - 0.012
    body += [bx([-0.018, -W/2 + 0.01, ztop0], [0, W/2 - 0.01, ztop1], beige)]
    zth = ztop1 - p['handle_from_top']
    body += handle_meshes(zth, p, metal)
    body += [bx([-0.022, -0.045, zth + 0.035], [-0.018, 0.045, zth + 0.095], metal),
             bx([-0.024, -0.038, zth + 0.04], [-0.021, 0.038, zth + 0.09], white)]
    # inside darkness so the open drawer shows a cavity
    body += [bx([0.02, -W/2 + t, 0.012], [D - t, W/2 - t, 0.014], [0.15, 0.15, 0.14])]
    save_glb(body, f'{out}/render/body.glb')
    json.dump(tet_box([0.0, -W/2, 0.0], [D, W/2, H], 0.05), open(f'{out}/collision/body.mochi.json', 'w'))
    # ---- bottom drawer: front panel (collides), tray (render), label holder
    z0, z1 = p.get('drawer_z0', 0.014), S - 0.008
    tray = D - 0.07
    dr = [bx([-0.018, -W/2 + 0.01, z0], [0, W/2 - 0.01, z1], beige),
          bx([0, -W/2 + 0.025, z0 + 0.01], [tray, -W/2 + 0.03, z1 - 0.06], metal),
          bx([0, W/2 - 0.03, z0 + 0.01], [tray, W/2 - 0.025, z1 - 0.06], metal),
          bx([0, -W/2 + 0.025, z0 + 0.01], [tray, W/2 - 0.025, z0 + 0.016], [0.35, 0.35, 0.33]),
          bx([tray - 0.006, -W/2 + 0.025, z0 + 0.01], [tray, W/2 - 0.025, z1 - 0.06], metal),
          # hanging-file rails along the sides (the bars seen in the open drawer)
          bx([0, -W/2 + 0.03, z1 - 0.07], [tray, -W/2 + 0.04, z1 - 0.06], [0.5, 0.5, 0.5]),
          bx([0, W/2 - 0.04, z1 - 0.07], [tray, W/2 - 0.03, z1 - 0.06], [0.5, 0.5, 0.5]),
          bx([-0.022, p.get('handle_lat', 0.0) - 0.045, hh + 0.035], [-0.018, p.get('handle_lat', 0.0) + 0.045, hh + 0.075], metal)]
    save_glb(dr, f'{out}/render/drawer_bottom.glb')
    json.dump(tet_box([-0.018, -W/2 + 0.01, z0], [0, W/2 - 0.01, z1], 0.012), open(f'{out}/collision/drawer_bottom_front.mochi.json', 'w'))
    # ---- bottom handle: bar + two end posts, all colliding (the robot grasps an end post)
    hl = p.get('handle_lat', 0.0)
    hb, r = p['handle_bar']
    off = p['handle_standoff']
    ps = p.get('post', 0.015)              # post cross-section (square) [m]
    yp = hb - ps / 2                       # post centre, from the bar centre
    save_glb([cyl([0, -hb, 0], [0, hb, 0], r, metal),
              bx([-r, -yp - ps/2, -ps/2], [0.08, -yp + ps/2, ps/2], metal),
              bx([-r, yp - ps/2, -ps/2], [0.08, yp + ps/2, ps/2], metal)], f'{out}/render/handle_bottom.glb')
    json.dump(tet_box([-r, -hb, -r], [r, hb, r], 0.003), open(f'{out}/collision/handle_bottom.mochi.json', 'w'))
    PL = 0.08 - r                       # posts run from the bar 8 cm back (into the drawer front), so the standoff can be tuned
    json.dump(tet_box([-PL / 2, -ps / 2, -ps / 2], [PL / 2, ps / 2, ps / 2], 0.0025), open(f'{out}/collision/handle_post.mochi.json', 'w'))

    from .object import check_contact
    extra = check_contact(p.get('contact') or {}, 'cabinet')
    contact = {'coulombFrictionCoefficient': p['mu_handle'], 'penaltyCoefficient': 1e11, **extra}
    m = p['drawer_mass']; com = [tray / 2 - 0.02, 0, (z0 + z1) / 2 - 0.05]
    prefab = {
        '_comment': 'Two-drawer letter filing cabinet recreated from DROID GuptaLab 2023-05-28 17:06:11. '
                    'Origin: bottom of the front face, centred; +x into the cabinet, +z up. The bottom drawer '
                    'slides out along -x (drawer_joint q < 0 is open). Generated by make_cabinet.py from ' + json.dumps(p),
        'actors': {'articulated': [{
            'name': 'file_cabinet',
            'joints': [
                {'name': 'body_joint', 'type': 'Hard'},
                {'name': 'drawer_joint', 'type': 'Prismatic', 'axis': [1, 0, 0],
                 'minLimit': [-p['travel'], 0, 0], 'maxLimit': [0, 0, 0],
                 'friction': {'viscous': p['viscous'], 'coulomb': p['coulomb']},
                 'limitStiffness': p['limit_stiffness'], 'limitDamping': p['limit_damping']},
                {'name': 'handle_joint', 'type': 'Hard', 'parentLinkFromJoint': {'translation': [-off, hl, hh]}},
                {'name': 'post_r_joint', 'type': 'Hard', 'parentLinkFromJoint': {'translation': [r + PL / 2, -yp, 0]}},
                {'name': 'post_l_joint', 'type': 'Hard', 'parentLinkFromJoint': {'translation': [r + PL / 2, yp, 0]}},
            ],
            'links': [
                {'name': 'body', 'parentLink': -1, 'colliderType': 'None', 'density': 300,
                 'renderModel': './render/body.glb', 'shape': './collision/body.mochi.json'},
                {'name': 'drawer_bottom', 'parentLink': 0, 'colliderType': 'Box', 'mass': m,
                 'centerOfMass': com, 'momentOfInertia': box_inertia(m, [tray, W - 0.05, z1 - z0]),
                 'renderModel': './render/drawer_bottom.glb', 'shape': './collision/drawer_bottom_front.mochi.json',
                 'contact': {'coulombFrictionCoefficient': 0.5, 'penaltyCoefficient': 1e11, **extra}},
                {'name': 'handle_bottom', 'parentLink': 1, 'colliderType': 'Box', 'mass': 0.1,
                 'centerOfMass': [0, 0, 0], 'momentOfInertia': [1e-4, 0, 0, 1e-5, 0, 1e-4],
                 'renderModel': './render/handle_bottom.glb', 'shape': './collision/handle_bottom.mochi.json',
                 'contact': contact},
                {'name': 'handle_post_r', 'parentLink': 2, 'colliderType': 'Box', 'mass': 0.03,
                 'centerOfMass': [0, 0, 0], 'momentOfInertia': [1e-5, 0, 0, 1e-5, 0, 1e-5],
                 'shape': './collision/handle_post.mochi.json', 'contact': contact},
                {'name': 'handle_post_l', 'parentLink': 2, 'colliderType': 'Box', 'mass': 0.03,
                 'centerOfMass': [0, 0, 0], 'momentOfInertia': [1e-5, 0, 0, 1e-5, 0, 1e-5],
                 'shape': './collision/handle_post.mochi.json', 'contact': contact},
            ]}]}}
    json.dump(prefab, open(f'{out}/file_cabinet.mochi_prefab', 'w'), indent=1)

    # ---- counter (static rigid) in its own frame: origin on the front top edge's midpoint, +x back, +z up
    cw, cd, ch = p['counter_len'], p['counter_depth'], p['counter_height']
    top = [bx([0, -cw/2, -0.035], [cd, cw/2, 0], [0.80, 0.66, 0.42]),
           bx([0.02, -cw/2, -ch], [cd, cw/2, -0.035], white)]
    save_glb(top, f'{out}/render/counter.glb')
    json.dump(tet_box([0, -cw/2, -0.04], [cd, cw/2, 0], 0.05), open(f'{out}/collision/counter.mochi.json', 'w'))
    floor = [bx([-1.5, -2.0, -0.02], [1.5, 2.0, 0], [0.42, 0.42, 0.44])]
    save_glb(floor, f'{out}/render/floor.glb')


def handle_meshes(z, p, color, y=0.0):
    hb, off = p['handle_bar'], p['handle_standoff']
    return [cyl([-off, y - hb[0], z], [-off, y + hb[0], z], hb[1], color),
            cyl([0, y - hb[0] + 0.006, z], [-off, y - hb[0] + 0.006, z], 0.005, color),
            cyl([0, y + hb[0] - 0.006, z], [-off, y + hb[0] - 0.006, z], 0.005, color)]




def build(spec, objdir):
    p = dict(DEFAULTS); p.update({k: v for k, v in spec['asset'].items() if k != 'type'})
    make(p, str(objdir))
    pre = json.load(open(objdir / 'file_cabinet.mochi_prefab')); art = pre['actors']['articulated'][0]; art['name'] = 'obj'
    for l in art['links']:
        for k in ('renderModel', 'shape'):
            if k in l: l[k] = l[k]   # already relative to objdir
    tun = {'coulomb': ('joints[name=drawer_joint].friction.coulomb', p['coulomb'], 0.0, 200.0, False),
           'viscous': ('joints[name=drawer_joint].friction.viscous', p['viscous'], 0.0, 100.0, False),
           'drawer_mass': ('links[name=drawer_bottom].mass', p['drawer_mass'], 0.5, 30.0, True),
           'mu_handle': ('links[name=handle_bottom].contact.coulombFrictionCoefficient', p['mu_handle'], 0.1, 1.5, False)}
    tunables, ov = {}, []
    for k, (path, v, lo, hi, log) in tun.items():
        tunables[k] = {'index': len(ov), 'path': f'actors.articulated[name=obj].{path}', 'value': v, 'lo': lo, 'hi': hi, 'log': log}
        ov.append({'path': tunables[k]['path'], 'value': str(v)})
    probes = [{'kind': 'BodyPose', 'target': f'obj/obj/{l}'} for l in ('body', 'drawer_bottom', 'handle_bottom')]
    probes += [{'kind': 'JointState', 'target': 'obj/obj/drawer_joint'}, {'kind': 'ContactForce', 'target': 'obj/obj/handle_bottom'}]
    return {'prefab': pre, 'overrides': ov, 'tunables': tunables, 'probes': probes, 'info': {'kind': 'articulated'}}
