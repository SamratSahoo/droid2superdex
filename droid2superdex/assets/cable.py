"""Cable (charging cord, rope, wire): a SuperDex rod. Tunables: bending stiffness, mass per length, friction, damping.

asset params: {"type": "cable", "length": 1.2, "radius": 0.0018, "res": 0.01,
               "shape": "coil" | "line" | "path",
               "coil_radius": 0.04,            (coil: innermost loop radius; loops spiral outwards, side by side)
               "path": [[x, y], ...],          (path: centreline in the asset frame, resampled to `res`; [x, y, z] keeps heights)
               "attach": [{"end": "start" | "end", "to": "<rigid asset name>"}]}   (multi-asset scenes only)

The centreline lies flat on the support (z = radius in the asset frame). A coil is an Archimedean spiral whose
loops sit one cable diameter (+10 %) apart, so the initial shape has no self-contact. `attach` joins a cable end to
a rigid asset or an object part (a plug, a connector, a charger brick): the build moves that end of the centreline to
the point where the cord leaves the part, runs it straight out of the face for a short lead, then eases it down to
the support, and ties the end node and end-element orientation to the part (a cord moulded into its plug). The exit
point is the object's "cable_exit" {"part", "origin", "axis" (outward)} if given; otherwise the back of a connector
(opposite its "mate" axis) or, for other parts, the face toward the cable. The traced path only has to end near
the part: the build fails if it ends more than 5 cm away.
"""
import json, math, numpy as np

DEFAULTS = {'linear_density': 0.02,        # kg/m (USB charging cable ~15-30 g/m)
            'bend': 2e-5,                  # N m^2 flexural stiffness EI (thin PVC cable ~1e-5 .. 1e-4)
            'twist_ratio': 0.8,            # torsional stiffness GJ = ratio * EI
            'axial': 1e3,                  # N axial stiffness EA (nearly inextensible)
            'damping': 0.01,               # stiffness-proportional damping
            'mu': 0.6}


def centerline(a):
    L, res, r = float(a['length']), float(a.get('res', 0.01)), float(a.get('radius', 0.0018))
    shape = a.get('shape', 'coil')
    if shape == 'line':
        n = max(2, int(math.ceil(L / res)) + 1); x = np.linspace(0, L, n); pts = np.c_[x, np.zeros(n)]
    elif shape == 'coil':
        r0, gap = float(a.get('coil_radius', 0.04)), 2.2 * r          # loop spacing: one diameter + 10 %
        b = gap / (2 * math.pi)
        th = np.linspace(0, 1, 20000) ** 0.5 * 400.0                    # dense in theta, then arc-length resample
        rr = r0 + b * th; p = np.c_[rr * np.cos(th), rr * np.sin(th)]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        if s[-1] < L: raise ValueError('coil too short: raise coil_radius or lower length')
        n = max(2, int(math.ceil(L / res)) + 1); sq = np.linspace(0, L, n)
        pts = np.c_[np.interp(sq, s, p[:, 0]), np.interp(sq, s, p[:, 1])]
        pts -= pts.mean(0)                                             # asset origin at the coil centre
    elif shape == 'path':
        p = np.asarray(a['path'], float)
        if p.shape[1] == 3:                                            # 3D centreline (e.g. ends lifted to a plug): kept as given
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            n = max(2, int(math.ceil(s[-1] / res)) + 1); sq = np.linspace(0, s[-1], n)
            return np.c_[[np.interp(sq, s, p[:, k]) for k in range(3)]].T
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        n = max(2, int(math.ceil(s[-1] / res)) + 1); sq = np.linspace(0, s[-1], n)
        pts = np.c_[np.interp(sq, s, p[:, 0]), np.interp(sq, s, p[:, 1])]
    else:
        raise ValueError(f"cable shape must be 'coil', 'line' or 'path', not {shape!r}")
    return np.c_[pts, np.full(len(pts), r)]


def material(a, m):
    d = dict(DEFAULTS); d.update({k: v for k, v in m.items() if k in DEFAULTS})
    r = float(a.get('radius', 0.0018)); ei = float(d['bend'])
    return {'linearDensity': d['linear_density'], 'linearRotationalInertia': d['linear_density'] * r * r / 2,
            'axialStiffness': d['axial'], 'torsionalStiffness': d['twist_ratio'] * ei, 'flexuralStiffness': [ei, ei],
            'stiffnessDampingCoefficient': d['damping']}, d


def build(spec, objdir):
    a = spec['asset']; r = float(a.get('radius', 0.0018))
    pts = centerline(a); n = len(pts)
    # current SuperDex model format (the legacy 'element_size' format only allows triangles and tets); the element
    # frames are generated on load (discrete Bishop frame) since none are given
    mesh = {'mesh': {'nodesPerElement': 2, 'coordinates': np.round(pts, 7).ravel().tolist(), 'connectivity': [i for k in range(n - 1) for i in (k, k + 1)]}}
    json.dump(mesh, open(objdir / 'obj.mochi.json', 'w'))
    mat, d = material(a, spec.get('material', {}))
    actor = {'name': 'obj', 'shape': './obj.mochi.json', 'material': mat,
             'colliderType': 'PointCloud', 'pointCloudCollider': {'radius': r, 'selfContact': True},
             'contact': {'coulombFrictionCoefficient': d['mu']}}   # contact through the point cloud at the cable radius
    prefab = {'_comment': f'Cable {a["length"]} m, radius {r * 1000:.1f} mm, {a.get("shape", "coil")} ({n} nodes) (droid2superdex).',
              'actors': {'rod': [actor]}}
    P = 'actors.rod[name=obj]'
    tun = {'bend': {'index': 0, 'path': f'{P}.material.flexuralStiffness', 'value': d['bend'], 'lo': 1e-6, 'hi': 1e-3, 'log': True, 'vec2': True},
           'linear_density': {'index': 1, 'path': f'{P}.material.linearDensity', 'value': d['linear_density'], 'lo': 0.005, 'hi': 0.1, 'log': True},
           'mu': {'index': 2, 'path': f'{P}.contact.coulombFrictionCoefficient', 'value': d['mu'], 'lo': 0.1, 'hi': 1.5, 'log': False},
           'damping': {'index': 3, 'path': f'{P}.material.stiffnessDampingCoefficient', 'value': d['damping'], 'lo': 0.0, 'hi': 0.1, 'log': False},
           'twist': {'index': 4, 'path': f'{P}.material.torsionalStiffness', 'value': d['twist_ratio'] * d['bend'], 'follows': 'bend', 'ratio': d['twist_ratio']}}
    ov = [{'path': tun[k]['path'], 'value': json.dumps([tun[k]['value']] * 2) if tun[k].get('vec2') else str(tun[k]['value'])}
          for k in ('bend', 'linear_density', 'mu', 'damping', 'twist')]
    return {'prefab': prefab, 'overrides': ov, 'tunables': tun,
            'info': {'kind': 'rod', 'nodes': n, 'radius': r, 'length': float(a['length'])}}
