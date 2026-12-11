"""Two-layer t-shirt shell (front/back panels sewn at the side, underarm, sleeve-top and shoulder seams; hem,
neck and cuffs open), optionally pre-folded lengthwise (sleeves stacked) with a rolled edge.

asset params: {"type": "tshirt", "body_len", "body_width", "sleeve_len", "sleeve_angle", "armhole", "res": 0.012,
               "layer_gap": 0.004, "fold_lengthwise": false, "fold_radius": optional}
Asset frame: centred on the body, hem at -x, neck at +x, layers in z.
"""
import json, numpy as np
from .common import material, shell_prefab, shell_overrides, mesh_json
from . import shirt_mesh


def shirt_nodes(a):
    p = dict(a); p['res'] = a.get('res', 0.012)
    nodes, tris, info = shirt_mesh.mesh(p); nodes[:, 0] -= a['body_len'] / 2
    if a.get('fold_lengthwise'):
        Rf = a.get('fold_radius', a.get('layer_gap', 0.004) * 1.1)
        for i in np.where(nodes[:, 1] < 0)[0]:
            s, off = -nodes[i, 1], nodes[i, 2]
            if s <= np.pi * Rf:
                ph = s / Rf; C = np.array([-Rf * np.sin(ph), Rf - Rf * np.cos(ph)]); n = np.array([np.sin(ph), np.cos(ph)])
            else:
                C = np.array([s - np.pi * Rf, 2 * Rf]); n = np.array([0.0, -1.0])
            nodes[i, 1:] = C + off * n
    return nodes, tris, info


def build(spec, objdir):
    a = spec['asset']; m = material(spec, dict(__import__('droid2superdex.assets.common', fromlist=['x']).SHELL_DEFAULTS, area_density=0.15))
    nodes, tris, info = shirt_nodes(a)
    json.dump(mesh_json(nodes, tris), open(objdir / 'obj.mochi.json', 'w'))
    prefab = shell_prefab('obj', './obj.mochi.json', m, 'Two-layer t-shirt shell (droid2superdex): front/back sewn at the seams.')
    ov, tun = shell_overrides(m)
    return {'prefab': prefab, 'overrides': ov, 'tunables': tun,
            'info': {'nodes': int(info['n_nodes']), 'tris': int(info['n_tris']), 'seam_nodes': int(info['n_seam']), 'kind': 'shell'}}
