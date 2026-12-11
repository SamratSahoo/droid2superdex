"""Rectangular cloth sheet (towel, napkin, cloth): a flat triangle-mesh shell.

asset params: {"type": "cloth_sheet", "length": L (along the asset x), "width": W, "res": 0.006}
"""
import json, numpy as np
from .common import material, shell_prefab, shell_overrides, mesh_json


def sheet_mesh(L, W, h):
    nx, ny = int(np.ceil(L / h)), int(np.ceil(W / h))
    X, Y = np.meshgrid(np.linspace(-L / 2, L / 2, nx + 1), np.linspace(-W / 2, W / 2, ny + 1), indexing='ij')
    P = np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)]; idx = lambda i, j: i * (ny + 1) + j; T = []
    for i in range(nx):
        for j in range(ny):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            T += [[a, b, c], [a, c, d]] if (i + j) % 2 == 0 else [[a, b, d], [b, c, d]]
    return P, np.asarray(T)


def build(spec, objdir):
    a = spec['asset']; m = material(spec)
    P, T = sheet_mesh(a['length'], a['width'], a.get('res', 0.006))
    json.dump(mesh_json(P, T), open(objdir / 'obj.mochi.json', 'w'))
    prefab = shell_prefab('obj', './obj.mochi.json', m, f'Cloth sheet {a["length"]} x {a["width"]} m shell (droid2superdex).')
    ov, tun = shell_overrides(m)
    return {'prefab': prefab, 'overrides': ov, 'tunables': tun, 'info': {'nodes': len(P), 'tris': len(T), 'kind': 'shell'}}
