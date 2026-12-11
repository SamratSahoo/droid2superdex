"""Shared pieces for asset builders: shell (cloth) prefabs and the tunable-parameter table."""
import json, numpy as np

# Default material/contact for cloth shells. Values from the towel and t-shirt work: a soft knit membrane
# (shears easily), soft bending, 2 mm contact skin, self-contact on, sharp penalty (no visible overlap).
SHELL_DEFAULTS = {'mu_m': 120.0, 'lam': 120.0, 'bend': 1e-5, 'bend_ratio': 3.5, 'area_density': 0.3, 'damping': 0.01, 'mu': 0.8,
                  'pc_radius': 0.002, 'pad': 0.002, 'smooth': 0.0005, 'penalty': 1e11, 'self_excl': 2.0, 'pc_tri': 'P1Q6', 'mass_damping': 0.0}
SHELL_TUNABLES = {   # name: (override path under actors.shell[name=obj], key in material dict, lower, upper, log-scale)
    'mu_m': ('material.membraneMu', 20.0, 3000.0, True),
    'lam': ('material.membraneLambda', 20.0, 3000.0, True),
    'bend': ('material.bendingAlpha', 1e-7, 1e-2, True),
    'area_density': ('material.density', 0.05, 1.5, True),
    'damping': ('material.stiffnessDampingCoefficient', 0.0, 0.1, False),
    'mu': ('contact.coulombFrictionCoefficient', 0.1, 2.0, False),
}


def shell_prefab(name, mesh_file, m, comment, render_model=None):
    a = {'name': name, 'shape': mesh_file,
         'material': {'membraneLambda': m['lam'], 'membraneMu': m['mu_m'], 'bendingAlpha': m['bend'], 'bendingBeta': m['bend'] * m['bend_ratio'],
                      'density': m['area_density'], 'massDampingCoefficient': m['mass_damping'], 'stiffnessDampingCoefficient': m['damping']},
         'colliderType': 'PointCloud', 'layer': 'Obj',
         'pointCloudCollider': {'radius': m['pc_radius'], 'selfContact': True, 'selfContactExclusionRatio': m['self_excl'],
                                **({'colliderTriangleElementType': m['pc_tri']} if m.get('pc_tri') else {})},
         'contact': {'coulombFrictionCoefficient': m['mu'], 'penaltyCoefficient': m['penalty'], 'penaltySmoothingHalfDistance': m['smooth'],
                     'collidingPenaltyThresholdPadding': m['pad']}}
    if render_model: a['renderModel'] = render_model
    return {'_comment': comment, 'actors': {'shell': [a]}}


def shell_overrides(m, name='obj'):
    ov, tun = [], {}
    for k, (path, lo, hi, log) in SHELL_TUNABLES.items():
        tun[k] = {'index': len(ov), 'path': f'actors.shell[name={name}].{path}', 'value': m[k], 'lo': lo, 'hi': hi, 'log': log}
        ov.append({'path': tun[k]['path'], 'value': str(m[k])})
    # bending beta follows alpha through bend_ratio: expose it as a dependent override
    tun['bend_beta'] = {'index': len(ov), 'path': f'actors.shell[name={name}].material.bendingBeta', 'value': m['bend'] * m['bend_ratio'],
                        'follows': 'bend', 'ratio': m['bend_ratio']}
    ov.append({'path': tun['bend_beta']['path'], 'value': str(m['bend'] * m['bend_ratio'])})
    return ov, tun


def material(spec, defaults=SHELL_DEFAULTS):
    m = dict(defaults); m.update(spec.get('material', {})); m.update(spec.get('contact', {})); return m


def mesh_json(nodes, tris):
    return {'element_size': 3, 'coordinates': np.round(np.asarray(nodes), 6).ravel().tolist(), 'connectivity': np.asarray(tris).ravel().tolist()}
