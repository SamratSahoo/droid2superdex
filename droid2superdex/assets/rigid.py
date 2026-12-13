"""Rigid box (block, box, book...): mass, friction and size are the tunables.

asset params: {"type": "rigid_box", "size": [sx, sy, sz], "mass": kg, "mu": 0.6, "contact": {...SuperDex ContactParams...}}
"""
import json, numpy as np, trimesh


def rigid_contact(a, mu):
    from .object import RIGID_CONTACT, check_contact
    return dict(RIGID_CONTACT, **check_contact(a.get('contact', {}), f"asset {a.get('name', 'obj')}"), coulombFrictionCoefficient=mu)


def build(spec, objdir):
    from ..scene import tet_box, save_glb
    a = spec['asset']; sx, sy, sz = a['size']; mass = a.get('mass', 0.3); mu = a.get('mu', 0.6)
    json.dump(tet_box([-sx / 2, -sy / 2, 0], [sx / 2, sy / 2, sz], max(min(sx, sy, sz) / 2, 0.01)), open(objdir / 'obj.mochi.json', 'w'))
    m = trimesh.creation.box(extents=[sx, sy, sz]); m.apply_translation([0, 0, sz / 2]); save_glb(m, objdir / 'obj.glb', a.get('rgb', (0.7, 0.4, 0.2)))
    I = [mass * (sy * sy + sz * sz) / 12, 0, 0, mass * (sx * sx + sz * sz) / 12, 0, mass * (sx * sx + sy * sy) / 12]
    prefab = {'_comment': f'Rigid box {a["size"]} m, {mass} kg (droid2superdex).',
              'actors': {'rigid': [{'name': 'obj', 'shape': './obj.mochi.json', 'renderModel': './obj.glb', 'colliderType': 'Box',
                                    'mass': mass, 'centerOfMass': [0, 0, sz / 2], 'momentOfInertia': I,
                                    'contact': rigid_contact(a, mu)}]}}
    tun = {'mass': {'index': 0, 'path': 'actors.rigid[name=obj].mass', 'value': mass, 'lo': 0.02, 'hi': 5.0, 'log': True},
           'mu': {'index': 1, 'path': 'actors.rigid[name=obj].contact.coulombFrictionCoefficient', 'value': mu, 'lo': 0.1, 'hi': 1.5, 'log': False}}
    ov = [{'path': tun[k]['path'], 'value': str(tun[k]['value'])} for k in ('mass', 'mu')]
    return {'prefab': prefab, 'overrides': ov, 'tunables': tun, 'info': {'kind': 'rigid'},
            'probes': [{'kind': 'BodyPose', 'target': 'obj/obj'}]}   # prefab spawned as 'obj' -> actor 'obj/obj' (what score.object_bodies reads)
