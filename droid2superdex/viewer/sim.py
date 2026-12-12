"""Interactive SuperDex simulation of a tuned asset (superdex.physics Python bindings).

Rebuilds the episode's tuned scene - support surface + the asset with the tuned material - in a live
superdex.physics scene (no robot), steps it in real time and lets a client grab nodes (spring drag, as SuperDex
Studio's PhysicsDragController does, applied as external forces so it works for shells too) or poke them.
"""
import json, math, threading, time
from pathlib import Path
import numpy as np
import superdex.physics as sdp

_INIT = False


def _init():
    global _INIT
    if not _INIT:
        sdp.initialize(num_worker_threads=-1); _INIT = True


def _tf(xy_z, yaw=0.0):
    q = [0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]
    return sdp.TransformRT(rotation=q, translation=list(xy_z))


class InteractiveSim:
    def __init__(self, simdir: Path, values: dict = None, dt=1 / 60, max_nodes=2500):
        _init()
        self.simdir = Path(simdir); self.values = values or {}; self.dt = dt
        self.spec = json.loads((self.simdir / 'spec.json').read_text())
        # every scene except a single cloth goes through SuperDex's own prefab loader (cloth keeps its coarse fast path)
        self.multi = 'assets' in self.spec or self.spec.get('asset', {}).get('type') not in ('cloth_sheet', 'tshirt')
        self.lock = threading.Lock(); self.grab = None; self.pokes = []; self.paused = False; self.gust = None; self.pin = None
        self.holds = []                              # parts the user holds in place (a second hand), multi path only
        self.joints, self.colors, self.focus, self.extent, self.cloth = [], None, None, None, True   # defaults (single cloth path)
        self.drag_k, self.drag_c = 40.0, 0.6        # N/m and N s/m per grabbed node (scaled by the grab size)
        self.objdir = self.simdir / 'obj' if self.multi else self._coarse(max_nodes)
        self.build()

    def _coarse(self, max_nodes):
        """Interactive copy of a big cloth asset at a coarser mesh (shell material is per-area, so it carries over)."""
        info = json.loads((self.simdir / 'obj/info.json').read_text()); a = self.spec['asset']
        if info.get('kind') != 'shell' or info.get('nodes', 0) <= max_nodes or 'res' not in a and a['type'] != 'cloth_sheet':
            return self.simdir / 'obj'
        from ..scene import BUILDERS
        spec = json.loads(json.dumps(self.spec)); spec['asset']['res'] = a.get('res', 0.006) * math.sqrt(info['nodes'] / max_nodes)
        out = self.simdir / 'viewer_obj'; out.mkdir(exist_ok=True)
        r = BUILDERS[a['type']](spec, out); (out / 'obj.mochi_prefab').write_text(json.dumps(r['prefab']))
        (out / 'info.json').write_text(json.dumps(r['info'])); return out

    # ------------------------------------------------------------------ scene
    def build(self):
        self._new_scene()
        if self.multi: return self._build_multi()
        self._build_single()

    def _new_scene(self):
        self.scene = sdp.create_scene('droid2superdex viewer')
        self.scene.set_gravity([0.0, 0.0, -9.81])   # Mochi defaults to Y-up; DROID / SuperDex scenes here are Z-up
        sp = self.scene.get_solver_params(); sp.non_linear_solver.max_iter = 2
        # interactive budget: cap the Krylov solve and the Newton step's wall time (accuracy traded for real time)
        sp.linear_solver.max_iter = 60; sp.linear_solver.rel_tol = 1e-3
        sp.non_linear_solver.max_elapsed_time_seconds = self.dt * 0.8
        sp.linear_solver.verbosity = sdp.VerbosityLevel.ERROR; sp.non_linear_solver.verbosity = sdp.VerbosityLevel.ERROR
        try: sp.experimental_eval.implicit_normal_force_for_dissipation = True
        except Exception: pass
        self.scene.set_solver_params(sp)
        s = self.spec.get('support', {'type': 'none'})
        if s['type'] != 'none':
            shp = sdp.load_shape_from_file(str(self.simdir / 'support/table.mochi.json'))
            c = sdp.ContactParams() if hasattr(sdp, 'ContactParams') else None
            kw = dict(name='table', shape=shp, world_from_local=_tf(list(s.get('center', [0.7, 0])) + [s['z']]), is_static=True,
                      collider_type=sdp.ColliderType.SDF)   # BOX assumes a shape centred on its origin; the table's top is at the origin
            if c is not None: c.coulomb_friction_coefficient = s.get('mu', 1.25); kw['contact'] = c
            self.support = self.scene.create_rigid_actor(**kw)

    def _build_single(self):
        task = json.loads((self.simdir / 'replay.superdex_task').read_text())['resetState'][0]['parentFromSpawn']
        q = task['rotation']; self.pose = sdp.TransformRT(rotation=q, translation=task['translation'])
        pre = json.loads((self.objdir / 'obj.mochi_prefab').read_text())['actors']
        if pre.get('shell'):
            self.kind = 'shell'; a = pre['shell'][0]; m = dict(a['material'])
            v = self.values
            if 'mu_m' in v: m['membraneMu'] = float(v['mu_m'])
            if 'lam' in v: m['membraneLambda'] = float(v['lam'])
            if 'bend' in v: m['bendingBeta'] = float(v['bend']) * m['bendingBeta'] / m['bendingAlpha']; m['bendingAlpha'] = float(v['bend'])
            if 'area_density' in v: m['density'] = float(v['area_density'])
            if 'damping' in v: m['stiffnessDampingCoefficient'] = float(v['damping'])
            p = sdp.experimental.ShellActorParams(); p.name = 'obj'
            p.shape = sdp.load_shape_from_file(str(self.objdir / a['shape']))
            mm = p.material
            mm.membrane_mu, mm.membrane_lambda = m['membraneMu'], m['membraneLambda']
            mm.bending_alpha, mm.bending_beta, mm.density = m['bendingAlpha'], m['bendingBeta'], m['density']
            mm.stiffness_damping_coefficient = m.get('stiffnessDampingCoefficient', 0.01); p.material = mm
            pc = p.point_cloud_collider; pc.radius = max(0.004, a['pointCloudCollider']['radius']); pc.self_contact = True   # interactive contact skin
            pc.self_contact_exclusion_ratio = a['pointCloudCollider'].get('selfContactExclusionRatio', 2.0); p.point_cloud_collider = pc
            ct = p.contact; ct.coulomb_friction_coefficient = float(v.get('mu', a['contact']['coulombFrictionCoefficient']))
            # interactive contact: SuperDex defaults (the strict replay contact - 1e11 penalty, 0.5 mm smoothing - is ~10x slower)
            p.contact = ct
            p.world_from_local = self.pose
            self.obj = sdp.experimental.create_shell_actor(self.scene, p)
            mj = json.loads((self.objdir / a['shape']).read_text())
            self.tris = np.asarray(mj['connectivity'], np.int32).reshape(-1, 3); self.rest = np.asarray(mj['coordinates'], float).reshape(-1, 3)
            self.obj.register_query(sdp.QueryType.NODE_POSITIONS)
        elif pre.get('rigid'):
            self.kind = 'rigid'; a = pre['rigid'][0]
            shp = sdp.load_shape_from_file(str(self.simdir / 'obj' / a['shape']))
            c = sdp.ContactParams(); c.coulomb_friction_coefficient = float(self.values.get('mu', a['contact']['coulombFrictionCoefficient']))
            self.obj = self.scene.create_rigid_actor(name='obj', shape=shp, world_from_local=self.pose, collider_type=sdp.ColliderType.BOX,
                                                     mass=float(self.values.get('mass', a['mass'])), center_of_mass=a['centerOfMass'],
                                                     moment_of_inertia=a['momentOfInertia'], contact=c)
            mj = json.loads((self.simdir / 'obj' / a['shape']).read_text())
            self.rest = np.asarray(mj['coordinates'], float).reshape(-1, 3); self.tris = _tet_surface(np.asarray(mj['connectivity']).reshape(-1, 4))
        else:
            raise NotImplementedError('interactive viewer supports shell and rigid assets (articulated: use SuperDex Studio)')
        self.t = 0.0
        self.scene.step(0.0)   # queries are filled after a step (zero-length is fine)

    def _build_multi(self):
        """Several assets: the built prefab (all assets, their constraints) loaded by SuperDex itself, with the trial's
        values applied through the tuner's override paths. The client gets one combined mesh: cloth surfaces, cable
        tubes and rigid-body surfaces, in that order of the prefab's actors."""
        from ..rrd import mesh_nodes, tube
        pre = json.loads((self.objdir / 'obj.mochi_prefab').read_text())
        tun = json.loads((self.simdir / 'tunables.json').read_text())
        for k, v in self.values.items():
            if k in tun: _set_path(pre, tun[k]['path'], [float(v)] * 2 if tun[k].get('vec2') else float(v))
            for k2, t2 in tun.items():
                if t2.get('follows') == k and k2 not in self.values:
                    _set_path(pre, t2['path'], [float(v) * t2['ratio']] * 2 if t2.get('vec2') else float(v) * t2['ratio'])
            beta = k[:-len('bend')] + 'bend_beta' if k.endswith('bend') else None
            if beta in tun and beta not in self.values: _set_path(pre, tun[beta]['path'], float(v) * tun[beta]['ratio'])
        prefab = sdp.prefab.load_from_json_string(json.dumps(pre), str(self.objdir))
        spawn = json.loads((self.simdir / 'replay.superdex_task').read_text())['resetState'][0]['parentFromSpawn']
        pp = sdp.prefab.PrefabParams(); pp.name = 'obj'; pp.rotation = spawn.get('rotation', [0, 0, 0, 1]); pp.translation = spawn['translation']
        res = sdp.prefab.add_to_scene(prefab, self.scene, pp)
        by_name = {a['name']: (kind, a) for kind, lst in pre['actors'].items() for a in lst}
        colors = self._asset_colors()
        self.parts, tris, cols, start = [], [], [], 0
        self.joints = []                     # movable joints: name, articulated actor, index in its pose, range, units
        def add(part, t):
            nonlocal start
            part['start'] = start; self.parts.append(part); tris.append(t + start)
            cols.append(np.tile(part.get('color', [0.85, 0.75, 0.25]), (part['nv'], 1))); start += part['nv']
        for actor in res.actors:
            name = actor.get_name().split('/', 1)[-1]; kind, a = by_name[name]
            if kind == 'articulated':
                links = {self.scene.get_actor(h).get_name().split('/')[-1]: self.scene.get_actor(h) for h in actor.get_nested_link_actors()}
                k = 0
                for j, l in zip(a['joints'], a['links']):
                    jt = j['type']
                    if jt == 'Free': k += 6
                    elif jt in ('Revolute', 'Prismatic'):
                        self.joints.append({'name': f"{name}/{j['name']}", 'actor': actor, 'index': k, 'lo': j['minLimit'][0], 'hi': j['maxLimit'][0],
                                            'units': 'deg' if jt == 'Revolute' else 'mm'}); k += 1
                    elif jt == 'Spherical': k += 3
                    rm = l.get('renderModel') or l.get('shape')
                    v, t, c = _render_mesh(self.objdir / rm[2:], colors.get(f"{name}/{l['name']}"))
                    add(dict(kind='link', actor=links[l['name']], name=f"{name}/{l['name']}", rest=v, nv=len(v), color=c), t)
                continue
            if kind == 'shell':
                mj = json.loads((self.objdir / a['shape'][2:]).read_text()); rest = mesh_nodes(mj)
                t = np.asarray(mj['connectivity'], np.int32).reshape(-1, 3); actor.register_query(sdp.QueryType.NODE_POSITIONS)
                part = dict(kind='shell', rest=rest, nv=len(rest), color=colors.get(name, [0.85, 0.75, 0.25]))
            elif kind == 'rod':
                rest = mesh_nodes(json.loads((self.objdir / a['shape'][2:]).read_text()))
                radius = (a.get('pointCloudCollider') or {}).get('radius', 0.002); _, t = tube(rest, radius)
                part = dict(kind='rod', rest=rest, radius=radius, nv=len(rest) * 8, sides=8, color=colors.get(name, [0.08, 0.08, 0.09]))
            elif kind == 'rigid':
                if a.get('renderModel'):
                    rest, t, c = _render_mesh(self.objdir / a['renderModel'][2:], colors.get(name))
                else:
                    mj = json.loads((self.objdir / a['shape'][2:]).read_text()); rest = mesh_nodes(mj); c = colors.get(name, [0.7, 0.45, 0.25])
                    m = mj.get('mesh', mj); el = np.asarray(m['connectivity']).reshape(-1, m.get('nodesPerElement', m.get('element_size', 4)))
                    t = _tet_surface(el) if el.shape[1] == 4 else el.astype(np.int32)
                part = dict(kind='rigid', rest=rest, nv=len(rest), color=c)
            else:
                raise NotImplementedError(f'interactive viewer: {kind} actors are not supported yet (use SuperDex Studio)')
            part.update(actor=actor, name=name); add(part, t)
            continue
            if kind == 'shell':
                mj = json.loads((self.objdir / a['shape'][2:]).read_text()); rest = mesh_nodes(mj)
                t = np.asarray(mj['connectivity'], np.int32).reshape(-1, 3); actor.register_query(sdp.QueryType.NODE_POSITIONS)
                part = dict(kind='shell', rest=rest, nv=len(rest))
            elif kind == 'rod':
                rest = mesh_nodes(json.loads((self.objdir / a['shape'][2:]).read_text()))
                radius = (a.get('pointCloudCollider') or {}).get('radius', 0.002); _, t = tube(rest, radius)
                part = dict(kind='rod', rest=rest, radius=radius, nv=len(rest) * 8, sides=8)
            elif kind == 'rigid':
                mj = json.loads((self.objdir / a['shape'][2:]).read_text()); rest = mesh_nodes(mj)
                m = mj.get('mesh', mj); el = np.asarray(m['connectivity']).reshape(-1, m.get('nodesPerElement', m.get('element_size', 4)))
                t = _tet_surface(el) if el.shape[1] == 4 else el.astype(np.int32)
                part = dict(kind='rigid', rest=rest, nv=len(rest))
            else:
                raise NotImplementedError(f'interactive viewer: {kind} actors in multi-asset scenes are not supported yet (use SuperDex Studio)')
        self.kind = ' + '.join(sorted({f"{p['name'].split('/')[0]} ({p['kind'] if p['kind'] != 'link' else 'object'})" for p in self.parts}))
        self.tris = np.concatenate(tris).astype(np.int32); self.rest = np.zeros((start, 3)); self.colors = np.concatenate(cols).astype(np.float32)
        self.t = 0.0; self.scene.step(0.0); self._prev = self.positions()
        x = self._prev; self.focus = ((x.min(0) + x.max(0)) / 2).tolist(); self.extent = float(np.ptp(x, axis=0).max())
        self.cloth = any(p['kind'] == 'shell' for p in self.parts)

    def _asset_colors(self):
        """Display colour per actor / link name: object parts from their spec, others from 'rgb' / 'color'."""
        out = {}
        for a in (self.spec.get('assets') or [dict(self.spec.get('asset', {}), name='obj')]):
            n = a.get('name', 'obj'); c = a.get('rgb') or a.get('color')
            if c is not None: out[n] = _rgb(c)
            for p in a.get('parts', []):
                if p.get('color') is not None: out[f"{n}/{p['name']}"] = _rgb(p['color'])
        return out

    # -- joints (sliders in the viewer) --------------------------------------------------------------------
    def joint_values(self):
        out = {}
        for j in self.joints:
            q = np.zeros(j['actor'].get_num_dofs(), np.float32); j['actor'].get_articulated_pose(q); v = float(q[j['index']])
            out[j['name']] = math.degrees(v) if j['units'] == 'deg' else v * 1000
        return out

    def set_joint(self, name, value):
        """Move one joint (degrees or mm) by setting the object's joint pose, other joints and the base unchanged."""
        with self.lock:
            j = next(x for x in self.joints if x['name'] == name); a = j['actor']
            v = math.radians(float(value)) if j['units'] == 'deg' else float(value) / 1000
            v = min(max(v, j['lo']), j['hi'])
            q = np.zeros(a.get_num_dofs(), np.float32); a.get_articulated_pose(q); q[j['index']] = v
            a.set_articulated_pose_from_joints(q); a.set_articulated_joint_velocities(np.zeros(a.get_num_dofs(), np.float32))

    def joint_specs(self):
        conv = lambda j, v: math.degrees(v) if j['units'] == 'deg' else v * 1000
        return [{'name': j['name'], 'lo': conv(j, j['lo']), 'hi': conv(j, j['hi']), 'units': j['units']} for j in self.joints]

    def _part_positions(self, p):
        from scipy.spatial.transform import Rotation as R
        a = p['actor']; T = a.get_root_transform()
        rot = R.from_quat(list(T.rotation)); tr = np.asarray(list(T.translation))
        if p['kind'] == 'shell':
            x = np.asarray(a.get_node_positions_local(), float).reshape(-1, 3)
            return rot.apply(x) + tr if a.has_root_transform() else x
        if p['kind'] == 'link':
            return rot.apply(p['rest']) + tr
        if p['kind'] == 'rod':
            from ..rrd import tube
            n = len(p['rest']); d = np.zeros(3 * n, np.float32); ax = np.zeros(3 * (n - 1), np.float32); a.get_rod_pose(d, ax)
            c = rot.apply(p['rest'] + d.reshape(-1, 3)) + tr; p['centre'] = c
            return tube(c, p['radius'], p['sides'])[0]
        return rot.apply(p['rest']) + tr

    def _locate(self, v):
        """Combined vertex index -> (part, local node index)."""
        for p in self.parts:
            if p['start'] <= v < p['start'] + p['nv']:
                k = v - p['start']; return p, (k // p['sides'] if p['kind'] == 'rod' else 0 if p['kind'] == 'link' else k)
        raise IndexError(v)

    def _multi_forces(self):
        """{part index: {local node: force}} from gust, grab and pokes (velocity from the last two frames)."""
        x = self.positions(); v = (x - self._prev) / self.dt; self._prev = x
        F = {}
        def add(p, node, f):
            i = self.parts.index(p); F.setdefault(i, {}); F[i][node] = F[i].get(node, 0) + f
        if self.gust and self.t < self.gust['until']:
            for p in self.parts:
                nodes = range(len(p['rest'])) if p['kind'] in ('shell', 'rod') else [0]
                for nd in nodes: add(p, nd, self.gust['f'] / len(nodes))
        elif self.gust: self.gust = None
        if self.grab is not None:
            g = self.grab; f = self.drag_k * (g['target'] - x[g['anchor']]) - self.drag_c * v[g['anchor']]
            p, nd = self._locate(g['anchor'])
            if p['kind'] == 'shell':   # spread over the grabbed patch, as for a single cloth
                nodes = g['nodes']; f = f / max(1, len(nodes)) * min(len(nodes), 12)
                for k in nodes: add(p, int(k), f)
            else: add(p, nd, f)
        for h in self.holds:   # a hand holding a part: stiff, well-damped spring to where it was taken
            f = 300.0 * (h['target'] - x[h['node']]) - 6.0 * v[h['node']]; add(h['part'], h['local'], f)
        live = []
        for pk in self.pokes:
            if self.t < pk['until']:
                live.append(pk); p, nd = self._locate(pk['node']); add(p, nd, pk['dir'] * pk['N'])
        self.pokes = live
        return F

    def reset(self):
        with self.lock:
            self.grab = None; self.pokes = []; self.holds = []; self.build()

    # ------------------------------------------------------------------ state
    def positions(self) -> np.ndarray:
        if self.multi: return np.concatenate([self._part_positions(p) for p in self.parts])
        if self.kind == 'shell':
            x = np.asarray(self.obj.get_node_positions_local(), float).reshape(-1, 3)
            T = self.obj.get_root_transform()
            if self.obj.has_root_transform():
                from scipy.spatial.transform import Rotation as R
                x = R.from_quat(list(T.rotation)).apply(x) + np.asarray(list(T.translation))
            return x
        T = self.obj.get_root_transform(); from scipy.spatial.transform import Rotation as R
        return R.from_quat(list(T.rotation)).apply(self.rest) + np.asarray(list(T.translation))

    def velocities(self):
        return np.asarray(self.obj.get_node_velocities_local(), float).reshape(-1, 3) if self.kind == 'shell' else None

    # ------------------------------------------------------------------ interaction
    def set_grab(self, node: int, target, radius=0.02):
        with self.lock:
            x = self.positions()
            if self.multi:
                p, nd = self._locate(node)
                nodes = (np.nonzero(np.linalg.norm(x[p['start']:p['start'] + p['nv']] - x[node], axis=1) <= radius)[0]
                         if p['kind'] == 'shell' else np.array([nd]))
                self.grab = {'nodes': nodes, 'anchor': node, 'target': np.asarray(target, float)}; return
            d = np.linalg.norm(x - x[node], axis=1)
            nodes = np.nonzero(d <= radius)[0] if self.kind == 'shell' else np.array([node])
            self.grab = {'nodes': nodes, 'anchor': node, 'target': np.asarray(target, float), 'offset': x[nodes] - x[node]}

    def move_grab(self, target):
        with self.lock:
            if self.grab: self.grab['target'] = np.asarray(target, float)

    def toggle_hold(self, node: int):
        """Hold the touched part where it is (a stiff spring on that point), or let go if it is already held."""
        with self.lock:
            if not self.multi: return False
            p, nd = self._locate(node)
            held = [h for h in self.holds if h['part'] is p]
            if held:
                self.holds = [h for h in self.holds if h['part'] is not p]; p['actor'].clear_external_forces(); return False
            self.holds.append({'part': p, 'node': node, 'local': nd, 'target': self.positions()[node].copy()}); return True

    def release(self):
        with self.lock:
            self.grab = None
            if self.multi:
                for p in self.parts: p['actor'].clear_external_forces()
            elif self.kind == 'shell': self.obj.clear_external_forces()

    def poke(self, node: int, direction, newtons=2.0, seconds=0.15, radius=0.02):
        with self.lock:
            self.pokes.append({'node': int(node), 'dir': np.asarray(direction, float) / max(1e-9, np.linalg.norm(direction)),
                               'N': float(newtons), 'until': self.t + seconds, 'radius': radius})

    def set_gust(self, direction, newtons=1.0, seconds=0.5):
        with self.lock:
            d = np.asarray(direction, float); self.gust = {'f': d / max(1e-9, np.linalg.norm(d)) * newtons, 'until': self.t + seconds}

    def corner_node(self):
        x = self.positions(); return int(np.argmin(x[:, 0] + x[:, 1]))

    def _forces(self):
        F = {}
        if self.gust and self.t < self.gust['until']:
            n = len(self.rest); f = self.gust['f'] / n
            F = {i: f.copy() for i in range(n)} if self.kind == 'shell' else {0: self.gust['f'].copy()}
        elif self.gust: self.gust = None
        if self.grab is None and not self.pokes: return F
        x = self.positions()
        if self.grab is not None:
            g = self.grab; tgt = g['target'] + g['offset']; xn = x[g['nodes']]
            v = self.velocities(); vn = v[g['nodes']] if v is not None else 0
            f = (self.drag_k * (tgt - xn) - self.drag_c * vn) / max(1, len(g['nodes'])) * min(len(g['nodes']), 12)
            for n, fi in zip(g['nodes'], f): F[int(n)] = F.get(int(n), 0) + fi
        live = []
        for p in self.pokes:
            if self.t < p['until']:
                live.append(p); nodes = np.nonzero(np.linalg.norm(x - x[p['node']], axis=1) <= p['radius'])[0] if self.kind == 'shell' else [p['node']]
                for n in nodes: F[int(n)] = F.get(int(n), 0) + p['dir'] * p['N'] / len(nodes)
        self.pokes = live
        return F

    def step(self):
        with self.lock:
            if self.paused: return
            if self.multi:
                F = self._multi_forces()
                for i, p in enumerate(self.parts):
                    a, f = p['actor'], F.get(i)
                    if not f: a.clear_external_forces(); continue
                    if p['kind'] in ('rigid', 'link'):   # a rigid body or one part of an object: force on its centre
                        a.set_external_forces_on_dofs([0, 1, 2], np.sum(list(f.values()), axis=0).tolist()); continue
                    per = 4 if p['kind'] == 'rod' else 3      # rod DOFs are interleaved x, y, z, twist per node
                    idx = np.array(sorted(f)); dofs = (idx[:, None] * per + np.arange(3)).ravel()
                    a.set_external_forces_on_dofs(dofs.tolist(), np.concatenate([f[k] for k in idx]).tolist())
                self.scene.step(self.dt); self.t += self.dt; return
            F = self._forces()
            if self.kind == 'shell':
                if F:
                    idx = np.array(sorted(F)); dofs = (idx[:, None] * 3 + np.arange(3)).ravel()
                    self.obj.set_external_forces_on_dofs(dofs.tolist(), np.concatenate([F[i] for i in idx]).tolist())
                else:
                    self.obj.clear_external_forces()
            elif self.kind == 'rigid':
                if F:
                    f = np.sum(list(F.values()), axis=0); self.obj.set_external_forces_on_dofs([0, 1, 2], f.tolist())
                else:
                    self.obj.clear_external_forces()
            self.scene.step(self.dt); self.t += self.dt


def _rgb(c):
    if isinstance(c, str):
        c = c.lstrip('#'); return [int(c[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return [float(x) for x in c[:3]]


def _render_mesh(path, color=None):
    """(vertices Z-up, triangles, colour) of a render model (GLB, written Y-up) or a SuperDex shape file."""
    import trimesh
    path = Path(path)
    if path.suffix == '.glb':
        m = trimesh.load(str(path), force='mesh'); m.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
        if color is None:
            try: color = (np.asarray(m.visual.face_colors[:, :3], float).mean(0) / 255).tolist()
            except Exception: color = [0.7, 0.7, 0.72]
        return np.asarray(m.vertices, float), np.asarray(m.faces, np.int32), color
    from ..rrd import mesh_nodes
    mj = json.loads(path.read_text()); m = mj.get('mesh', mj)
    return mesh_nodes(mj), np.asarray(m['connectivity'], np.int32).reshape(-1, 3), color or [0.7, 0.7, 0.72]


def _set_path(doc, path, value):
    """Set a tuner-style override path ('actors.rod[name=cable].material.flexuralStiffness') in a prefab dict."""
    import re
    node = doc; parts = path.split('.')
    for i, part in enumerate(parts):
        m = re.fullmatch(r'(\w+)\[name=([^\]]+)\]', part)
        last = i == len(parts) - 1
        if m:
            node = next(x for x in node[m.group(1)] if x.get('name') == m.group(2))
        elif last:
            node[part] = value
        else:
            node = node.setdefault(part, {})


def _tet_surface(tets):
    from collections import Counter
    faces = np.r_[tets[:, [0, 2, 1]], tets[:, [0, 1, 3]], tets[:, [0, 3, 2]], tets[:, [1, 2, 3]]]
    key = Counter(map(tuple, np.sort(faces, 1)))
    return np.array([f for f in faces if key[tuple(sorted(f))] == 1], np.int32)
