"""Two-layer t-shirt shell mesh.

The shirt is laid flat in its own frame: x runs from the hem (x = 0) to the shoulders (x = body_len),
y across the chest (centred), the two layers (front on top, back below) are `gap` apart in z.
The front and back panels share the nodes on the sewn seams (side seams, underarm seams, the top of
the sleeves and the shoulders); the hem, the neck opening and the sleeve cuffs are open edges, so
the shirt is a real closed-ish garment surface (a tube with sleeves), not a flat sheet.

outline(p) -> list of (polygon vertices, seam flags per polygon edge)
mesh(p)    -> nodes (N,3), triangles (M,3), info
"""
import numpy as np
from scipy.spatial import Delaunay


class Path:
    """Minimal even-odd point-in-polygon (replaces matplotlib.path.Path)."""
    def __init__(self, poly): self.p = np.asarray(poly, float)
    def contains_points(self, pts, radius=0.0):
        pts = np.asarray(pts, float); x, y = pts[:, 0][:, None], pts[:, 1][:, None]
        a = self.p; b = np.roll(a, -1, 0)
        cond = (a[:, 1] > y) != (b[:, 1] > y)
        xi = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / np.where(b[:, 1] == a[:, 1], 1e-30, b[:, 1] - a[:, 1])
        return (np.sum(cond & (x < xi), axis=1) % 2) == 1


def outline(p):
    """Closed CCW outline and per-edge seam flags (edge i runs poly[i] -> poly[i+1])."""
    L, W = p['body_len'], p['body_width']           # hem to shoulder line, chest width
    sl = p['sleeve_len']                             # sleeve length along its axis
    sh = p.get('shoulder_width', W * 0.85)           # shoulder-to-shoulder
    nw, nd = p.get('neck_width', 0.18), p.get('neck_depth', 0.03)
    ua = L - p.get('armhole', 0.22)                  # x of the underarm point
    ang = np.radians(p.get('sleeve_angle', 25.0))    # sleeve axis tilt from straight out (+y), toward the hem
    S = np.array([L, sh / 2]); U = np.array([ua, W / 2])
    d = np.array([-np.sin(ang), np.cos(ang)])
    Sc, Uc = S + d * sl, U + d * sl * 0.75
    # right half, hem centre -> neck centre; flag = edge starting at that point is a sewn seam
    half = [((0.0, 0.0), False), ((0.0, W / 2), True), (tuple(U), True), (tuple(Uc), False),
            (tuple(Sc), True), (tuple(S), True), ((L, nw / 2), False), ((L - nd, 0.0), None)]
    R = [np.array(q) for q, _ in half]; F = [f for _, f in half][:-1]       # 7 edges
    Lh = [q * [1, -1] for q in R][::-1]                                     # neck centre -> hem centre (left half)
    poly = R + Lh[1:-1]                                                      # drop duplicate centre points
    seam = F + F[::-1]                                                       # right edges, then mirrored left edges
    # right half: edges R0..R6 (R6->R7 = neck->neck centre), then left: neck centre->..->hem point, closing to R0
    assert len(seam) == len(poly), (len(seam), len(poly))
    return np.array(poly), seam


def mesh(p):
    h = p['res']; gap = p.get('layer_gap', 0.004)
    poly, seam = outline(p)
    # boundary samples, spacing ~h; remember which polygon edge each sample lies on
    bpts, bseam = [], []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / h)))
        for k in range(n):
            bpts.append(a + (b - a) * k / n)
            # a vertex sample (k == 0) is a seam node if either adjacent edge is a seam
            prev = seam[i - 1]
            bseam.append(seam[i] or (k == 0 and prev))
    bpts = np.array(bpts); bseam = np.array(bseam)
    # merge duplicate boundary samples (polygon vertices that coincide, e.g. the two hem/neck centre points)
    keep = np.ones(len(bpts), bool)
    for i in range(len(bpts)):
        if keep[i]:
            dup = np.where(np.linalg.norm(bpts - bpts[i], axis=1) < 1e-9)[0]
            for j in dup[dup > i]: keep[j] = False; bseam[i] |= bseam[j]
    bpts, bseam = bpts[keep], bseam[keep]
    # interior: hex-ish grid, kept >= 0.6 h from the boundary
    path = Path(poly)
    xs = np.arange(poly[:, 0].min(), poly[:, 0].max() + h, h)
    ys = np.arange(poly[:, 1].min(), poly[:, 1].max() + h, h * np.sqrt(3) / 2)
    G = np.array([[x + (h / 2 if j % 2 else 0), y] for j, y in enumerate(ys) for x in xs])
    G = G[path.contains_points(G)]
    dmin = np.array([_dist_to_poly(g, poly) for g in G])
    G = G[dmin > 0.6 * h]
    P2 = np.r_[bpts, G]; nb = len(bpts)
    tri = Delaunay(P2).simplices
    cen = P2[tri].mean(1)
    # drop slivers outside the concave outline (centroid test with exact path)
    inside = path.contains_points(P2[tri].mean(1))
    tri = tri[inside]
    # drop degenerate slivers (Delaunay joins collinear boundary samples along straight seams)
    a, b, c = P2[tri[:, 0]], P2[tri[:, 1]], P2[tri[:, 2]]
    area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    tri = tri[area > 0.02 * h * h]
    # orient CCW in 2D
    a, b, c = P2[tri[:, 0]], P2[tri[:, 1]], P2[tri[:, 2]]
    cr = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    tri[cr < 0] = tri[cr < 0][:, [0, 2, 1]]
    # two layers: front (top, z=+gap/2) owns every 2D node; back (z=-gap/2) duplicates the non-seam nodes
    N2 = len(P2)
    is_seam = np.zeros(N2, bool); is_seam[:nb] = bseam
    back_id = np.full(N2, -1)
    nxt = N2
    for i in range(N2):
        if not is_seam[i]:
            back_id[i] = nxt; nxt += 1
        else:
            back_id[i] = i
    nodes = np.zeros((nxt, 3))
    nodes[:N2, :2] = P2; nodes[:N2, 2] = np.where(is_seam, 0.0, gap / 2)
    for i in range(N2):
        if not is_seam[i]:
            nodes[back_id[i], :2] = P2[i]; nodes[back_id[i], 2] = -gap / 2
    tri_back = back_id[tri][:, [0, 2, 1]]
    # a back triangle whose three nodes are all seam nodes would duplicate a front triangle: drop it
    allseam = is_seam[tri].all(1)
    T = np.r_[tri, tri_back[~allseam]]
    info = {'n_front': N2, 'n_nodes': nxt, 'n_seam': int(is_seam.sum()), 'n_tris': len(T),
            'outline': poly.tolist(), 'seam_edges': seam}
    return nodes, T, info


def _dist_to_poly(g, poly):
    d = np.inf
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        e = b - a; t = np.clip(np.dot(g - a, e) / max(np.dot(e, e), 1e-12), 0, 1)
        d = min(d, np.linalg.norm(g - (a + t * e)))
    return d


if __name__ == '__main__':
    import json, sys, cv2
    p = {'body_len': 0.68, 'body_width': 0.50, 'sleeve_len': 0.20, 'res': 0.012}
    n, t, info = mesh(p)
    print({k: v for k, v in info.items() if k not in ('outline', 'seam_edges')})
    print('seam flags', info['seam_edges'])
    S = 900; img = np.full((int(1.0 * S), int(1.2 * S), 3), 255, np.uint8)
    xy = lambda q: (int((q[1] + 0.6) * S), int((0.9 - q[0]) * S))
    for tr in t[: info['n_tris']]:
        pts = np.array([xy(n[i]) for i in tr], np.int32)
        cv2.polylines(img, [pts], True, (200, 200, 200) if n[tr, 2].mean() < 0 else (120, 120, 255), 1)
    for i in np.where(n[:, 2] == 0)[0]: cv2.circle(img, xy(n[i]), 3, (0, 0, 255), -1)
    po = np.array(info['outline'])
    for i in range(len(po)):
        cv2.line(img, xy(po[i]), xy(po[(i + 1) % len(po)]), (0, 160, 0) if info['seam_edges'][i] else (0, 0, 0), 2)
    cv2.imwrite(sys.argv[1] if len(sys.argv) > 1 else 'shirt_mesh.png', img)
