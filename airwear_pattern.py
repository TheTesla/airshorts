"""Sewing/welding pattern (SVG + DXF, scale 1:1) for the garments in airwear.py.

    pip install bpy xyzcadrs numba scipy shapely
    python airwear_pattern.py shorts --out out/          # one garment
    python airwear_pattern.py all --out out/ --compare   # method comparison

Works for any implicit surface, there is no garment specific drafting:

  1. mesh the surface in the middle between the foils, trim the openings
  2. cut it into panels, starting with front/back; a panel that cannot be
     flattened within --tol is cut again at whichever candidate seam helps most
  3. flatten each panel as rigidly as possible (ARAP): foil bends but hardly
     stretches, so lengths have to survive, not angles
  4. draw cut line, seam line, matching notches and the dot welds

Both foils of the chamber use the same pattern: cut every panel twice.
"""

import argparse
import math
import os
import time
from collections import defaultdict
from dataclasses import replace

import bpy    # must come before bmesh when bpy is a pip module
import bmesh
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon

import airwear as aw

# --------------------------------------------------------------------------
# Mesh helpers
# --------------------------------------------------------------------------

def compact(v, t):
    used, t = np.unique(t, return_inverse=True)
    return v[used], t.reshape(-1, 3)


def slice_mesh(v, t, value, eps=0.12):
    """Insert the zero line of `value` as mesh edges. Vertices closer than
    eps (cm) are moved onto the line instead, which avoids slivers.
    Returns (vertices, triangles, side of each triangle as bool)."""
    v = v.copy()
    f = np.array([value(p) for p in v])
    for i in np.nonzero(abs(f) < 3 * eps)[0]:
        g = np.array([value(v[i] + 1e-4 * d) - f[i] for d in np.eye(3)]) / 1e-4
        step = f[i] * g / max(g @ g, 1e-12)
        if np.linalg.norm(step) < eps:
            v[i] -= step
            f[i] = 0.0
    points, new, out, side = list(v), {}, [], []

    def crossing(a, b):
        key = (min(a, b), max(a, b))
        if key not in new:
            s = f[a] / (f[a] - f[b])
            new[key] = len(points)
            points.append(v[a] + s * (v[b] - v[a]))
        return new[key]

    for tri in t:
        polys = {1: [], -1: []}
        for k in range(3):
            a, b = tri[k], tri[(k + 1) % 3]
            for s in (1, -1):
                if s * f[a] >= 0:
                    polys[s].append(a)
            if f[a] * f[b] < 0:
                c = crossing(a, b)
                polys[1].append(c)
                polys[-1].append(c)
        for s, p in polys.items():
            if len(p) < 3 or max(s * f[i] if i < len(f) else 0 for i in p) <= 0:
                continue
            for k in range(1, len(p) - 1):
                out.append((p[0], p[k], p[k + 1]))
                side.append(s > 0)
    return np.array(points), np.array(out), np.array(side)


def components(t):
    parent = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    edge = {}
    for i, tri in enumerate(t):
        for k in range(3):
            e = tuple(sorted((tri[k], tri[k - 1])))
            if e in edge:
                parent[find(i)] = find(edge[e])
            else:
                edge[e] = i
                find(i)
    root = np.array([find(i) for i in range(len(t))])
    return [np.nonzero(root == r)[0] for r in np.unique(root)]


def boundary_loops(t):
    """Directed boundary loops as vertex lists."""
    directed = {(tri[k], tri[(k + 1) % 3]) for tri in t.tolist() for k in range(3)}
    follow = {a: b for a, b in directed if (b, a) not in directed}
    loops = []
    while follow:
        start, b = follow.popitem()
        loop = [start]
        while b != start:
            loop.append(b)
            b = follow.pop(b)
        loops.append(loop)
    return loops


def is_disc(t):
    edges = {tuple(sorted((tri[k], tri[k - 1]))) for tri in t.tolist() for k in range(3)}
    return len(np.unique(t)) - len(edges) + len(t) == 1


def design_surface(g, res):
    """Trimmed middle surface with clean triangles."""
    trimmed = g.cuts[g.cuts[:, 0] != aw.CLOSURE]    # the plackets are foil, too
    cuts = trimmed.copy()
    cuts[np.abs(cuts[:, 1:4]).sum(axis=1) > 0, 4] += 4.0     # mesh past the openings
    v, t = aw.middle_surface(replace(g, cuts=cuts), res)
    bm = bmesh.new()
    vs = [bm.verts.new(p) for p in v]
    for tri in t:
        bm.faces.new([vs[i] for i in tri])
    bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary], sides=6)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    aw.collapse_short(bm, 0.4 * res)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.verts.index_update()
    v = np.array([p.co[:] for p in bm.verts])
    t = np.array([[p.index for p in f.verts] for f in bm.faces])
    bm.free()

    def trim(p):
        return aw.to_opening(*p, aw.distance(*p, g.bones)[1], trimmed)

    v, t, keep = slice_mesh(v, t, trim)
    t = t[keep]
    t = t[max(components(t), key=len)]
    return compact(v, t)


# --------------------------------------------------------------------------
# Flattening
# --------------------------------------------------------------------------

def frames(v, t):
    """Each triangle laid flat in its own plane: (n, 3, 2)."""
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    x = b - a
    lx = np.linalg.norm(x, axis=1)
    x = x / lx[:, None]
    n = np.cross(b - a, c - a)
    y = np.cross(n / np.linalg.norm(n, axis=1)[:, None], x)
    p = np.zeros((len(t), 3, 2))
    p[:, 1, 0] = lx
    p[:, 2, 0] = np.einsum("ij,ij->i", c - a, x)
    p[:, 2, 1] = np.einsum("ij,ij->i", c - a, y)
    return p


def stretch(v, t, uv):
    """Singular values of the map 3D -> pattern, and triangle areas."""
    p = frames(v, t)
    m = np.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]], axis=2)
    q = np.stack([uv[t[:, 1]] - uv[t[:, 0]], uv[t[:, 2]] - uv[t[:, 0]]], axis=2)
    j = q @ np.linalg.inv(m)
    return np.linalg.svd(j, compute_uv=False), np.linalg.det(j), \
        0.5 * abs(np.linalg.det(m))


def quality(v, t, uv):
    s, det, area = stretch(v, t, uv)
    err = np.maximum(abs(s[:, 0] - 1), abs(s[:, 1] - 1))
    o = np.argsort(err)
    cum = np.cumsum(area[o]) / area.sum()
    return {"mean": float((err * area).sum() / area.sum()),
            "p95": float(err[o][np.searchsorted(cum, 0.95)]),
            "max": float(err[o][np.searchsorted(cum, 0.995)]),
            "flipped": int((det <= 0).sum())}


def blender_unwrap(v, t, method):
    """LSCM ('CONFORMAL'), ABF ('ANGLE_BASED') or SLIM ('MINIMUM_STRETCH'),
    scaled so that the area is right."""
    me = bpy.data.meshes.new("panel")
    me.from_pydata(v.tolist(), [], t.tolist())
    obj = bpy.data.objects.new("panel", me)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    me.uv_layers.new()
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.unwrap(method=method, margin=0.0, iterations=200)
    bpy.ops.object.mode_set(mode='OBJECT')
    luv = np.empty(len(me.loops) * 2)
    me.uv_layers[0].data.foreach_get("uv", luv)
    li = np.empty(len(me.loops), dtype=np.int32)
    me.loops.foreach_get("vertex_index", li)
    uv = np.zeros((len(v), 2))
    uv[li] = luv.reshape(-1, 2)
    bpy.data.objects.remove(obj)
    bpy.data.meshes.remove(me)
    _, det, area = stretch(v, t, uv)
    if (det * area).sum() < 0:
        uv[:, 0] *= -1
    return uv * np.sqrt(area.sum() / abs((det * area).sum()))


def arap(v, t, uv, iterations=200):
    """As-rigid-as-possible flattening (Liu et al. 2008): alternately fit the
    best rotation of every triangle and solve for the vertex positions."""
    p = frames(v, t)
    n = len(v)
    cot = np.empty((len(t), 3))
    for k in range(3):                       # angle opposite of edge k -> k+1
        a, b = p[:, k] - p[:, (k + 2) % 3], p[:, (k + 1) % 3] - p[:, (k + 2) % 3]
        cot[:, k] = (a * b).sum(axis=1) / abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    cot = np.clip(cot, 0.02, 50) * 0.5
    i, j = t.ravel(), t[:, [1, 2, 0]].ravel()
    w = cot.ravel()
    lap = sp.coo_matrix((np.r_[w, w, -w, -w], (np.r_[i, j, i, j], np.r_[i, j, j, i])),
                        (n, n)).tolil()
    lap[0, 0] += 1.0                         # fixes the translation
    solve = spla.splu(lap.tocsc()).solve
    d = p - p[:, [1, 2, 0]]
    for _ in range(iterations):
        q = uv[t] - uv[t[:, [1, 2, 0]]]
        m = np.einsum("nk,nki,nkj->nij", cot, q, d)
        u, _, vt = np.linalg.svd(m)
        u[:, :, 1] *= np.sign(np.linalg.det(u @ vt))[:, None]
        r = u @ vt
        f = (cot[:, :, None] * np.einsum("nij,nkj->nki", r, d)).reshape(-1, 2)
        rhs = np.zeros((n, 2))
        np.add.at(rhs, i, f)
        np.add.at(rhs, j, -f)
        new = solve(rhs)
        moved = abs(new - uv).max()
        uv = new
        if moved < 1e-3:
            break
    return uv


def flatten(v, t):
    return arap(v, t, blender_unwrap(v, t, 'CONFORMAL'))


METHODS = {
    "LSCM (conformal)": lambda v, t: blender_unwrap(v, t, 'CONFORMAL'),
    "ABF (angle based)": lambda v, t: blender_unwrap(v, t, 'ANGLE_BASED'),
    "SLIM (min. stretch)": lambda v, t: blender_unwrap(v, t, 'MINIMUM_STRETCH'),
    "ARAP (rigid)": flatten,
}


# --------------------------------------------------------------------------
# Panels
# --------------------------------------------------------------------------

def candidate_seams(g):
    """Possible seams as scalar functions of space."""
    def limb(p, ids):
        rest = g.bones[~np.isin(g.bones[:, 8], ids)]
        own = g.bones[np.isin(g.bones[:, 8], ids)]
        return aw.distance(*p, own)[0] - aw.distance(*p, rest)[0]

    seams = {"front/back": lambda p: p[0], "centre": lambda p: p[1]}
    present = set(g.bones[:, 8].astype(int))
    if aw.TORSO in present:
        if aw.ARM_L in present:
            seams["armhole"] = lambda p: limb(p, (aw.ARM_L, aw.ARM_R))
        seams["waist"] = lambda p: limb(p, (aw.LEG_L, aw.LEG_R))
        top = g.cuts[(g.cuts[:, 0] == aw.ANY) & (g.cuts[:, 3] == 1), 4]
        if len(top) and top[0] > 50:
            seams["collar"] = lambda p: p[2] - (top[0] - 7.0)
        face = g.cuts[g.cuts[:, 0] == aw.FACE, 1]
        if len(face):
            neck = face[0] - 17.0
            seams["hood"] = lambda p: p[2] - neck
            seams["hood strip"] = lambda p: max(abs(p[1]) - 5.0, neck - p[2],
                                                 min(p[0], face[0] - p[2]))
    return seams


def make_panels(v, t, g, tol):
    """Greedy cutting. Returns (vertices, [(triangles, uv, quality)], names)."""
    seams = candidate_seams(g)
    used = ["front/back"]
    v, t, side = slice_mesh(v, t, seams["front/back"])

    def split(t, side):
        return [t[s][c] for s in (side, ~side) if s.any() for c in components(t[s])]

    def flat(v, tri):
        if not is_disc(tri):
            return None, {"p95": 9.0, "max": 9.0, "mean": 9.0, "flipped": 0}
        pv, pt = compact(v, tri)
        uv = flatten(pv, pt)
        return uv, quality(pv, pt, uv)

    todo = [(p, *flat(v, p)) for p in split(t, side)]
    fixed = ["centre"] if (g.cuts[:, 0] == aw.CLOSURE).any() else []   # opens there
    fixed += ["hood strip"] if "hood strip" in seams else []   # classic hood of three
    while True:
        missing = [n for n in fixed if n not in used]
        worst = max(range(len(todo)), key=lambda i: todo[i][2]["p95"])
        if todo[worst][2]["p95"] <= tol and not missing:
            break
        # Cut the whole garment, so that seams meet and the sides stay equal.
        options = []
        for name in seams:
            if name in used:
                continue
            tri = todo[worst][0]
            nv, nt, ns = slice_mesh(v, tri, seams[name])
            if ns.all() or not ns.any():
                continue
            score = max(flat(nv, p)[1]["p95"] for p in split(nt, ns))
            options.append((score, name))
            print(f"    seam '{name}' would give p95 {score:.1%} "
                  f"instead of {todo[worst][2]['p95']:.1%}")
        helps = options and min(options)[0] <= 0.9 * todo[worst][2]["p95"]
        if helps and todo[worst][2]["p95"] > tol:
            # Almost equal: the centre seam is easier to weld and mostly needed anyway.
            name = min(options, key=lambda q: max(q[0], tol) * (1 if q[1] == "centre" else 1.15))[1]
        elif missing:
            name = missing[0]
        else:
            print("    no further candidate seam helps")
            break
        used.append(name)
        label = np.concatenate([np.full(len(p[0]), i) for i, p in enumerate(todo)])
        allt = np.concatenate([p[0] for p in todo])
        # slice all panels together: shared vertices stay shared
        nv, nt, ns = slice_mesh(v, allt, seams[name])
        nl = _inherit(v, allt, label, nv, nt)
        v, todo = nv, []
        for l in np.unique(nl):
            for p in split(nt[nl == l], ns[nl == l]):
                todo.append((p, *flat(v, p)))
    if "hood strip" in used:                       # one piece, no seams inside
        inside = [max(map(seams["hood strip"], v[np.unique(p[0])])) < 0.01 for p in todo]
        strip = np.concatenate([p[0] for p, i in zip(todo, inside) if i])
        uv, q = flat(v, strip)
        # Tiny pieces are harder to weld than a strip with a few wrinkles.
        if uv is not None and q["p95"] <= max(tol, 0.05):
            todo = [p for p, i in zip(todo, inside) if not i] + [(strip, uv, q)]
        else:
            print(f"    hood strip stays in pieces, p95 {q['p95']:.1%}")
    return v, merge_splinters(v, todo, flat), used


def merge_splinters(v, todo, flat, least=30.0):
    """Pieces below `least` cm2 where two cuts nearly meet go to the neighbour
    they share the longest edge with."""
    def area(t):
        return np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]),
                              axis=1).sum() / 2

    def edges(t):
        return {tuple(sorted(e)) for tri in t.tolist()
                for e in zip(tri, tri[1:] + tri[:1])}

    todo = list(todo)
    while (k := min(range(len(todo)), key=lambda i: area(todo[i][0]))) is not None:
        if area(todo[k][0]) >= least:
            return todo
        small = todo.pop(k)[0]
        mine = edges(small)
        shared = [sum(np.linalg.norm(v[a] - v[b]) for a, b in mine & edges(p[0])) for p in todo]
        n = int(np.argmax(shared))
        print(f"    splinter of {area(small):.1f} cm2 joined to its neighbour")
        whole = np.concatenate([todo[n][0], small])
        todo[n] = (whole, *flat(v, whole))


def _inherit(v, t, label, nv, nt):
    """Label of the old triangle each new triangle came from."""
    tree = cKDTree(v[t].mean(axis=1))
    out = np.empty(len(nt), dtype=int)
    centre = nv[nt].mean(axis=1)
    _, near = tree.query(centre, k=8)
    for i, c in enumerate(centre):
        best, score = 0, 1e9
        for k in near[i]:
            a, b, d = v[t[k]]
            m = np.stack([b - a, d - a], axis=1)
            w, *_ = np.linalg.lstsq(m, c - a, rcond=None)
            off = np.linalg.norm(m @ w - (c - a))
            s = off + max(0, -w[0], -w[1], w.sum() - 1)
            if s < score:
                best, score = k, s
        out[i] = label[best]
    return out


# --------------------------------------------------------------------------
# Seams, notches, welds
# --------------------------------------------------------------------------

def chain(edges):
    """Undirected edges -> list of vertex paths."""
    adj = defaultdict(list)
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    left = {tuple(sorted(e)) for e in edges}
    paths = []
    while left:
        ends = [a for a in adj if len(adj[a]) == 1 and tuple(sorted((a, adj[a][0]))) in left]
        a = min(ends) if ends else min(left)[0]
        path = [a]
        while True:
            step = [b for b in adj[path[-1]] if tuple(sorted((path[-1], b))) in left]
            if not step:
                break
            left.discard(tuple(sorted((path[-1], step[0]))))
            path.append(step[0])
        paths.append(path)
    return paths


def length(points):
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


class Panel:
    def __init__(self, name, v, tri, uv, q):
        self.ids = np.unique(tri)                  # garment vertex ids
        self.local = {int(i): k for k, i in enumerate(self.ids)}
        self.name, self.v, self.q = name, v[self.ids], q
        self.t = np.searchsorted(self.ids, tri)
        # viewed from outside, garment upright
        _, det, _ = stretch(self.v, self.t, uv)
        if np.median(det) < 0:
            uv = uv * [-1, 1]
        up = self.v[:, 2] - self.v[:, 2].mean()
        d = (uv - uv.mean(axis=0)).T @ up
        a = np.pi / 2 - np.arctan2(d[1], d[0])
        uv = uv @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        self.uv = uv - uv.min(axis=0)
        self.loop = boundary_loops(self.t)[0]
        self.poly = Polygon(self.uv[self.loop])
        self.notches, self.welds = [], []          # (point, label), points
        self.placket = self.tape = None            # polygons
        self.seal, self.tape_text = None, ""       # end of the air chambers
        self.valve = None

    def path(self, ids):
        return self.uv[[self.local[int(i)] for i in ids]]


def panel_name(points, g):
    c = points.mean(axis=0)                        # left/right of the wearer
    side = "" if abs(c[1]) < 2 else " left" if c[1] > 0 else " right"
    face = g.cuts[g.cuts[:, 0] == aw.FACE, 1]
    if len(face) and side == "" and points[:, 2].min() > face[0] - 18:
        return "hood strip"
    limbs = [aw.distance(*p, g.bones)[1] for p in points]
    limb = "sleeve" if np.mean(np.array(limbs) >= aw.ARM_L) > 0.5 else "body"
    return f"{'front' if c[0] > 0 else 'back'} {limb}{side}"


def add_plackets(panels, v, ids, g):
    """Front opening: both panels continue past the centre and overlap there.
    The air chambers end on the seal line; the tape covers the overlap."""
    half, low, high = g.cuts[g.cuts[:, 0] == aw.CLOSURE][0, 1:4]
    ids = [i for i in ids if low <= v[i, 2] <= high]
    for p in panels:
        line = LineString(p.path(ids))
        left = "left" in p.name
        p.placket = line.buffer(half, cap_style="flat")
        p.tape = line.buffer(half - 0.5, cap_style="flat")
        sides = [line.offset_curve(d) for d in (half, -half)]
        inner = max(sides, key=lambda q: p.poly.buffer(0.01).intersection(q).length)
        seal, centre = np.array(inner.coords), np.array(line.coords)
        if v[ids[0], 2] > v[ids[-1], 2]:           # start both at the lower end
            centre = centre[::-1]
        if np.linalg.norm(seal[0] - centre[0]) > np.linalg.norm(seal[-1] - centre[0]):
            seal = seal[::-1]
        # The chambers must also be closed below the plackets.
        p.seal = np.concatenate([centre[:1], seal])
        p.tape_text = ("LOOP tape, on the inside (upper placket)" if left
                       else "HOOK tape, on the outside (lower placket)")
    return half, length(v[ids])


# in this order the pieces stay flat as long as possible
PLACES = ["centre back", "centre front", "shoulder", "hood strip", "sleeve top", "armhole",
          "side", "sleeve below", "inside leg"]


def seam_place(a, b, points, arc):
    """Where a seam is on the body, from the names of its panels."""
    if "strip" in a + b:
        return "hood strip"
    if "sleeve" in a and "sleeve" in b:
        # the arm goes down to the side; its lower seam is nearer to the body
        axis = aw.SHOULDER * (1, np.sign(points[:, 1].mean()), 1)
        down = aw.ARM_DIR * (1, np.sign(points[:, 1].mean()), 1)
        across = np.cross(down, [1.0, 0, 0])
        across *= np.sign(across[2])
        return "sleeve top" if ((points - axis) @ across).mean() > 0 else "sleeve below"
    if "sleeve" in a + b:
        return "armhole"
    if a.split()[0] == b.split()[0]:
        return "centre " + a.split()[0]
    if points[:, 2].mean() > 48:
        return "shoulder"
    middle = points[np.searchsorted(arc, arc[-1] / 2)]
    leg = aw.PIVOT + (aw.PIVOT[2] - middle[2]) * np.array([0, math.tan(math.radians(15)), -1])
    return "side" if abs(middle[1]) > leg[1] else "inside leg"


VALVE_R = 2.5               # flange of the valve, needs a flat place


def place_valve(panels, g):
    """Left front, where nothing folds when sitting and a hand gets to: the
    chest, or the thigh if the garment ends at the belly."""
    p = max((p for p in panels if p.name.startswith("front body")),
            key=lambda p: ("left" in p.name, p.poly.area))
    z = p.v[:, 2]
    low, high = (36.0, 52.0) if z.max() > 50 else (-26.0, -8.0)
    room = [min([p.poly.exterior.distance(Point(q)),
                 *np.linalg.norm(np.array(p.welds) - q, axis=1) - aw.WELD_R]
                + ([p.tape.distance(Point(q)) - 1.0] if p.tape else [])) for q in p.uv]
    ok = (z > low) & (z < high)
    if high < 0:                                   # on the outer half of the thigh
        ok &= abs(p.v[:, 1]) > (aw.PIVOT[2] - z) * math.tan(math.radians(15)) + 1
    room = np.where(ok, room, -1.0)
    p.valve = p.uv[int(np.argmax(room))]
    print(f"  valve: height {z[int(np.argmax(room))]:.0f}, {room.max():.1f} cm to the "
          "next weld, seam or closure")
    if room.max() < VALVE_R + 0.5:
        raise RuntimeError("no room for the valve")


def finish_panels(v, todo, g, welds, spacing=12.0):
    """Name panels, match seams, place notches and welds; returns a report."""
    panels = [Panel(panel_name(v[np.unique(tri)], g), v, tri, uv, q) for tri, uv, q in todo]
    for p in panels:                               # collar etc.: unique names
        same = [q for q in panels if q.name == p.name]
        if len(same) > 1:
            for k, q in enumerate(sorted(same, key=lambda q: q.v[:, 2].mean())):
                q.name += f" {k + 1}"
    owner = defaultdict(list)
    for k, p in enumerate(panels):
        ids = p.ids[p.loop]
        for a, b in zip(ids, np.roll(ids, -1)):
            owner[tuple(sorted((int(a), int(b))))].append(k)
    shared = defaultdict(list)
    for e, ks in owner.items():
        if len(ks) == 2:
            shared[tuple(ks)].append(e)
    seams = []
    for (k, l), edges in sorted(shared.items()):
        for ids in chain(edges):
            if length(v[ids]) < 1.0:
                continue
            letter = chr(65 + len(seams) % 26) + "'" * (len(seams) // 26)
            lengths = [length(panels[m].path(ids)) for m in (k, l)]
            slit = g.cuts[g.cuts[:, 0] == aw.CLOSURE]
            if len(slit) and abs(v[ids][:, 1]).max() < 0.05 and \
                    v[ids][:, 0].mean() > 0 and v[ids][:, 2].mean() < slit[0, 3]:
                half, size = add_plackets((panels[k], panels[l]), v, ids, g)
                print(f"  closure: {size:.0f} cm long, plackets overlap {2 * half:g} cm, "
                      f"tape {2 * half - 1:g} cm wide")
            arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(v[ids], axis=0), axis=1))]
            n = max(1, round(arc[-1] / spacing))
            names = panels[k].name, panels[l].name
            seams.append((letter, *names, length(v[ids]), *lengths, n,
                          seam_place(*names, v[ids], arc)))
            for i in range(n):
                at = ids[abs(arc - (i + 0.5) / n * arc[-1]).argmin()]
                for m in (k, l):
                    panels[m].notches.append((panels[m].uv[panels[m].local[int(at)]],
                                              f"{letter}{i + 1}"))
    on_seam = 0
    trees = [cKDTree(p.v[p.t].mean(axis=1)) for p in panels]
    for c in welds:
        hits = 0
        for p, tree in zip(panels, trees):
            # nearest triangles; keep the exact projection
            _, near = tree.query(c, k=30)
            best = None
            for k in near:
                a, b, d = p.v[p.t[k]]
                m = np.stack([b - a, d - a], axis=1)
                w, *_ = np.linalg.lstsq(m, c - a, rcond=None)
                w = np.array([1 - w.sum(), *w])
                off = np.linalg.norm(w @ p.v[p.t[k]] - c) - 5 * min(w.min(), 0)
                if best is None or off < best[0]:
                    best = (off, w @ p.uv[p.t[k]])
            # a weld reaching over a seam is drawn on both panels
            if best[0] < 1.0 and p.poly.distance(Point(best[1])) < 0.5 * aw.WELD_R:
                p.welds.append(best[1])
                hits += 1
        if hits == 0:
            raise RuntimeError(f"weld at {c} is on no panel")
        on_seam += hits > 1
    place_valve(panels, g)
    return panels, seams, on_seam


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

def layout(panels, allowance, width):
    """Rows on a roll of the given width. Returns offsets and the length."""
    gap = 1.0
    x = y = row = 0.0
    place = {}
    for p in sorted(panels, key=lambda p: -p.uv[:, 1].max()):
        q = outline(p, allowance)
        low = q.min(axis=0)
        w, h = q.max(axis=0) - low
        if w > width:
            raise RuntimeError(f"panel {p.name} is wider than the roll")
        if x > 0 and x + w > width:
            x, y, row = 0.0, y + row + gap, 0.0
        place[p.name] = np.array([x, y]) - low
        x, row = x + w + gap, max(row, h)
    return place, width, y + row


def notch_line(p, at, size=0.8):
    """Short line from the seam outwards into the allowance."""
    k = np.linalg.norm(p.uv[p.loop] - at, axis=1).argmin()
    n = len(p.loop)
    d = p.uv[p.loop[(k + 2) % n]] - p.uv[p.loop[k - 2]]
    out = np.array([d[1], -d[0]]) / max(np.linalg.norm(d), 1e-9)
    if p.poly.contains(Point(at + 0.2 * out)):
        out = -out
    return at, at + size * out, at - 1.4 * out


def outline(p, allowance):
    cut = p.poly.buffer(allowance, join_style="mitre", mitre_limit=2.0)
    if p.placket is not None:
        cut = cut.union(p.placket).buffer(0.05).buffer(-0.05)
    return np.array(cut.exterior.coords)


def write_svg(path, title, panels, place, width, height, allowance):
    def pts(q, o):
        return " ".join(f"{a:.3f},{height - b:.3f}" for a, b in q + o)

    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.2f}cm" '
         f'height="{height + 4:.2f}cm" viewBox="0 -4 {width:.2f} {height + 4:.2f}" '
         'font-family="sans-serif">',
         f'<rect y="-4" width="{width:.2f}" height="{height + 4:.2f}" fill="white"/>',
         f'<text x="1" y="-1.6" font-size="1.8">{title}</text>',
         f'<path d="M{width - 11:.2f} -1.5h10m0 -.5v1m-10 -1v1" stroke="black" '
         f'stroke-width=".06" fill="none"/><text x="{width - 8:.2f}" y="-2" '
         'font-size="1.2">10 cm</text>']
    for p in panels:
        o = place[p.name]
        s.append(f'<g id="{p.name}"><polygon points="{pts(outline(p, allowance), o)}" '
                 'fill="#eef4fb" stroke="#c00" stroke-width=".08"/>'
                 f'<polygon points="{pts(p.uv[p.loop], o)}" fill="none" stroke="#000" '
                 'stroke-width=".06" stroke-dasharray=".6 .3"/>')
        for c in p.welds:
            x, y = c + o
            s.append(f'<circle cx="{x:.3f}" cy="{height - y:.3f}" r="{aw.WELD_R}" '
                     'fill="none" stroke="#06c" stroke-width=".06"/>')
        if p.valve is not None:
            x, y = p.valve + o
            s.append(f'<circle cx="{x:.2f}" cy="{height - y:.2f}" r="{VALVE_R}" fill="none" '
                     f'stroke="#f80" stroke-width=".1"/><circle cx="{x:.2f}" '
                     f'cy="{height - y:.2f}" r=".25" fill="#f80"/>'
                     f'<text x="{x:.2f}" y="{height - y - VALVE_R - 0.4:.2f}" font-size="1" '
                     'text-anchor="middle">VALVE, outer foil only</text>')
        for at, label in p.notches:
            a, b, c = notch_line(p, at)
            s.append(f'<polyline points="{pts(np.array([a, b]), o)}" fill="none" '
                     'stroke="#000" stroke-width=".1"/>')
            x, y = c + o
            s.append(f'<text x="{x:.2f}" y="{height - y + .35:.2f}" font-size="1" '
                     f'text-anchor="middle">{label}</text>')
        if p.placket is not None:
            s.append(f'<polygon points="{pts(np.array(p.tape.exterior.coords), o)}" '
                     'fill="#0a0" fill-opacity=".15" stroke="#080" stroke-width=".06"/>'
                     f'<polyline points="{pts(p.seal, o)}" fill="none" stroke="#06c" '
                     'stroke-width=".12"/>')
            x, y = np.array(p.tape.centroid.coords[0]) + o
            s.append(f'<text x="{x:.2f}" y="{height - y:.2f}" font-size="1.3" fill="#060" '
                     f'text-anchor="middle" transform="rotate(-90 {x:.2f} '
                     f'{height - y:.2f})">{p.tape_text}</text>')
        x, y = np.array(p.poly.representative_point().coords[0]) + o
        s.append(f'<text x="{x:.2f}" y="{height - y:.2f}" font-size="1.8" '
                 f'text-anchor="middle" font-weight="bold">{p.name}'
                 f'<tspan x="{x:.2f}" dy="2.2" font-size="1.4" font-weight="normal">'
                 'cut 2x (inner + outer foil)</tspan></text></g>')
    s.append("</svg>")
    with open(path, "w") as f:
        f.write("\n".join(s))


def write_dxf(path, panels, place, allowance):
    """DXF R12 in millimetres; layers CUT, SEAM, WELD, NOTCH, TEXT, and
    for a closure SEAL (end of the air chambers) and TAPE."""
    out = ["0", "SECTION", "2", "HEADER", "9", "$INSUNITS", "70", "4", "0", "ENDSEC",
           "0", "SECTION", "2", "ENTITIES"]              # unit 4 = millimetres

    def poly(layer, q, closed=True):
        out.extend(["0", "POLYLINE", "8", layer, "66", "1", "70", str(int(closed))])
        for x, y in q * 10:
            out.extend(["0", "VERTEX", "8", layer, "10", f"{x:.3f}", "20", f"{y:.3f}"])
        out.extend(["0", "SEQEND"])

    def text(q, size, value):
        out.extend(["0", "TEXT", "8", "TEXT", "10", f"{q[0] * 10:.3f}", "20",
                    f"{q[1] * 10:.3f}", "40", f"{size * 10:g}", "1", value])

    for p in panels:
        o = place[p.name]
        poly("CUT", outline(p, allowance)[:-1] + o)
        poly("SEAM", p.uv[p.loop] + o)
        for c in p.welds:
            x, y = (c + o) * 10
            out.extend(["0", "CIRCLE", "8", "WELD", "10", f"{x:.3f}", "20", f"{y:.3f}",
                        "40", f"{aw.WELD_R * 10:g}"])
        if p.valve is not None:
            x, y = (p.valve + o) * 10
            out.extend(["0", "CIRCLE", "8", "VALVE", "10", f"{x:.3f}", "20", f"{y:.3f}",
                        "40", f"{VALVE_R * 10:g}"])
        for at, label in p.notches:
            a, b, c = notch_line(p, at)
            poly("NOTCH", np.array([a, b]) + o, closed=False)
            text(c + o, 0.8, label)
        if p.placket is not None:
            poly("TAPE", np.array(p.tape.exterior.coords)[:-1] + o)
            poly("SEAL", p.seal + o, closed=False)
            text(np.array(p.tape.centroid.coords[0]) + o, 1.0, p.tape_text)
        text(np.array(p.poly.representative_point().coords[0]) + o, 1.5, p.name + " (2x)")
    out += ["0", "ENDSEC", "0", "EOF"]
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")


def pattern(name, g, cfg):
    t0 = time.perf_counter()
    v, t = design_surface(g, cfg.res)
    print(f"{name}: surface {len(v)} verts, {len(boundary_loops(t))} openings")
    slit = g.cuts[g.cuts[:, 0] == aw.CLOSURE]
    for loop in boundary_loops(t):
        ring = v[loop + loop[:1]]
        c = ring.mean(axis=0)
        print(f"  opening at y {c[1]:4.0f}, z {c[2]:4.0f}: {length(ring):5.1f} cm around"
              + (", plus the closure" if len(slit) and abs(c[1]) < 2 and c[2] > 60 else ""))
    v, todo, used = make_panels(v, t, g, cfg.tol)
    panels, seams, on_seam = finish_panels(v, todo, g, aw.weld_centers(g, cfg.pitch))
    print(f"  seams: {', '.join(used)}")
    for p in panels:
        q = p.q
        print(f"  {p.name:20s} {p.uv[:, 0].max():5.1f} x {p.uv[:, 1].max():5.1f} cm | "
              f"distortion mean {q['mean']:.2%} p95 {q['p95']:.2%} p99.5 {q['max']:.2%} | "
              f"flipped {q['flipped']} | {len(p.welds)} welds | "
              f"{'ok' if p.poly.is_valid else 'OVERLAPS ITSELF'}")
        if not p.poly.is_valid:
            raise RuntimeError(f"panel {p.name} overlaps itself")
    worst = 0.0
    for letter, a, b, l3, la, lb, *_ in seams:
        worst = max(worst, abs(la - lb) / l3)
        print(f"  seam {letter}: {a} - {b}: {l3:.1f} cm, on the panels {la:.1f} / {lb:.1f}")
    print(f"  largest seam mismatch {worst:.2%}, {on_seam} welds lie across a seam")
    if cfg.compare:
        for method, f in METHODS.items():
            t1 = time.perf_counter()
            qs, mism = [], 0.0
            flat = {}
            for p in panels:
                flat[p.name] = f(p.v, p.t)
                qs.append(quality(p.v, p.t, flat[p.name]))
            dt = time.perf_counter() - t1
            for p in panels:
                p.keep, p.uv = p.uv, flat[p.name]
            for ids, a, b in _seam_paths(panels, v):
                mism = max(mism, abs(length(a.path(ids)) - length(b.path(ids))) / length(v[ids]))
            for p in panels:
                p.uv = p.keep
            print(f"  compare {name:9s} {method:20s} mean {np.mean([q['mean'] for q in qs]):6.2%}"
                  f"  p95 {max(q['p95'] for q in qs):6.2%}  p99.5 {max(q['max'] for q in qs):6.2%}"
                  f"  seam mismatch {mism:6.2%}  {dt:5.1f} s")
    place, width, height = layout(panels, cfg.allowance, cfg.roll)
    os.makedirs(cfg.out, exist_ok=True)
    base = os.path.join(cfg.out, f"{cfg.name or name}_pattern")
    title = (f"{name} - scale 1:1 - red: cut, dashed: seam ({cfg.allowance:g} cm "
             "allowance), blue: weld")
    write_svg(base + ".svg", title, panels, place, width, height, cfg.allowance)
    write_dxf(base + ".dxf", panels, place, cfg.allowance)
    with open(base + "_seams.csv", "w") as f:
        f.write("order,place,seam,notches,piece 1,cm,piece 2,cm\n")
        for letter, a, b, _, la, lb, n, where in sorted(
                seams, key=lambda q: (PLACES.index(q[-1]), q[0])):
            f.write(f"{PLACES.index(where) + 1},{where},{letter},{n},{a},{la:.1f},{b},{lb:.1f}\n")
    print(f"  {base}.svg/.dxf: {width:.0f} x {height:.0f} cm per foil layer, "
          f"{time.perf_counter() - t0:.0f} s")


def _seam_paths(panels, v):
    owner = defaultdict(list)
    for p in panels:
        ids = p.ids[p.loop]
        for a, b in zip(ids, np.roll(ids, -1)):
            owner[tuple(sorted((int(a), int(b))))].append(p)
    shared = defaultdict(list)
    for e, ps in owner.items():
        if len(ps) == 2:
            shared[(ps[0].name, ps[1].name)].append((e, ps))
    for items in shared.values():
        for ids in chain([e for e, _ in items]):
            if length(v[ids]) >= 1.0:
                yield ids, items[0][1][0], items[0][1][1]


def main():
    argv = aw.script_args()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("garment", choices=[*aw.GARMENTS, "all"])
    p.add_argument("--out", default="out")
    p.add_argument("--res", type=float, default=1.5, help="mesh size in cm")
    p.add_argument("--tol", type=float, default=0.03,
                   help="allowed distortion (95 %% of the area)")
    p.add_argument("--allowance", type=float, default=1.0, help="seam allowance in cm")
    p.add_argument("--roll", type=float, default=140.0, help="foil width in cm")
    p.add_argument("--pitch", type=float, default=aw.WELD_PITCH,
                   help="distance between dot welds in cm")
    aw.add_measures(p)
    p.add_argument("--name", help="file name instead of the garment's")
    p.add_argument("--compare", action="store_true", help="compare flattening methods")
    cfg = p.parse_args(argv)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    garments = aw.wardrobe(cfg)[1]
    for name in garments if cfg.garment == "all" else [cfg.garment]:
        pattern(name, garments[name], cfg)


if __name__ == "__main__":
    main()
