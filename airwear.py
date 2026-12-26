"""Inflatable clothes with a dot-weld pattern, straight from implicit fields.

xyzcadrs field -> Blender mesh -> cloth inflation around a body -> video.
No STL in between. Units: 1 Blender unit = 1 cm.

    pip install bpy xyzcadrs numba scipy
    python airwear.py shorts --out wear.mp4 --blend wear.blend
    python airwear.py shorts --load shorts.blend --stress --out stress.mp4
    python airwear.py shorts --pitch 14 --out wide.mp4    # welds further apart
    python airwear.py --help

Garments: shorts (dimensions of airshorts_frei_auf_tisch_lite_2.py), trousers,
tshirt, pullover, suit, suit_hood. The sewing pattern comes from airwear_pattern.py.

The solid described by `chamber_field` is the AIR between the two foils; its
surface is the foil. The half thickness of that air layer drops to zero

  * at every opening of the garment (seam), and
  * at every dot weld.

So a weld is part of the implicit surface: inner and outer foil meet there.
"""

import argparse
import math
import os
import sys
import time
from dataclasses import dataclass

import bpy    # must come before bmesh when bpy is a pip module
import bmesh
import numpy as np
from numba import njit

import xyzcadrs
import xyzcadrs.blender as xbl

THICK = 2.0                 # air layer before inflation (needs >= ~2 * res)
EDGE = 1.0                  # width over which the layer closes at a weld
WELD_R = 1.2                # radius of a dot weld
WELD_PITCH = 11.0           # distance between neighbouring welds; flat foils need
                            # room to bulge, 8 cm gives a thin, wrinkled quilt
BOUNDS = 140.0              # half size of the search volume

# --------------------------------------------------------------------------
# Body and garments: bones with radii, combined to a smooth signed distance
# --------------------------------------------------------------------------

TORSO, LEG_L, LEG_R, ARM_L, ARM_R = range(5)
ANY = -1
CLOSURE = -2                # row (CLOSURE, half width, lower end, upper end, 0)
FACE = -3                   # row (FACE, centre z, half width, half height, 0)
PIVOT = np.array([0.0, 0.0, 45.0])                       # legs meet here, 30 deg
SHOULDER = np.array([0.0, 17.0, 53.0])
MIRROR = np.array([1.0, -1.0, 1.0])
LEG_DIR = np.array([0.0, math.sin(math.radians(15)), -math.cos(math.radians(15))])
ARM_DIR = np.array([0.0, math.cos(math.radians(35)), -math.sin(math.radians(35))])


def _limb(left, start, direction, stations):
    """Bones of a limb and its mirror image; stations = [(distance, radius)]."""
    rows = []
    for (s0, r0), (s1, r1) in zip(stations, stations[1:]):
        a, b = start + s0 * direction, start + s1 * direction
        rows.append((*a, *b, r0, r1, left))
        rows.append((*(a * MIRROR), *(b * MIRROR), r0, r1, left + 1))
    return rows


BODY = np.array(
    _limb(LEG_L, PIVOT, LEG_DIR, [(27, 13), (85, 10.5), (134, 7)])
    + _limb(ARM_L, SHOULDER, ARM_DIR, [(0, 6.5), (28, 5), (56, 4)])
    + [(0, 6.5, 18, 0, 8, 49, 11.5, 11.5, TORSO),
       (0, -6.5, 18, 0, -8, 49, 11.5, 11.5, TORSO),
       (0, 0, 55, 0, 0, 78, 6, 6, TORSO),
       (0, 0, 86, 0, 0, 89, 9.5, 9.5, TORSO)])
AIRSHORTS = np.array(_limb(LEG_L, PIVOT, LEG_DIR, [(-10, 15), (110, 15)]))


@dataclass
class Garment:
    bones: np.ndarray       # shape the garment follows
    ease: float             # inner foil sits this far outside of it
    cuts: np.ndarray        # openings: rows (limb, normal, c), keeps n.p < c
    openings: int           # number of openings, fixes the expected topology


def _opening(limb, start, direction, length):
    rows = []
    for k, m in ((0, np.ones(3)), (1, MIRROR)):
        n = direction * m
        rows.append((limb + k, *n, n @ (start * m) + length))
    return rows


def _legs(length):
    return _opening(LEG_L, PIVOT, LEG_DIR, length)


def _sleeves(length):
    return _opening(ARM_L, SHOULDER, ARM_DIR, length)


def _above(z):
    return [(ANY, 0, 0, -1, -z)]


def _below(z):
    return [(ANY, 0, 0, 1, z)]


def _waist(front, rise=22.0):
    """Waistband that is `rise` cm higher at the back: bending and sitting
    down pull it down there."""
    n = np.array([rise, 0.0, 34.0]) / math.hypot(rise, 34.0)
    return [(ANY, *n, n @ (19.0, 0.0, front))]         # belly at x = 19, back at -15


COLLAR = _below(69.0)
# Foil does not stretch: without a slit the head (60 cm) does not fit through
# the collar (57 cm).
NECK_SLIT = [(CLOSURE, 3.0, 46.0, 1e3, 0)]


def no_arms(bones):
    """Body for trousers: arms close to a high waistband would fray it."""
    return bones[bones[:, 8] < ARM_L]


GARMENTS = {
    "shorts": Garment(AIRSHORTS, 0.0, np.array(_below(20.0) + _legs(90.0)), 3),
    "trousers": Garment(no_arms(BODY), 2.0, np.array(_waist(24.0) + _legs(126.0)), 3),
    "tshirt": Garment(BODY, 2.0, np.array(COLLAR + NECK_SLIT + _above(6.0) + _sleeves(24.0)), 4),
    "pullover": Garment(BODY, 2.0, np.array(COLLAR + NECK_SLIT + _above(6.0) + _sleeves(49.0)), 4),
    # Hook-and-loop closure at the front, from the collar to below the hips:
    # the chambers end 3 cm left and right of it, flat plackets overlap between.
    "suit": Garment(BODY, 2.0, np.array(COLLAR + _legs(126.0) + _sleeves(49.0)
                                        + [(CLOSURE, 3.0, -2.0, 1e3, 0)]), 5),
    # With a hood the closure runs up to the opening for the face.
    "suit_hood": Garment(BODY, 2.0, np.array(
        _legs(126.0) + _sleeves(49.0)
        + [(CLOSURE, 3.0, -2.0, 87.0, 0), (FACE, 87.0, 8.0, 10.0, 0)]), 5),
}


@njit
def _smin(a, b, k):
    h = max(k - abs(a - b), 0.0) / k
    return min(a, b) - h * h * k * 0.25


@njit
def distance(x, y, z, bones):
    """Signed distance to the smoothly joined limbs, and the nearest limb."""
    d0 = d1 = d2 = d3 = d4 = 1e3
    for i in range(bones.shape[0]):
        ax, ay, az, bx, by, bz, ra, rb, limb = bones[i]
        ux, uy, uz = bx - ax, by - ay, bz - az
        t = ((x - ax) * ux + (y - ay) * uy + (z - az) * uz) / (ux * ux + uy * uy + uz * uz)
        t = min(max(t, 0.0), 1.0)
        d = math.sqrt((x - ax - t * ux) ** 2 + (y - ay - t * uy) ** 2
                      + (z - az - t * uz) ** 2) - ra - t * (rb - ra)
        if limb == 0:
            d0 = _smin(d0, d, 6.0)
        elif limb == 1:
            d1 = min(d1, d)
        elif limb == 2:
            d2 = min(d2, d)
        elif limb == 3:
            d3 = min(d3, d)
        else:
            d4 = min(d4, d)
    near = min(d0, d1, d2, d3, d4)
    limb = 0 if near == d0 else 1 if near == d1 else 2 if near == d2 else 3 if near == d3 else 4
    legs, arms = _smin(d1, d2, 4.0), _smin(d3, d4, 4.0)
    return _smin(_smin(d0, legs, 5.0), arms, 6.0), limb


@njit
def to_opening(x, y, z, limb, cuts):
    """Distance to the nearest opening of this limb (negative = cut away)."""
    s = 1e3
    for i in range(cuts.shape[0]):
        if cuts[i, 0] == -2:
            if x > 0.0:
                s = min(s, max(abs(y) - cuts[i, 1], cuts[i, 2] - z, z - cuts[i, 3]))
        elif cuts[i, 0] == -3:
            if x > 0.0:
                r = math.sqrt((y / cuts[i, 2]) ** 2 + ((z - cuts[i, 1]) / cuts[i, 3]) ** 2)
                s = min(s, (r - 1.0) * min(cuts[i, 2], cuts[i, 3]) + cuts[i, 4])
        elif cuts[i, 0] == -1 or cuts[i, 0] == limb:
            s = min(s, cuts[i, 4] - cuts[i, 1] * x - cuts[i, 2] * y - cuts[i, 3] * z)
    return s


@njit
def surface_normal(x, y, z, bones):
    e = 1e-4
    d = distance(x, y, z, bones)[0]
    n = np.array([distance(x + e, y, z, bones)[0] - d,
                  distance(x, y + e, z, bones)[0] - d,
                  distance(x, y, z + e, bones)[0] - d])
    return n / np.sqrt((n * n).sum())


# --------------------------------------------------------------------------
# Made to measure
# --------------------------------------------------------------------------

BODY_HEIGHT = 194.5         # of BODY, standing with the legs together


def girth(bones, z, limbs=(TORSO,)):
    """Tape measure around the body at height z (convex outline)."""
    bones = bones[np.isin(bones[:, 8], limbs)]
    angle = np.arange(0, 2 * np.pi, np.pi / 90)
    rays = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    r = np.zeros(len(rays))
    for _ in range(120):
        r -= 0.7 * np.array([distance(*q, z, bones)[0] for q in r[:, None] * rays])
    return ((r[:, None] * rays) @ rays.T).max(axis=0).sum() * np.pi / 90


def fitted(height, belly, chest=None, thigh=None):
    """Body and garments for somebody's measures in cm.

    Measures that are not given are estimated: chest 94 % of the belly, thigh
    45 % of the belly plus 15 cm. The belly bulges to the front, the back
    stays as straight as that of BODY.
    """
    chest = chest or 0.94 * belly
    thigh = thigh or 0.45 * belly + 15.0
    k = height / BODY_HEIGHT

    def up(z):                                     # heights scale, girths do not
        return PIVOT[2] + k * (z - PIVOT[2])

    top = up(98.5)
    navel = top - 0.4 * height
    r = thigh / (2 * np.pi)
    legs = _limb(LEG_L, PIVOT, LEG_DIR, [(27 * k, r + 1.5), (50 * k, r), (85 * k, 0.74 * r),
                                         (134 * k, 7 * k)])
    arms = _limb(ARM_L, SHOULDER, ARM_DIR, [(0, 7), (height / 6, 5.5), (height / 3, 4),
                                            (0.42 * height, 4)])

    def torso(rb, rc):
        xb, xc = rb - 11.5, rc - 11.5
        rows = [(0, 0, 55, 0, 0, top - 19, 7, 7, TORSO),
                (0, 0, top - 13, 0, 0, top - 9.5, 9.5, 9.5, TORSO)]
        seat = 0.96 * thigh / (2 * np.pi)              # buttocks
        rows += [(seat - 16, 7 * s, up(3), seat - 14.5, 7 * s, up(14), seat, seat, TORSO)
                 for s in (1, -1)]
        for s in (1, -1):
            rows += [(xb, 5 * s, navel - 6, xb, 5 * s, navel + 5, rb, rb, TORSO),
                     (xb, 5 * s, navel + 5, xc, 8 * s, 46, rb, rc, TORSO)]
        return np.array(rows)

    def solve(target, measured):
        a, b = 8.0, 30.0
        for _ in range(16):
            m = (a + b) / 2
            a, b = (m, b) if measured(m) < target else (a, m)
        return (a + b) / 2

    rc = solve(chest, lambda q: girth(torso(q, q), 46.0))
    rb = solve(belly, lambda q: girth(np.concatenate([legs, torso(q, rc)]), navel,
                                      (TORSO, LEG_L, LEG_R)))
    bones = np.concatenate([np.array(legs + arms), torso(rb, rc)])
    print(f"body for {height:g} cm height: belly {belly:g}, chest {chest:.0f}, "
          f"hips {girth(bones, up(8.0), (TORSO, LEG_L, LEG_R)):.0f}, thigh {thigh:.0f} cm, "
          f"depth of the belly {2 * rb:.0f} cm")

    # Full of air the garments are about a tenth shorter than their foil. And
    # sitting takes more length below the seat: without it a suit pulls the
    # hood off the head. So suits get a deeper crotch and a wider seat.
    roomy = bones.copy()
    behind = (roomy[:, 8] == TORSO) & (roomy[:, 0] < 0) & (roomy[:, 2] < up(5.0))
    roomy[behind, 0] -= 3.0
    roomy[behind, 3] -= 2.0
    roomy = np.vstack([roomy, (-2, 0, up(4.0), -2, 0, -5.0 - 8.0 + 9.0, 9, 9, TORSO)])

    collar, slit = _below(up(69.0)), [(CLOSURE, 3.0, 46.0, 1e3, 0)]
    waist, hem = _waist(navel + 3.0), _above(up(6.0) - 5.0)
    long_legs, long_sleeves = _legs(126.0 * k + 8.0), _sleeves(0.317 * height + 6.0)
    front = (CLOSURE, 3.0, up(-2.0))
    face = top - 11.5

    def make(cuts, openings, bones=bones):
        # 1 cm more room than on the dummy: girths grow when sitting down
        return Garment(bones, 3.0, np.array(cuts), openings)

    return bones, {
        "shorts": make(waist + _legs(90.0 * k), 3, no_arms(bones)),
        "trousers": make(waist + long_legs, 3, no_arms(bones)),
        "tshirt": make(collar + slit + hem + _sleeves(26.5), 4),
        "pullover": make(collar + slit + hem + long_sleeves, 4),
        "suit": make(collar + long_legs + long_sleeves + [(*front, 1e3, 0)], 5, roomy),
        "suit_hood": make(long_legs + long_sleeves
                          + [(*front, face, 0), (FACE, face, 8.0, 10.0, 0)], 5, roomy),
    }


def add_measures(p):
    p.add_argument("--height", type=float, help="body height in cm, made to measure")
    p.add_argument("--belly", type=float, help="girth at the navel in cm")
    p.add_argument("--chest", type=float, help="girth in cm, else estimated")
    p.add_argument("--thigh", type=float, help="girth in cm, else estimated")


def wardrobe(cfg):
    """(body, garments) for the measures on the command line."""
    if cfg.height and cfg.belly:
        return fitted(cfg.height, cfg.belly, cfg.chest, cfg.thigh)
    if cfg.height or cfg.belly or cfg.chest or cfg.thigh:
        raise SystemExit("made to measure needs at least --height and --belly")
    return BODY, GARMENTS


def body_field(bones):
    @njit
    def field(p):
        return 1 if distance(p[0], p[1], p[2], bones)[0] < 0.0 else 0

    return field


def solid_field(g):
    """Garment filled up to the middle between the foils (for the pattern)."""
    bones, cuts, mid = g.bones, g.cuts, g.ease + THICK / 2

    @njit
    def field(p):
        x, y, z = p[:3]
        d, limb = distance(x, y, z, bones)
        return 1 if d < mid and to_opening(x, y, z, limb, cuts) > 0.0 else 0

    return field


def chamber_field(g, welds):
    """The air between the foils."""
    bones, cuts, mid = g.bones, g.cuts, g.ease + THICK / 2
    welds = np.ascontiguousarray(welds)

    @njit
    def field(p):
        x, y, z = p[:3]
        d, limb = distance(x, y, z, bones)
        d -= mid
        if abs(d) >= THICK / 2:
            return 0
        # distance to the nearest closed edge: openings ...
        s = to_opening(x, y, z, limb, cuts)
        # ... and dot welds, measured along the surface
        for i in range(welds.shape[0]):
            dx, dy, dz = x - welds[i, 0], y - welds[i, 1], z - welds[i, 2]
            r2 = dx * dx + dy * dy + dz * dz - d * d
            s = min(s, math.sqrt(max(r2, 0.0)) - WELD_R)
        if s <= 0.0:
            return 0
        u = 1.0 - min(s / EDGE, 1.0)
        return 1 if abs(d) < THICK / 2 * math.sqrt(1.0 - u * u) else 0

    return field


# --------------------------------------------------------------------------
# Dot welds
# --------------------------------------------------------------------------

def middle_surface(g, res=1.5):
    """Open mesh between the foils: (vertices, triangles)."""
    m = xyzcadrs.render(solid_field(g), res, min_val=-BOUNDS, max_val=BOUNDS)
    v = np.array(m["vertices"])
    tris = np.array([(p[0], p[k], p[k + 1]) for p in m["polygons"]
                     for k in range(1, len(p) - 1)])
    mid = g.ease + THICK / 2
    off = np.array([mid - distance(*c, g.bones)[0] for c in v[tris].mean(axis=1)])
    rim = np.array([to_opening(*c, distance(*c, g.bones)[1], g.cuts)
                    for c in v[tris].mean(axis=1)])
    tris = tris[(off < 0.12 * res) | (rim > 0.7 * res)]    # drop the lids
    used, tris = np.unique(tris, return_inverse=True)
    return v[used], tris.reshape(-1, 3)


def surface_samples(g, count=24000, seed=1):
    """Evenly spread random points on the middle surface, symmetric in y."""
    v, t = middle_surface(g)
    # The slit of a closure leaves a few faces inside the body.
    deep = np.array([distance(*p, g.bones)[0] for p in v[t].mean(axis=1)])
    t = t[deep > g.ease + THICK / 2 - 2.0]
    a, b, c = (v[t[:, k]] for k in range(3))
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    rng = np.random.default_rng(seed)
    k = rng.choice(len(t), count, p=area / area.sum())
    u, w = rng.random((2, count, 1))
    flip = u + w > 1
    u, w = np.where(flip, 1 - u, u), np.where(flip, 1 - w, w)
    p = a[k] + u * (b[k] - a[k]) + w * (c[k] - a[k])
    p[:, 1] = abs(p[:, 1])
    return p, area.sum()


def weld_centers(g, pitch=WELD_PITCH, rounds=126):
    """Dot welds spread evenly over the whole garment.

    Starts with staggered rows around the limbs, then lets every weld move to
    the centre of the area it is responsible for (Lloyd's algorithm) until the
    distances are balanced, also across crotch, armpits and hips. Works on the
    half y >= 0; the other half is its mirror image.
    """
    mid = g.ease + THICK / 2

    def onto_surface(p):
        for _ in range(8):
            p = p + (mid - distance(*p, g.bones)[0]) * surface_normal(*p, g.bones)
        return p

    def flat(p):
        """A flat disc needs a fairly flat place, not the fold of the crotch."""
        n = surface_normal(*p, g.bones)
        u = np.cross(n, [0.3, 0.5, 0.8])
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        return all(n @ surface_normal(*(p + 2.4 * d), g.bones) > 0.82
                   for d in (u, v, -u, -v, .7 * (u + v), .7 * (u - v),
                             .7 * (v - u), -.7 * (u + v)))

    points, total = surface_samples(g)
    owner = np.array([distance(*p, g.bones)[1] for p in points])
    rim = np.array([to_opening(*p, o, g.cuts) for p, o in zip(points, owner)])
    # The closed edge at an opening holds the foils together like a row of welds.
    inside = rim > 0.35 * pitch
    # 0.85: a relaxed pattern is never perfectly hexagonal
    count = 0.85 * total * inside.mean() / (math.sqrt(3) / 2 * pitch ** 2)
    points, rim = points[inside], rim[inside]
    normals = np.array([surface_normal(*p, g.bones) for p in points])
    ok = points[(rim > WELD_R + 2 * EDGE)
                & np.array([flat(p) for p in points])]          # allowed places

    # start: staggered rows around every limb
    limbs = [(LEG_L, PIVOT + 20 * LEG_DIR, LEG_DIR), (ARM_L, SHOULDER, ARM_DIR)]
    if g.bones is not AIRSHORTS:
        limbs.append((TORSO, np.array([0, 0, 6.0]), np.array([0, 0, 1.0])))
    sites = []
    for limb, start, axis in limbs:
        mine = ok[[distance(*p, g.bones)[1] == limb for p in ok]]
        if not len(mine):
            continue
        e1 = np.array([1.0, 0, 0])
        e2 = np.cross(axis, e1)
        along = (mine - start) @ axis
        angle = np.arctan2((mine - start) @ e2, (mine - start) @ e1)
        radius = np.hypot((mine - start) @ e1, (mine - start) @ e2)
        columns = max(4, round(2 * np.pi * radius.mean() / pitch))
        row = 0
        while (at := along.min() + 0.3 * pitch + row * pitch * math.sqrt(3) / 2) < along.max():
            for k in range(columns):
                phi = 2 * np.pi * (k + 0.5 * (row % 2)) / columns
                turn = abs((angle - phi + np.pi) % (2 * np.pi) - np.pi) * radius
                off = np.hypot(along - at, turn)
                if off.min() < 0.3 * pitch:
                    sites.append(mine[off.argmin()])
            row += 1
    sites = np.array(sites)

    def nearest(p, n, s):
        """Index of the responsible weld for every point: mirrored welds count
        from len(s) on, welds on the other side of a gap do not count."""
        both = np.concatenate([s, s * MIRROR])
        facing = np.array([surface_normal(*q, g.bones) for q in both])
        d = np.linalg.norm(p[:, None] - both[None], axis=2)
        d[n @ facing.T < -0.3] += 100.0
        k = d.argmin(axis=1)
        return k, d[np.arange(len(p)), k]

    def tidy(s):
        """Welds close to the middle belong on it (one instead of two)."""
        s = s.copy()
        for i in np.nonzero(s[:, 1] < 0.36 * pitch)[0]:
            s[i] = onto_surface(s[i] * [1, 0, 1]) * [1, 0, 1]
        return s

    # right number of welds: a weld on the middle counts once, others twice
    sites = tidy(sites)
    for _ in range(500):
        have = 2 * len(sites) - (sites[:, 1] == 0).sum()
        both = np.concatenate([sites, (sites * MIRROR)[sites[:, 1] > 0]])
        d = np.linalg.norm(sites[:, None] - both[None], axis=2)
        d[np.arange(len(sites)), np.arange(len(sites))] = 1e9
        if d.min() < 0.6 * pitch or have > count + 1:
            sites = np.delete(sites, d.min(axis=1).argmin(), axis=0)
        elif have < count - 1:
            _, gap = nearest(points[::4], normals[::4], sites)
            new = points[::4][gap.argmax()]
            if gap.max() < 0.6 * pitch:
                break
            sites = tidy(np.concatenate([sites, new[None]]))
        else:
            break

    for turn in range(rounds):
        if turn % 10 == 9 and turn < rounds - 5:
            sites = tidy(sites)
            both = np.concatenate([sites, (sites * MIRROR)[sites[:, 1] > 0]])
            d = np.linalg.norm(sites[:, None] - both[None], axis=2)
            d[np.arange(len(sites)), np.arange(len(sites))] = 1e9
            if d.min() < 0.68 * pitch:                 # squeezed in, one goes
                sites = np.delete(sites, d.min(axis=1).argmin(), axis=0)
        k, _d = nearest(points[::2], normals[::2], sites)
        n = len(sites)
        p = np.where((k >= n)[:, None], points[::2] * MIRROR, points[::2])
        k = k % n
        size = np.bincount(k, minlength=n)
        centre = np.stack([np.bincount(k, p[:, j], n) for j in range(3)], axis=1)
        centre = np.where(size[:, None] > 0, centre / np.maximum(size, 1)[:, None], sites)
        centre[sites[:, 1] == 0, 1] = 0.0
        for i in range(n):
            target = sites[i] + 1.5 * (centre[i] - sites[i])      # over-relaxed
            target = ok[np.linalg.norm(ok - target, axis=1).argmin()].copy()
            if sites[i, 1] == 0:
                target = onto_surface(target * [1, 0, 1]) * [1, 0, 1]
            sites[i] = target

    out = []
    for p in sites:
        q = onto_surface(p)
        if p[1] == 0:
            q[1] = 0.0
            out.append(q)
        else:
            out.extend([q, q * MIRROR])
    out = np.array(out)
    d = np.linalg.norm(out[:, None] - out[None], axis=2) + 1e9 * np.eye(len(out))
    d = d.min(axis=1)
    _, gap = nearest(points, normals, out)
    print(f"welds: {len(out)}, distance to the next one {d.min():.1f} .. "
          f"{np.median(d):.1f} .. {d.max():.1f} cm (spread {d.std() / d.mean():.0%}), "
          f"largest gap: {gap.max():.1f} cm from a weld")
    return out


# --------------------------------------------------------------------------
# Mesh
# --------------------------------------------------------------------------

def collapse_short(bm, limit):
    """Remove the very short edges marching cubes leaves behind (cloth springs
    and flattening dislike them) without changing the topology."""
    for _ in range(6):
        used, short = set(), []
        for e in sorted(bm.edges, key=lambda e: e.calc_length()):
            if e.calc_length() > limit:
                break
            a, b = e.verts
            ring = {o for v in (a, b) for k in v.link_edges for o in k.verts}
            if used & ring:
                continue
            na = {k.other_vert(a) for k in a.link_edges}
            nb = {k.other_vert(b) for k in b.link_edges}
            if len(na & nb) != len(e.link_faces) or \
                    (a.is_boundary and b.is_boundary and not e.is_boundary):
                continue                   # would change the topology
            used |= ring
            short.append(e)
        if not short:
            break
        bmesh.ops.collapse(bm, edges=short)


def clean(obj, res, genus):
    """Close one-cell holes of the raster mesh, remove slivers, triangulate.

    Returns the mean edge length, or None if the result is not a closed surface of the expected genus: a
    missing or extra hole would be a missing weld or a leak between them.
    """
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    open_edges = [e for e in bm.edges if not e.is_manifold]
    bmesh.ops.holes_fill(bm, edges=open_edges)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    collapse_short(bm, 0.45 * res)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bad = sum(not e.is_manifold for e in bm.edges)
    found = 1 - (len(bm.verts) - len(bm.edges) + len(bm.faces)) / 2
    volume = bm.calc_volume(signed=True)
    lengths = np.array([e.calc_length() for e in bm.edges])
    area = sum(f.calc_area() for f in bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    print(f"mesh: {len(obj.data.vertices)} verts, {len(open_edges)} open edges "
          f"closed, non-manifold {bad}, genus {found:g} (expected {genus}), "
          f"air {volume:.0f} cm3, foil {area:.0f} cm2, "
          f"edges {lengths.min():.2f}..{lengths.max():.2f} cm")
    if bad or found != genus or volume <= 0:
        return None
    return float(lengths.mean())


def add_weld_discs(obj, welds, g):
    """Span every weld hole with a disc of foil (material slot 1).

    Both sides of a disc are open to the atmosphere. Neighbouring triangles
    get opposite winding, so the cloth pressure on a disc cancels.
    """
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    co = np.array([v.co[:] for v in bm.verts])
    for c in welds:
        n = surface_normal(*c, g.bones)
        u = np.cross(n, [0.3, 0.5, 0.8])
        u /= np.linalg.norm(u)
        w = np.cross(n, u)
        near = np.nonzero(np.linalg.norm(co - c, axis=1) < WELD_R + 1.5)[0]
        q = co[near] - c
        radius = np.hypot(q @ u, q @ w) + 0.3 * abs(q @ n)
        sector = ((np.arctan2(q @ w, q @ u) / (2 * np.pi) + 0.5) * 8).astype(int) % 8
        ring = [near[sector == k][np.argmin(radius[sector == k])]
                for k in range(8) if (sector == k).any()]
        if len(ring) % 2:
            ring.pop()
        mid = bm.verts.new(co[ring].mean(axis=0))
        bm.verts.ensure_lookup_table()
        for k, i in enumerate(ring):
            tri = [mid, bm.verts[i], bm.verts[ring[(k + 1) % len(ring)]]]
            f = bm.faces.new(tri if k % 2 else tri[::-1])
            f.material_index = 1
    bm.to_mesh(obj.data)
    bm.free()


def add_closure(obj, g, step=1.2):
    """Close the front opening with a flat strip: the overlapping plackets
    held by hook-and-loop tape. Returns the vertex indices of the strip.

    One layer of foil in the model. Triangles alternate their winding like on
    the weld discs, there is no air pressure behind the strip.
    """
    rows = g.cuts[g.cuts[:, 0] == CLOSURE]
    if not len(rows):
        return []
    half, low = rows[0, 1:3]
    face = g.cuts[g.cuts[:, 0] == FACE]
    top = face[0, 1] - face[0, 3] if len(face) else \
        g.cuts[(g.cuts[:, 0] == ANY) & (g.cuts[:, 3] == 1), 4].min()
    mid = g.ease + THICK / 2

    def front(y, z):                               # point on the middle surface
        a, b = 0.0, 60.0
        for _ in range(40):
            x = (a + b) / 2
            a, b = (x, b) if distance(x, y, z, g.bones)[0] < mid else (a, x)
        return np.array([a, y, z])

    z = np.linspace(low, top, 400)
    line = np.array([front(0, k) for k in z])
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    z = np.interp(np.arange(0, arc[-1], step), arc, z)
    y = np.linspace(-half, half, round(2 * half / step) + 1)

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    co = np.array([v.co[:] for v in bm.verts])
    grid, strip = [], []
    for i, zi in enumerate(z):
        row = []
        for k, yk in enumerate(y):
            p = front(yk, zi)
            if i == 0 or k in (0, len(y) - 1):     # joined to the chambers
                row.append(bm.verts[int(np.linalg.norm(co - p, axis=1).argmin())])
            else:
                row.append(bm.verts.new(p))
                strip.append(len(co) + len(strip))
                bm.verts.ensure_lookup_table()
        grid.append(row)
    for a, b in zip(grid, grid[1:]):
        for k in range(len(y) - 1):
            for tri in ((a[k], a[k + 1], b[k + 1]), (a[k], b[k], b[k + 1])):
                if len(set(tri)) == 3 and bm.faces.get(tri) is None:
                    bm.faces.new(tri)
    bm.to_mesh(obj.data)
    bm.free()
    obj.vertex_groups.new(name="Velcro").add(strip, 1.0, 'REPLACE')
    return strip


# --------------------------------------------------------------------------
# Inflation
# --------------------------------------------------------------------------

def use_equal_foils(obj, g):
    """Give both foils the size of the sewing pattern.

    The pattern is made from the surface in the middle and used for the inner
    and the outer foil. In the mesh the outer foil is wider than the inner
    one, so the unstretched lengths come from a second shape in which both
    lie (almost) on the middle surface.
    """
    co = rest_positions(obj)
    for i, p in enumerate(co):
        off = distance(*p, g.bones)[0] - g.ease - THICK / 2
        co[i] = p - 0.95 * off * surface_normal(*p, g.bones)
    obj.shape_key_add(name="Basis")
    key = obj.shape_key_add(name="Pattern")
    key.data.foreach_set("co", co.ravel())
    obj.modifiers["Cloth"].settings.rest_shape_key = key


def rest_positions(obj):
    """Vertex positions that define the unstretched foil."""
    keys = obj.data.shape_keys
    points = keys.key_blocks["Pattern"].data if keys else obj.data.vertices
    co = np.empty(len(points) * 3)
    points.foreach_get("co", co)
    return co.reshape(-1, 3)


def pressure_steps(cfg):
    """Inflation as [(frame, pressure)]."""
    if cfg.overpressure <= 1:
        return [(5, 0.0), (cfg.ramp, cfg.pressure)]
    high = cfg.overpressure * cfg.pressure         # irons out wrinkles
    return [(5, 0.0), (0.6 * cfg.ramp, high), (0.8 * cfg.ramp, high),
            (cfg.ramp, cfg.pressure)]


def add_cloth(obj, edge, cfg):
    """Cloth with foil properties per area, converted to springs and vertices.

    Blender gives every spring the same stiffness and every vertex the same
    mass, whatever the mesh. Without the conversion a finer mesh is a stiffer
    and heavier foil. Only the ratio modulus / pressure matters for the final
    shape: 200 cm corresponds to e.g. 6 N/mm foil (0.2 mm at 30 MPa) at 3 kPa.
    """
    cloth = obj.modifiers.new("Cloth", 'CLOTH')
    s = cloth.settings
    s.quality = cfg.quality
    s.mass = 0.1 * edge ** 2
    s.air_damping = 2.0
    s.tension_stiffness = s.compression_stiffness = cfg.modulus * edge
    s.shear_stiffness = 0.4 * cfg.modulus * edge
    s.bending_stiffness = 0.05
    s.tension_damping = s.compression_damping = s.shear_damping = 5.0
    s.bending_damping = 0.5
    s.effector_weights.gravity = 0.02       # foil weight ~ 2 % of the pressure
    # Blender applies (target / volume - 1 + uniform) * factor. Without a target
    # it takes the volume of the rest shape, which is nearly zero for two foils
    # on the same surface: "1" would mean no pressure at all. With a tiny factor
    # the volume does not matter and the pressure is the one asked for.
    s.use_pressure = s.use_pressure_volume = True
    s.target_volume, s.pressure_factor = 1.0, 1e-3
    c = cloth.collision_settings
    c.use_collision = True
    c.distance_min = 0.25
    c.collision_quality = 3
    c.friction = 5.0
    c.use_self_collision = True
    c.self_distance_min = 0.1
    c.self_friction = 1.0

    path = 'modifiers["Cloth"].settings.uniform_pressure_force'
    edit = bpy.context.preferences.edit
    old, edit.keyframe_new_interpolation_type = \
        edit.keyframe_new_interpolation_type, 'LINEAR'
    for frame, value in pressure_steps(cfg):
        s.uniform_pressure_force = value / s.pressure_factor + 1
        obj.keyframe_insert(path, frame=frame)
    edit.keyframe_new_interpolation_type = old
    cloth.point_cache.frame_start = 1
    cloth.point_cache.frame_end = cfg.frames


BRACES_Y = 10.0                    # distance of the braces from the middle


def add_braces(obj, stiffness):
    """Hold the waistband at four places softly at its height, like braces."""
    co = np.array([v.co[:] for v in obj.data.vertices])
    group = obj.vertex_groups.new(name="Braces")
    for front in (1, -1):
        for side in (1, -1):
            near = np.nonzero((co[:, 0] * front > 5) & (abs(co[:, 1] - side * BRACES_Y) < 2.0))[0]
            top = near[co[near, 2] > co[near, 2].max() - 3.0]
            group.add(top.tolist(), 0.8, 'REPLACE')
    s = obj.modifiers["Cloth"].settings
    s.vertex_group_mass = group.name
    s.pin_stiffness = stiffness


def standing_volume(obj, cfg):
    """Air at constant pressure in the resting pose, in cm3."""
    scene, cache = bpy.context.scene, obj.modifiers["Cloth"].point_cache
    cache.frame_end = scene.frame_end = cfg.inflated
    with bpy.context.temp_override(scene=scene, object=obj, active_object=obj):
        bpy.ops.ptcache.bake_all(bake=True)
    tris = np.array([p.vertices[:] for p in obj.data.polygons])
    out = []
    for f in (cfg.inflated - 4, cfg.inflated):
        scene.frame_set(f)
        co = positions(obj)
        out.append(np.einsum("ij,ij->", co[tris[:, 0]],
                             np.cross(co[tris[:, 1]], co[tris[:, 2]])) / 6)
    print(f"standing: air {out[1]:.0f} cm3, 4 frames before {out[0]:.0f}")
    with bpy.context.temp_override(scene=scene, object=obj, active_object=obj):
        bpy.ops.ptcache.free_bake_all()
    cache.frame_end = scene.frame_end = cfg.frames
    scene.frame_set(1)
    return out[1]


def positions(obj):
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    co = np.empty(len(ev.data.vertices) * 3)
    ev.data.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def measure(obj, body_obj, foil_tris, inner, outer, frames):
    """Print air volume, foil strain and contact with the body."""
    from mathutils.bvhtree import BVHTree
    ed = np.array([e.vertices[:] for e in obj.data.edges])
    rest_co = rest_positions(obj)
    rest = np.linalg.norm(rest_co[ed[:, 0]] - rest_co[ed[:, 1]], axis=1)
    rows = []
    for f in frames:
        bpy.context.scene.frame_set(f)
        bvh = BVHTree.FromObject(body_obj, bpy.context.evaluated_depsgraph_get())
        co = positions(obj)
        a, b, c = (co[foil_tris[:, k]] for k in range(3))
        volume = np.einsum("ij,ij->", a, np.cross(b, c)) / 6
        strain = np.linalg.norm(co[ed[:, 0]] - co[ed[:, 1]], axis=1) / np.maximum(rest, 0.05) - 1
        gap, inside = [], 0
        for v in co[inner]:
            hit, normal, _, dist = bvh.find_nearest(v)
            gap.append(dist)
            inside += (v - np.array(hit)) @ np.array(normal) < -0.05
        gap = np.array(gap)
        loft = [bvh.find_nearest(v)[3] for v in co[outer]]
        rows.append((f, volume, np.median(strain), np.percentile(strain, 95),
                     (gap < 0.6).mean(), inside, np.median(loft)))
        print("frame {:3d}: air {:6.0f} cm3 | strain median {:+.1%} p95 {:+.1%}"
              " | inner foil touching body {:.0%} | vertices inside body {}"
              " | outer foil {:.1f} cm off the body"
              .format(*rows[-1]))
    return rows


# --------------------------------------------------------------------------
# Film stress
# --------------------------------------------------------------------------

# Real foil this stands for; only used to print MPa instead of model units.
PRESSURE_PA = 3000.0        # inflation pressure
FOIL_MM = 0.2               # foil thickness
MPA = PRESSURE_PA * 0.01 / (FOIL_MM * 1e-3) * 1e-6    # MPa per (pressure * cm)


def film_stress(obj, cfg):
    """Largest principal stress in MPa, (frames, vertices), from the bake.

    Averages the forces of the springs around every vertex to a stress tensor
    (virial). Checked against p*R/2 (sphere) and p*R, p*R/2 (cylinder): the
    error is below 10 %. Strain per triangle, in contrast, is mostly noise of
    the raster mesh.
    """
    me = obj.data
    n = len(me.vertices)
    ed = np.array([e.vertices[:] for e in me.edges])
    tris = np.array([p.vertices[:] for p in me.polygons])
    rest = rest_positions(obj)
    rest_len = np.linalg.norm(rest[ed[:, 0]] - rest[ed[:, 1]], axis=1)
    # Blender: force = stiffness / mean rest length * elongation
    stiffness = obj.modifiers["Cloth"].settings.tension_stiffness / rest_len.mean()

    def with_neighbours(x):
        y = x.copy()
        np.add.at(y, ed[:, 0], x[ed[:, 1]])
        np.add.at(y, ed[:, 1], x[ed[:, 0]])
        return y

    out = np.empty((cfg.frames, n), dtype=np.float32)
    for f in range(cfg.frames):
        bpy.context.scene.frame_set(f + 1)
        co = positions(obj)
        d = co[ed[:, 0]] - co[ed[:, 1]]
        size = np.linalg.norm(d, axis=1)
        force = stiffness * np.maximum(size - rest_len, 0.0)
        a, b, c = (co[tris[:, k]] for k in range(3))
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 6
        area = np.bincount(tris.ravel(), np.repeat(area, 3), n)
        share = np.einsum("n,ni,nj->nij", 0.5 * force / np.maximum(size, 1e-9), d, d)
        tensor = np.zeros((n, 3, 3))
        np.add.at(tensor, ed[:, 0], share)
        np.add.at(tensor, ed[:, 1], share)
        tensor = with_neighbours(tensor) / with_neighbours(area)[:, None, None]
        out[f] = np.linalg.eigvalsh(tensor)[:, 2] * MPA
    last = out[-1]
    print("film stress at the end: median {:.2f}, p95 {:.2f}, p99 {:.2f} MPa "
          "({:g} kPa, {:g} mm foil)".format(*np.percentile(last, [50, 95, 99]),
                                          PRESSURE_PA / 1000, FOIL_MM))
    if "Velcro" in obj.vertex_groups:
        k = obj.vertex_groups["Velcro"].index
        load = last[[any(g.group == k for g in v.groups) for v in me.vertices]]
        load = load * FOIL_MM * 10                 # MPa * mm = N/mm -> N/cm
        print("pull on the closure: median {:.1f}, p95 {:.1f}, max {:.1f} N per cm "
              "of length".format(*np.percentile(load, [50, 95, 100])))
    return out


def show_stress(obj, stress, top):
    """Color the foil green - yellow - red (0 .. top MPa) and add a scale."""
    me = obj.data
    me.attributes.new("Stress", 'FLOAT', 'POINT')

    def update(scene, *_):
        k = min(max(scene.frame_current, 1), len(stress)) - 1
        me.attributes["Stress"].data.foreach_set("value", stress[k])
        me.update()

    bpy.app.handlers.frame_change_post.append(update)

    stops = ((0.0, (0, .45, .05, 1)), (0.5, (1, .75, 0, 1)), (1.0, (.8, 0, 0, 1)))

    def ramp(nodes):
        node = nodes.new("ShaderNodeValToRGB")
        node.color_ramp.elements.new(0.5)
        for e, (at, color) in zip(node.color_ramp.elements, stops):
            e.position, e.color = at, color
        return node

    nt = bpy.data.materials["Foil"].node_tree
    front = next(k for k in nt.nodes if k.type == 'BSDF_PRINCIPLED')
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "Stress"
    scale = nt.nodes.new("ShaderNodeMath")
    scale.operation = 'DIVIDE'
    scale.inputs[1].default_value = top
    colors = ramp(nt.nodes)
    nt.links.new(attr.outputs["Fac"], scale.inputs[0])
    nt.links.new(scale.outputs[0], colors.inputs[0])
    nt.links.new(colors.outputs[0], front.inputs["Base Color"])

    # scale bar, fixed to the camera
    cam = bpy.context.scene.camera

    def attach(name, data, x, y):
        o = bpy.data.objects.new(name, data)
        bpy.context.scene.collection.objects.link(o)
        o.parent = cam
        o.location = (x, y, -10)
        o.visible_shadow = o.visible_diffuse = o.visible_glossy = False
        return o

    def glow(name):
        m = bpy.data.materials.new(name)
        n = m.node_tree.nodes
        emit = n.new("ShaderNodeEmission")
        m.node_tree.links.new(emit.outputs[0], next(
            k for k in n if k.type == 'OUTPUT_MATERIAL').inputs["Surface"])
        return m, n, emit

    m, n, emit = glow("Scale")
    colors, coord, sep = (ramp(n), n.new("ShaderNodeTexCoord"),
                          n.new("ShaderNodeSeparateXYZ"))
    m.node_tree.links.new(coord.outputs["Generated"], sep.inputs[0])
    m.node_tree.links.new(sep.outputs["X"], colors.inputs[0])
    m.node_tree.links.new(colors.outputs[0], emit.inputs[0])
    bar = bpy.data.meshes.new("Scale")
    bar.from_pydata([(0, 0, 0), (1.6, 0, 0), (1.6, .13, 0), (0, .13, 0)], [],
                    [(0, 1, 2, 3)])
    bar.materials.append(m)
    attach("Scale", bar, -3.3, -1.7)
    ink, n, emit = glow("Ink")
    emit.inputs[0].default_value = (.01, .01, .01, 1)
    labels = [(-3.4 + 1.6 * k / 3, -1.87, f"{top * k / 3:.1f}") for k in range(4)]
    labels += [(-3.3, -1.34, "film stress [MPa]"),
               (-3.3, -1.51, f"{PRESSURE_PA / 1000:g} kPa, {FOIL_MM:g} mm foil")]
    for x, y, text in labels:
        t = bpy.data.curves.new("Label", 'FONT')
        t.body, t.size = text, 0.14
        t.materials.append(ink)
        attach("Scale label", t, x, y)


# --------------------------------------------------------------------------
# Picture
# --------------------------------------------------------------------------

def material(name, color, cut_color, roughness, coat=0.0):
    """Glossy material that disappears in front of the plane x = cut; what
    then shows its back side gets `cut_color`."""
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    n, link = nt.nodes, nt.links.new
    front = next(k for k in n if k.type == 'BSDF_PRINCIPLED')
    out = next(k for k in n if k.type == 'OUTPUT_MATERIAL')
    front.inputs["Roughness"].default_value = roughness
    front.inputs["Coat Weight"].default_value = coat
    geo = n.new("ShaderNodeNewGeometry")
    mix = n.new("ShaderNodeMix")
    mix.data_type = 'RGBA'
    mix.inputs["A"].default_value = (*color, 1)
    mix.inputs["B"].default_value = (*cut_color, 1)
    link(geo.outputs["Backfacing"], mix.inputs["Factor"])
    link(next(o for o in mix.outputs if o.type == 'RGBA'), front.inputs["Base Color"])
    sep = n.new("ShaderNodeSeparateXYZ")
    link(geo.outputs["Position"], sep.inputs[0])
    cut = n.new("ShaderNodeMath")
    cut.operation = 'GREATER_THAN'
    cut.name = "Cut"
    link(sep.outputs["X"], cut.inputs[0])
    cut.inputs[1].default_value = 100.0
    clear = n.new("ShaderNodeBsdfTransparent")
    pick = n.new("ShaderNodeMixShader")
    link(cut.outputs[0], pick.inputs[0])
    link(front.outputs[0], pick.inputs[1])
    link(clear.outputs[0], pick.inputs[2])
    link(pick.outputs[0], out.inputs["Surface"])
    return m


def setup_picture(cfg, mats, low, high):
    scene = bpy.context.scene
    total = cfg.frames + 110                  # inflate, orbit, section view
    mid = (low[2] + high[2]) / 2
    dist = cfg.distance = max(3.3 * (high[2] - low[2]), 2.0 * (high[1] - low[1]))
    k = dist / 220                            # studio grows with the garment
    scene.frame_start, scene.frame_end = 1, total

    def track(obj):
        t = obj.constraints.new('TRACK_TO')
        t.target = target
        t.track_axis, t.up_axis = 'TRACK_NEGATIVE_Z', 'UP_Y'

    target = bpy.data.objects.new("Target", None)
    target.location = (0, 0, mid)
    scene.collection.objects.link(target)
    for name, loc, power, size in (("Key", (150, -120, 130), 6.0e5, 90),
                                   ("Fill", (120, 170, 20), 2.0e5, 120),
                                   ("Rim", (-170, 60, 120), 5.0e5, 60)):
        light = bpy.data.lights.new(name, 'AREA')
        light.energy, light.size = power * k * k, size * k
        o = bpy.data.objects.new(name, light)
        o.location = [k * c for c in loc]
        o.location.z += mid
        scene.collection.objects.link(o)
        track(o)
    world = bpy.data.worlds.new("World")
    world.node_tree.nodes["Background"].inputs[0].default_value = (.75, .8, .88, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.45
    scene.world = world

    cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    cam.data.lens = 50
    cam.data.clip_end = 2000
    scene.collection.objects.link(cam)
    scene.camera = cam
    track(cam)
    # azimuth over time: hold - full orbit - front view with moving cut plane
    a0, a1 = cfg.frames, cfg.frames + 62
    for f in range(1, total + 1):
        t = min(max((f - a0) / (a1 - a0), 0), 1)
        az = math.radians(-35 + 395 * (3 * t * t - 2 * t ** 3))
        cam.location = (dist * math.cos(az), dist * math.sin(az), mid + 0.15 * dist)
        cam.keyframe_insert("location", frame=f)
    for m in mats:
        cut = m.node_tree.nodes["Cut"].inputs[1]
        for f, v in ((a1 + 2, 32.0), (a1 + 28, 0.0)):
            cut.default_value = v
            cut.keyframe_insert("default_value", frame=f)

    r = scene.render
    r.engine = 'CYCLES'
    scene.cycles.samples = cfg.samples
    scene.cycles.use_denoising = True
    scene.cycles.denoising_prefilter = 'FAST'
    scene.cycles.max_bounces = 3
    scene.cycles.transparent_max_bounces = 16
    r.use_persistent_data = True
    r.resolution_x, r.resolution_y = 1280, 720
    r.fps = 25
    scene.view_settings.view_transform = 'AgX'


def write_video(path):
    r = bpy.context.scene.render
    r.image_settings.media_type = 'VIDEO'
    r.image_settings.file_format = 'FFMPEG'
    r.ffmpeg.format = 'MPEG4'
    r.ffmpeg.codec = 'H264'
    r.ffmpeg.constant_rate_factor = 'HIGH'
    r.filepath = path
    r.use_file_extension = False
    bpy.ops.render.render(animation=True)


# --------------------------------------------------------------------------

def script_args():
    """Arguments of this script, also when started by the Blender program."""
    if "--" in sys.argv:
        return sys.argv[sys.argv.index("--") + 1:]
    return [] if bpy.app.binary_path else sys.argv[1:]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("garment", choices=list(GARMENTS))
    p.add_argument("--res", type=float, default=1.0, help="raster size in cm")
    p.add_argument("--frames", type=int, default=80, help="simulated frames")
    p.add_argument("--ramp", type=int, default=55, help="full pressure from here")
    p.add_argument("--pressure", type=float, default=1.0)
    p.add_argument("--overpressure", type=float, default=1.0,
                   help="first inflate to this multiple of the pressure")
    p.add_argument("--modulus", type=float, default=200.0,
                   help="foil modulus per unit pressure, in cm")
    p.add_argument("--quality", type=int, default=8, help="solver steps/frame")
    p.add_argument("--pitch", type=float, default=WELD_PITCH,
                   help="distance between dot welds in cm")
    p.add_argument("--stress", action="store_true", help="color the film stress")
    p.add_argument("--stress-top", type=float, default=1.5, help="MPa shown as red")
    p.add_argument("--load", help="use a scene saved with --blend, no simulation")
    p.add_argument("--unequal-foils", action="store_true",
                   help="outer foil wider than the inner one, unlike the pattern")
    add_measures(p)
    p.add_argument("--move", type=float, metavar="CM3", nargs="?", const=-1.0,
                   help="walk and sit down with this much air at full pressure "
                        "(default: what fits in after --frames)")
    p.add_argument("--seat", type=float, default=2.0,
                   help="room for the foil between seated body and stool in cm")
    p.add_argument("--braces", type=float, nargs="?", const=1.0, metavar="STIFFNESS",
                   help="hold the waistband of shorts or trousers with braces")
    p.add_argument("--no-welds", action="store_true", help="for comparison")
    p.add_argument("--samples", type=int, default=10)
    p.add_argument("--blend", help="save the baked scene here")
    p.add_argument("--out", help="render the video to this .mp4")
    cfg = p.parse_args(script_args())
    if not 5 < cfg.ramp <= cfg.frames:
        p.error("--ramp must be in 6..--frames")
    return cfg


def main():
    cfg = parse_args()
    if cfg.load:
        bpy.ops.wm.open_mainfile(filepath=cfg.load)
        wear = bpy.data.objects[cfg.garment]
        cfg.frames = wear.modifiers["Cloth"].point_cache.frame_end
    else:
        wear = simulate(cfg)
    if cfg.stress:
        stress = film_stress(wear, cfg)
        show_stress(wear, stress, cfg.stress_top)
        if "air" in wear:
            import airwear_move
            airwear_move.report(wear, stress)
            airwear_move.straps(wear)
    if cfg.out:
        write_video(os.path.abspath(cfg.out))


def simulate(cfg):
    """Mesh, bake and picture; returns the garment object."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, cfg.frames

    body, garments = wardrobe(cfg)
    g = garments[cfg.garment]
    welds = weld_centers(g, cfg.pitch)
    if cfg.no_welds:
        welds = welds[:0]
    print(f"{len(welds)} dot welds")
    # Two foils joined along b openings have genus b - 1, plus one per weld.
    # An unlucky raster position can break a thin spot, so try a few.
    for res in cfg.res * np.array([1.0, 0.97, 1.03, 0.94, 0.91, 0.985, 0.955, 0.925, 0.88, 0.85]):
        wear = xbl.render_to_blender(chamber_field(g, welds), float(res),
                                     name=cfg.garment, min_val=-BOUNDS, max_val=BOUNDS)[0]
        edge = clean(wear, res, g.openings - 1 + len(welds))
        if edge:
            break
        bpy.data.objects.remove(wear)
    else:
        raise RuntimeError("no closed chamber of the expected genus found")
    foil_tris = np.array([p.vertices[:] for p in wear.data.polygons])
    rest = np.array([v.co[:] for v in wear.data.vertices])
    inner = np.nonzero([distance(*c, g.bones)[0] < g.ease + 0.2 * THICK for c in rest])[0]
    outer = np.nonzero([distance(*c, g.bones)[0] > g.ease + 0.8 * THICK for c in rest])[0]
    add_weld_discs(wear, welds, g)
    with_discs = len(wear.data.polygons)
    add_closure(wear, g)

    dummy = xbl.render_to_blender(body_field(body), 1.5, name="Body",
                                  min_val=-BOUNDS, max_val=BOUNDS)[0]
    if cfg.move:
        import airwear_move
        cfg.inflated, cfg.frames = cfg.frames, airwear_move.LAST
        moving = airwear_move.animate(dummy, body)
    dummy.modifiers.new("Collision", 'COLLISION')
    dummy.collision.thickness_outer = 0.2
    dummy.collision.cloth_friction = 5.0

    mats = [material("Foil", (.02, .16, .55), (.95, .35, .03), .28, .5),
            material("Weld", (.01, .07, .28), (.01, .07, .28), .4),
            material("Velcro", (.02, .02, .025), (.02, .02, .025), .95),
            material("Dummy", (.62, .56, .48), (.30, .27, .24), .7)]
    for obj, slots in ((wear, mats[:3]), (dummy, mats[3:])):
        obj.data.materials.clear()
        for m in slots:
            obj.data.materials.append(m)
        obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
    face = np.arange(len(wear.data.polygons))
    disc = (face >= len(foil_tris)) & (face < with_discs)
    wear.data.polygons.foreach_set(
        "material_index", np.where(disc, 1, 2 * (face >= with_discs)).astype(np.int32))
    wear.data.polygons.foreach_set("use_smooth", ~disc)

    if cfg.move:                                   # jumps in time: before there is cloth
        room = airwear_move.furnish(moving, dummy, cfg.seat)
        scene.frame_set(1)
    add_cloth(wear, edge, cfg)
    if cfg.braces:
        add_braces(wear, cfg.braces)
    if not cfg.unequal_foils:
        use_equal_foils(wear, g)
    if cfg.move:
        if cfg.move < 0:
            cfg.move = standing_volume(wear, cfg)
        wear["air"] = cfg.move
        airwear_move.close_valve(wear, cfg.move, cfg)
    t0 = time.perf_counter()
    with bpy.context.temp_override(scene=scene, object=wear, active_object=wear):
        bpy.ops.ptcache.bake_all(bake=True)
    if not wear.modifiers["Cloth"].point_cache.is_baked:
        raise RuntimeError("cloth bake failed")
    print(f"baked in {time.perf_counter() - t0:.0f} s")
    n = cfg.frames
    measure(wear, dummy, foil_tris, inner, outer,
            sorted({1, n // 4, n // 2, 3 * n // 4, n - 5, n}) if not cfg.move
            else [80, 91, 112, 122, 132, 188, 220, 235, 250, 290, 330])

    setup_picture(cfg, mats, rest.min(axis=0), rest.max(axis=0))
    if cfg.move:
        airwear_move.camera(room, moving, cfg)
    if cfg.blend:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(cfg.blend), compress=True)
    return wear


if __name__ == "__main__":
    main()
