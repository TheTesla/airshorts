"""Walking and sitting down in an inflated garment (airwear.py --move).

The body stays where it is and moves its legs; floor, stool, camera and lights
("Room") move instead. That gives the same picture and keeps the foil from
being dragged through still air. Movements are slow compared to real ones:
the foil is in balance all the time, there are no impacts.

The enclosed air follows the gas law: the valve is closed after inflation, so
squeezing the chambers raises the pressure in the whole garment.
"""
import math

import bpy
import numpy as np
from mathutils import Vector
from numba import njit

import airwear as aw

STEP = 40                    # frames per walking cycle
WALK = (92, 92 + 2 * STEP)   # first and last frame
SIT = (190, 250)
LAST = 330
LEAN = 12.0                  # degrees the trunk leans back when seated
HIP, KNEE = 75.0, 87.0       # flexion when seated, relative to the trunk
GAS = (101.3 + aw.PRESSURE_PA / 1000) / (aw.PRESSURE_PA / 1000)


def ease(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


@njit
def onto_surface(p, bones):
    """Move every point towards the surface of the body, 3 cm at most."""
    for i in range(len(p)):
        x, y, z = p[i]
        d = min(max(aw.distance(x, y, z, bones)[0], -3.0), 3.0)
        p[i] -= d * aw.surface_normal(x, y, z, bones)


@njit
def normals_at(p, bones):
    out = np.empty_like(p)
    for i in range(len(p)):
        out[i] = aw.surface_normal(p[i, 0], p[i, 1], p[i, 2], bones)
    return out


def pose(frame):
    """(hip left, hip right, knee left, knee right) in degrees, seated 0..1"""
    walk = float(ease((frame - WALK[0]) / 12) * ease((WALK[1] - frame) / 12))
    sit = float(ease((frame - SIT[0]) / (SIT[1] - SIT[0])))
    hips, knees = [], []
    for shift in (0.0, math.pi):
        phi = 2 * math.pi * (frame - WALK[0]) / STEP + shift
        hips.append(walk * (5 + 22 * math.cos(phi)) + sit * HIP)
        knees.append(walk * (5 + 45 * max(0.0, -math.sin(phi)) ** 1.5) + sit * KNEE)
    return (*hips, *knees), sit


class Body:
    """Bones that bend at hip and knee, and a mesh that follows them."""

    def __init__(self, bones):
        self.bones = bones
        legs = bones[bones[:, 8] == aw.LEG_L]
        k = np.linalg.norm(legs[-1, 3:6] - aw.PIVOT) / 134.0
        self.hip = 34.0 * k / math.cos(math.radians(15))     # along the leg axis
        self.knee = np.linalg.norm(legs[-1, :3] - aw.PIVOT)
        self.foot = legs[-1, 7]

    def joint(self, at, side):
        return aw.PIVOT + at * aw.LEG_DIR * (1, 1 - 2 * side, 1)

    def bend(self, p, side, hip, knee, w_hip=1.0, w_knee=1.0):
        """Turn points of one leg about knee and hip (weights 0..1)."""
        p = np.atleast_2d(p).astype(float).copy()
        for at, angle in ((self.knee, -knee * w_knee), (self.hip, hip * w_hip)):
            c = self.joint(at, side)
            a = np.radians(np.broadcast_to(angle, len(p)))
            x, z = p[:, 0] - c[0], p[:, 2] - c[2]
            p[:, 0] = c[0] + x * np.cos(a) - z * np.sin(a)
            p[:, 2] = c[2] + x * np.sin(a) + z * np.cos(a)
        return p

    def posed(self, angles, sit):
        rows = []
        for row in self.bones:
            a, b, ra, rb, limb = row[:3], row[3:6], row[6], row[7], int(row[8])
            if limb in (aw.LEG_L, aw.LEG_R):
                side = limb - aw.LEG_L
                hip, knee = angles[side], angles[2 + side]
                sa, sb = (np.linalg.norm(q - aw.PIVOT) for q in (a, b))
                if sa < self.hip < sb:            # the pelvis does not turn
                    c = self.joint(self.hip, side)
                    rc = ra + (rb - ra) * (self.hip - sa) / (sb - sa)
                    rows.append((*a, *c, ra, rc, limb))
                    a, ra = c, rc
                shin = float(sa > self.knee - 1)
                a, b = (self.bend(q, side, hip, knee, 1.0, shin)[0] for q in (a, b))
            elif limb == aw.TORSO and a[0] < 0 and a[2] < 20:
                # buttocks get flat: the seat carries thighs and buttocks alike
                a, b = a + (-3 * sit, 0, 9 * sit), b + (-2 * sit, 0, 0)
            elif limb == aw.TORSO:
                # soft belly: thighs push it up and out, its girth grows
                z = np.array([a[2], b[2]])
                up = sit * np.interp(z, [16, 30, 46], [7, 3, 0])
                out = sit * np.interp(z, [16, 30, 46], [2, 2, 0])
                more = sit * np.interp(z, [16, 30, 46], [.8, .8, 0])
                a, b = a + (out[0], 0, up[0]), b + (out[1], 0, up[1])
                ra, rb = ra + more[0], rb + more[1]
            rows.append((*a, *b, ra, rb, limb))
        return np.array(rows, dtype=float)

    def skin(self, rest, edges, angles, sit):
        """Vertices of the bent body: turned with the bones, then moved onto
        its smooth surface, so that belly and thighs never overlap."""
        bones = self.posed(angles, sit)
        left = ease((rest[:, 1] + 4) / 8)[:, None]
        p = np.zeros_like(rest)
        no_arm = self.no_arm(rest)
        for side in (0, 1):
            s = (rest - aw.PIVOT) @ (aw.LEG_DIR * (1, 1 - 2 * side, 1))
            q = self.bend(rest, side, angles[side], angles[2 + side],
                          no_arm * ease((s - self.hip + 8) / 16),
                          no_arm * ease((s - self.knee + 7) / 14))
            p += q * (1 - left if side else left)
        n = np.bincount(edges.ravel(), minlength=len(p))[:, None]
        for turn in range(12):
            if turn < 8:                           # even out the grid
                total = np.zeros_like(p)
                np.add.at(total, edges[:, 0], p[edges[:, 1]])
                np.add.at(total, edges[:, 1], p[edges[:, 0]])
                p = p + 0.3 * (total / n - p)
            onto_surface(p, bones)
        return self.unfold(p, edges, n, bones)

    def unfold(self, p, edges, n, bones):
        """The grid must not overlap itself in the fold below the belly: there
        the body would swallow the foil instead of keeping it out."""
        def folded(t):
            normal = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
            out = normals_at(p[t].mean(axis=1), bones)
            return np.einsum("ij,ij->i", normal, out) <= 0

        for turn in range(400):
            if turn % 20 == 0:                     # all of them only now and then
                t = self.tris
            bad = folded(t)
            if not bad.any():
                if len(t) == len(self.tris):
                    break
                t = self.tris
                continue
            near = np.zeros(len(p), dtype=bool)
            near[t[bad]] = True
            for _ in range(4):                     # and the neighbours
                near[edges[near[edges].any(axis=1)]] = True
            mine = edges[near[edges].any(axis=1)]
            t = t[near[t].any(axis=1)]
            for _ in range(3):
                total = np.zeros_like(p)
                np.add.at(total, mine[:, 0], p[mine[:, 1]])
                np.add.at(total, mine[:, 1], p[mine[:, 0]])
                p[near] += 0.5 * (total / n - p)[near]
            q = p[near]
            onto_surface(q, bones)
            p[near] = q
        self.folded = max(getattr(self, "folded", 0), int(folded(self.tris).sum()))
        return p

    def no_arm(self, rest):
        if not hasattr(self, "_no_arm"):
            self._no_arm = np.array([aw.distance(*q, self.bones)[1] < aw.ARM_L for q in rest])
        return self._no_arm

    def ankles(self, angles):
        """Mean and lowest position of the ankles."""
        q = np.array([self.bend(self.joint(self.knee, k), k, angles[k], 0, 1, 0)[0]
                      for k in (0, 1)])
        end = np.linalg.norm(self.bones[self.bones[:, 8] == aw.LEG_L][-1, 3:6] - aw.PIVOT)
        q = np.array([self.bend(self.joint(end, k), k, angles[k], angles[2 + k])[0]
                      for k in (0, 1)])
        return q.mean(axis=0), q[:, 2].min()


def animate(obj, bones):
    """Shape keys with the bent body for every second frame."""
    body = Body(bones)
    me = obj.data
    body.tris = np.array([(f.vertices[0], f.vertices[k], f.vertices[k + 1])
                          for f in me.polygons for k in range(1, len(f.vertices) - 1)])
    rest = np.array([v.co[:] for v in me.vertices])
    edges = np.array([e.vertices[:] for e in me.edges])
    rest = body.skin(rest, edges, (0, 0, 0, 0), 0.0)
    obj.shape_key_add(name="Basis").data.foreach_set("co", rest.ravel())
    frames, known = [0], {}
    for f in range(WALK[0], SIT[1] + 2, 2):
        angles, sit = pose(f)
        key = tuple(np.round([*angles, sit], 3))
        if key not in known:
            known[key] = body.skin(rest, edges, angles, sit)
        obj.shape_key_add(name=f"{f}").data.foreach_set("co", known[key].ravel())
        frames.append(f)
    print(f"body: {body.folded} folded triangles in the worst pose")
    keys = me.shape_keys
    keys.use_relative = False
    for k in keys.key_blocks:
        k.interpolation = 'KEY_LINEAR'
    at = [k.frame for k in keys.key_blocks]
    for f, t in [(1, at[0]), (WALK[0] - 2, at[0])] + list(zip(frames[1:], at[1:])):
        keys.eval_time = t
        keys.keyframe_insert("eval_time", frame=f)
    linear(keys)
    return body


def linear(owner):
    for layer in owner.animation_data.action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for curve in bag.fcurves:
                    for point in curve.keyframe_points:
                        point.interpolation = 'LINEAR'


def close_valve(obj, volume, cfg):
    """Constant pressure while inflating, then a fixed amount of air.

    Blender applies (target / volume - 1 + uniform) * factor. Its target is
    limited to 10000, therefore the gas law is scaled to this target.
    """
    s = obj.modifiers["Cloth"].settings
    s.use_pressure_volume = True
    s.target_volume = target = min(volume, 10000.0)
    weak, stiff = 1e-3, GAS * volume / target
    path = 'modifiers["Cloth"].settings.'
    obj.animation_data_clear()
    hold = cfg.inflated
    for f in range(1, WALK[0] - 1):
        t = float(ease((f - hold) / (WALK[0] - 4 - hold)))
        level = np.interp(f, *zip(*aw.pressure_steps(cfg)))
        s.pressure_factor = factor = weak * (stiff / weak) ** t
        s.uniform_pressure_force = level / factor + 1 - target / volume
        obj.keyframe_insert(path + "pressure_factor", frame=f)
        obj.keyframe_insert(path + "uniform_pressure_force", frame=f)
    linear(obj)


def air(obj, frames):
    """Pressure in kPa for every frame, from the volume as Blender sees it."""
    tris = np.array([p.vertices[:] for p in obj.data.polygons])
    out = []
    for f in frames:
        bpy.context.scene.frame_set(f)
        co = aw.positions(obj)
        v = np.einsum("ij,ij->", co[tris[:, 0]], np.cross(co[tris[:, 1]], co[tris[:, 2]])) / 6
        s = obj.modifiers["Cloth"].settings
        out.append((s.target_volume / v - 1 + s.uniform_pressure_force) * s.pressure_factor
                   * aw.PRESSURE_PA / 1000)
    return np.array(out)


def room_at(body, frame):
    """Location and lean of the room, relative to the resting body."""
    angles, sit = pose(frame)
    lean = math.radians(LEAN * sit)
    (rest, _), (now, low) = body.ankles((0, 0, 0, 0)), body.ankles(angles)
    if sit == 0:
        return (0.0, 0.0, low - rest[2]), 0.0
    x, z = rest[0], rest[2]
    turned = (x * math.cos(lean) + z * math.sin(lean), 0, -x * math.sin(lean) + z * math.cos(lean))
    return (now[0] - turned[0], 0.0, now[2] - turned[2]), lean


def furnish(body, dummy, clearance):
    """Room with a stool that is `clearance` cm away from the seated body."""
    scene = bpy.context.scene
    room = bpy.data.objects.new("Room", None)
    scene.collection.objects.link(room)
    for f in [1, *range(WALK[0], LAST + 1)]:
        room.location, lean = room_at(body, f)
        room.rotation_euler = (0, lean, 0)
        room.keyframe_insert("location", frame=f)
        room.keyframe_insert("rotation_euler", frame=f)
    linear(room)
    if clearance is None:
        return room
    scene.frame_set(LAST)
    bpy.context.view_layer.update()
    inverse = np.array(room.matrix_world.inverted())
    co = aw.positions(dummy) @ inverse[:3, :3].T + inverse[:3, 3]
    hip = np.array(room.matrix_world.inverted() @ Vector(body.joint(body.hip, 0)))
    low = co[(abs(co[:, 0] - hip[0]) < 12) & (co[:, 2] < hip[2])][:, 2].min()
    bpy.ops.mesh.primitive_cube_add(size=1)
    stool = bpy.context.object
    stool.name = "Stool"
    stool.scale = (42, 56, 5)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    for _ in range(2):
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.mesh.subdivide(number_cuts=3)
        bpy.ops.object.mode_set(mode='OBJECT')
    stool.parent = room
    seat = low - clearance
    print(f"stool: {seat - (body.ankles((0, 0, 0, 0))[1] - body.foot):.0f} cm high, "
          f"{clearance:g} cm below the body")
    for f, x in ((1, hip[0] - 140), (WALK[1], hip[0] - 140), (SIT[0] - 4, hip[0] + 6)):
        stool.location = (x, 0, seat - 2.5)
        stool.keyframe_insert("location", frame=f)
    linear(stool)
    stool.modifiers.new("Collision", 'COLLISION')
    stool.collision.thickness_outer = 0.2
    stool.collision.cloth_friction = 5.0
    return room


def camera(room, body, cfg):
    """Camera, lights and floor belong to the room."""
    scene = bpy.context.scene
    scene.frame_end = cfg.frames
    for m in bpy.data.materials:                   # no section view
        if m.node_tree and "Cut" in m.node_tree.nodes:
            m.node_tree.animation_data_clear()
            m.node_tree.nodes["Cut"].inputs[1].default_value = 1e4
    for name in ("Target", "Camera", "Key", "Fill", "Rim"):
        o = bpy.data.objects[name]
        o.parent = room
    cam, target = bpy.data.objects["Camera"], bpy.data.objects["Target"]
    cam.animation_data_clear()
    floor = body.ankles((0, 0, 0, 0))[1] - body.foot - 0.3
    z0 = target.location.z
    for f in range(1, cfg.frames + 1):
        seated = float(ease((f - SIT[0]) / (SIT[1] - SIT[0])))
        turn = (-35 + 360 * ease((f - WALK[0]) / (WALK[1] - WALK[0])) - 30 * seated
                - 150 * ease((f - SIT[1] - 12) / (LAST - SIT[1] - 20)))
        az = math.radians(turn)
        dist = cfg.distance
        target.location = (-25 * seated, 0, z0 - 30 * seated)
        cam.location = (target.location.x + dist * math.cos(az), dist * math.sin(az),
                        target.location.z + 0.2 * dist)
        cam.keyframe_insert("location", frame=f)
        target.keyframe_insert("location", frame=f)
    bpy.ops.mesh.primitive_plane_add(size=2400, location=(0, 0, floor))
    plane = bpy.context.object
    plane.parent = room
    stool, wood = bpy.data.objects.get("Stool"), (.25, .13, .06)
    foot = None
    if stool:                                      # only for the picture
        high = stool.location.z - floor
        bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, -high / 2))
        foot = bpy.context.object
        foot.scale = (16, 16, high)
        foot.parent = stool
    for o, color in ((plane, (.32, .34, .37)), (stool, wood), (foot, wood)):
        if o:
            m = bpy.data.materials.new(o.name)
            shader = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
            shader.inputs["Base Color"].default_value = (*color, 1)
            shader.inputs["Roughness"].default_value = 0.8
            o.data.materials.append(m)


def report(obj, stress):
    """Print pressure and stress over time, write the pressure into the picture."""
    kpa = air(obj, range(1, len(stress) + 1))
    for name, a, b in (("standing", 90, 92), ("walking", *WALK), ("sitting down", *SIT),
                       ("seated", LAST - 40, LAST)):
        p, s = kpa[a - 1:b], stress[a - 1:b]
        print(f"{name:12s}: pressure {p.min():.1f} .. {p.max():.1f} kPa | film stress median "
              f"{np.median(s):.2f}, p95 {np.percentile(s, 95):.2f}, p99 "
              f"{np.percentile(s, 99):.2f} MPa, p99 in the worst frame "
              f"{np.percentile(s, 99, axis=1).max():.2f} MPa")
    label = next(o for o in bpy.data.objects
                 if o.type == 'FONT' and o.data.body.endswith("mm foil")).data

    def update(scene, *_):
        k = min(max(scene.frame_current, 1), len(kpa)) - 1
        label.body = f"air {kpa[k]:.1f} kPa, {aw.FOIL_MM:g} mm foil"

    bpy.app.handlers.frame_change_pre.append(update)


def outline(points):
    """Taut strap over the points (x, z): upper half of their convex hull."""
    out = []
    for p in points[np.lexsort((points[:, 1], points[:, 0]))][::-1]:
        while len(out) > 1:
            (ax, az), (bx, bz) = out[-1] - out[-2], p - out[-2]
            if ax * bz - az * bx > 0:
                break
            out.pop()
        out.append(p)
    return np.array(out)


def straps(obj, frames=LAST, count=48, width=3.0):
    """Two visible braces from the waistband over the shoulders."""
    if "Braces" not in obj.vertex_groups:
        return
    scene, body = bpy.context.scene, bpy.data.objects["Body"]
    k = obj.vertex_groups["Braces"].index
    held = np.array([any(g.group == k for g in v.groups) for v in obj.data.vertices])
    rest = aw.rest_positions(obj)
    path = np.empty((frames, 2, count, 3))
    skin = aw.positions(body)
    shoulder = skin[(abs(skin[:, 1]) > 13) & (abs(skin[:, 1]) < 15)][:, 2].max()
    for f in range(frames):
        scene.frame_set(f + 1)
        co, skin = aw.positions(obj), aw.positions(body)
        for i, side in enumerate((1, -1)):
            ends = [co[held & (rest[:, 0] * x > 0) & (rest[:, 1] * side > 0)].mean(axis=0)
                    for x in (1, -1)]
            y = side * aw.BRACES_Y
            near = skin[(abs(skin[:, 1] - y) < 1.5) & (skin[:, 2] > ends[0][2] + 2)
                        & (skin[:, 2] < shoulder + 3)]
            middle = near[:, [0, 2]].mean(axis=0)
            away = near[:, [0, 2]] - middle
            near = middle + away * (1 + 0.8 / np.linalg.norm(away, axis=1))[:, None]
            between = near[(near[:, 0] < ends[0][0]) & (near[:, 0] > ends[1][0])]
            line = outline(np.vstack([between, ends[0][[0, 2]], ends[1][[0, 2]]]))
            at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
            t = np.linspace(0, at[-1], count)
            path[f, i, :, 0] = np.interp(t, at, line[:, 0])
            path[f, i, :, 2] = np.interp(t, at, line[:, 1])
            path[f, i, :, 1] = np.interp(t / at[-1], [0, .3, .7, 1],
                                         [ends[0][1], y, y, ends[1][1]])
    half = np.array([0, width / 2, 0])
    all_frames = np.stack([path - half, path + half], axis=3).reshape(frames, -1, 3)
    faces = [(i * 2 * count + 2 * j + np.array([0, 1, 3, 2])).tolist()
             for i in range(2) for j in range(count - 1)]
    me = bpy.data.meshes.new("Straps")
    me.from_pydata(all_frames[0].tolist(), [], faces)
    o = bpy.data.objects.new("Straps", me)
    scene.collection.objects.link(o)
    m = bpy.data.materials.new("Straps")
    shader = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    shader.inputs["Base Color"].default_value = (.03, .03, .035, 1)
    me.materials.append(m)

    def update(scene, *_):
        f = min(max(scene.frame_current, 1), frames) - 1
        me.vertices.foreach_set("co", all_frames[f].ravel())
        me.update()

    bpy.app.handlers.frame_change_pre.append(update)
