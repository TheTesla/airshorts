import bpy
import bmesh
import math
from mathutils import Matrix, Vector

# --- Parameter ---------------------------------------------------------
LENGTH = 90.0
Z_CUT = LENGTH / 2 - 25
RADIUS = 15.0
ANGLE = 30.0
WALL = 1.0
OVERSHOOT = 0.1
SEGMENTS = 32
PIVOT = Vector((0.0, 0.0, LENGTH / 2))

MAX_EDGE = 5.0          # kleiner = feiner, aber deutlich langsamer
FRAMES = 120
RAMP_FRAMES = 60        # Druck steigt bis zu diesem Frame linear an
DROP_HEIGHT = 5.0
TABLE_SIZE = 300.0

PRESSURE = 1.0         # stabiler Bereich laut Test: ca. 0.05 bis 1.0 (5.0 explodiert)
TENSION = 80.0          # Blender-Standard
COMPRESSION = 3.0      # Blender-Standard
SHEAR = 40.0             # Blender-Standard
BENDING = 0.1           # Blender-Standard
USE_GRAVITY = True      # False = nur Druck, ohne Fall und Tisch-Effekt


# --- Geometrie ----------------------------------------------------------
def make_branch(angle_deg, radius, depth, pivot, z_cut):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=SEGMENTS,
                          radius1=radius, radius2=radius, depth=depth)
    bmesh.ops.rotate(bm, cent=pivot, verts=bm.verts,
                     matrix=Matrix.Rotation(math.radians(angle_deg), 3, 'X'))
    bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:],
                           plane_co=(0.0, 0.0, z_cut), plane_no=(0.0, 0.0, 1.0),
                           clear_outer=True)
    cut_edges = [e for e in bm.edges
                 if all(abs(v.co.z - z_cut) < 1e-4 for v in e.verts)]
    bmesh.ops.holes_fill(bm, edges=cut_edges)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
    return bm


def bm_to_object(bm, name):
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def remove_object(obj):
    mesh = obj.data
    bpy.data.objects.remove(obj, do_unlink=True)
    if mesh.users == 0:
        bpy.data.meshes.remove(mesh)


def boolean(target, other, operation):
    mod = target.modifiers.new(operation, 'BOOLEAN')
    mod.operation = operation
    mod.solver = 'EXACT'
    mod.object = other
    with bpy.context.temp_override(object=target, active_object=target):
        bpy.ops.object.modifier_apply(modifier=mod.name)


def full_solid(name, radius, depth, angle, pivot, z_cut):
    a = bm_to_object(make_branch(+angle / 2, radius, depth, pivot, z_cut), name)
    b = bm_to_object(make_branch(-angle / 2, radius, depth, pivot, z_cut), name + "_b")
    try:
        boolean(a, b, 'UNION')
    finally:
        remove_object(b)
    return a


def build_pipe():
    outer = inner = None
    try:
        outer = full_solid("Pipe", RADIUS + WALL, LENGTH, ANGLE, PIVOT, Z_CUT)
        inner = full_solid("Pipe_inner", RADIUS, LENGTH + 2 * OVERSHOOT,
                           ANGLE, PIVOT, Z_CUT + OVERSHOOT)
        boolean(outer, inner, 'DIFFERENCE')
    finally:
        if inner is not None:
            remove_object(inner)
    return outer


def check(obj):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    boundary = sum(1 for e in bm.edges if not e.is_manifold)
    volume = bm.calc_volume(signed=True)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return boundary, volume


# --- Vorbereitung für Cloth ---------------------------------------------
def prepare_chamber(obj):
    """Doppelte Vertices entfernen, Normalen korrigieren, triangulieren, verfeinern."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    n0 = len(bm.verts)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
    print("Doppelte Vertices vor Verfeinerung entfernt:", n0 - len(bm.verts))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])

    for _ in range(8):
        long_edges = [e for e in bm.edges if e.calc_length() > MAX_EDGE]
        if not long_edges:
            break
        bmesh.ops.subdivide_edges(bm, edges=long_edges, cuts=1, use_grid_fill=True)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)

    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    print("verts nach prepare_chamber:", len(obj.data.vertices))


def create_table(z):
    bpy.ops.mesh.primitive_plane_add(size=TABLE_SIZE, location=(0.0, 0.0, z))
    table = bpy.context.object
    table.name = "Collision_Table"
    table.modifiers.new("Collision", 'COLLISION')
    table.collision.thickness_outer = 0.05
    table.display_type = 'WIRE'
    table.hide_render = True
    table.collision.cloth_friction = 10.0
    table.collision.damping = 0.8
    return table


def evaluated_stats(obj):
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    zs = [v.co.z for v in ev.data.vertices]
    bm = bmesh.new()
    bm.from_mesh(ev.data)
    vol = bm.calc_volume(signed=True)
    bm.free()
    return min(zs), max(zs), vol


# --- Simulation ---------------------------------------------------------
def inflate(obj):
    min_z = min(v.co.z for v in obj.data.vertices)

    if USE_GRAVITY:
        # Anhebung ins Mesh einbacken, Tisch darunter
        obj.data.transform(Matrix.Translation((0.0, 0.0, DROP_HEIGHT)))
        obj.data.update()
        create_table(min_z)

    cloth = obj.modifiers.new("Cloth", 'CLOTH')
    s = cloth.settings
    s.quality = 5
    s.mass = 0.3
    s.air_damping = 2.0
    s.tension_stiffness = TENSION
    s.compression_stiffness = COMPRESSION
    s.shear_stiffness = SHEAR
    s.bending_stiffness = BENDING
    s.tension_damping = 50.0             # weniger Nachschwingen
    s.compression_damping = 50.0
    s.shear_damping = 50.0
    s.bending_damping = 1.0
    s.effector_weights.gravity = 1.0 if USE_GRAVITY else 0.0

    c = cloth.collision_settings
    c.use_collision = USE_GRAVITY          # ohne Tisch keine Kollision nötig
    c.distance_min = 0.3
    c.collision_quality = 5                  # mehr Iterationen gegen Durchdringen

    c.use_self_collision = True              # Folien dürfen sich nicht durchdringen
    c.self_distance_min = 0.1                # Mindestabstand zwischen den Lagen
    c.self_friction = 5.0
    c.self_impulse_clamp = 0.0
    
    s.use_pressure = True
    s.use_pressure_volume = False

    # Druckrampe per Keyframe (im Test als funktionierend bestätigt)
    path = 'modifiers["Cloth"].settings.uniform_pressure_force'
    s.uniform_pressure_force = 0.0
    obj.keyframe_insert(path, frame=1)
    s.uniform_pressure_force = PRESSURE
    obj.keyframe_insert(path, frame=RAMP_FRAMES)

    cloth.point_cache.frame_start = 1
    cloth.point_cache.frame_end = FRAMES

    scene = bpy.context.scene
    scene.use_gravity = True
    scene.gravity = (0.0, 0.0, -9.81)
    scene.frame_start, scene.frame_end = 1, FRAMES

    print("Rohr min z (Start) =", min_z + (DROP_HEIGHT if USE_GRAVITY else 0.0),
          "| Tisch z =", min_z if USE_GRAVITY else "-")
    for f in range(1, FRAMES + 1):
        scene.frame_set(f)
        if f in (1, 5, 15, 30, 60, 90, FRAMES):
            zmin, zmax, vol = evaluated_stats(obj)
            print(f"Frame {f:3d}: z {zmin:7.2f} .. {zmax:7.2f} | Volumen {vol:9.1f}")
    return obj


# --- Hauptteil ----------------------------------------------------------
pipe = build_pipe()
boundary, vol0 = check(pipe)
print("Start: boundary =", boundary, " Volumen =", round(vol0, 1))
prepare_chamber(pipe)
inflate(pipe)
bpy.context.scene.frame_set(1)
