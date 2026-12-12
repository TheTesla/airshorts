"""Inflate an imported STL as a cloth pressure chamber (Blender 5.x library).

Library use:

    import airshorts_frei_auf_tisch_lite_2_stl as chamber
    chamber.run(chamber.Config(stl="part.stl", frames=120))

Script use (everything after '--' goes to this script):

    blender -b -P airshorts_frei_auf_tisch_lite_2_stl.py -- part.stl --frames 120 --pressure 0.5

Pipeline (EVA):
    E  ingest         load STL -> weld/orient -> optional remesh -> Solidify
                      (inner shell) -> triangulate + refine
    V  place_in_scene lift the object, collision table, cloth + linear
                      pressure ramp
       bake           ONE simulation run: bake the point cache
       measure        step through the BAKED cache (no re-simulation) and
                      read geometry + tensile strain from it
    A  present        stress material, per-frame colors, scrub handler

Consistency guarantees (the reason for this layout):
    * The simulation runs exactly once (the bake). Strain and statistics are
      read from that very cache, so colors always match the baked geometry.
    * A baked cache survives writes to the base mesh (color attribute); an
      unbaked one is invalidated by them. Therefore: bake first, color after.
    * All rest-pose data (edges, triangles, rest lengths) is captured once,
      after refinement and before the bake; topology never changes afterwards.
    * Strain is tension only (compression clamped to 0): cloth wrinkles are
      compression and would only add color noise.
"""

import argparse
import logging
import os
import sys
import time
from dataclasses import dataclass, field, fields

import bmesh
import bpy
import numpy as np
from mathutils import Matrix

log = logging.getLogger("cloth_chamber")

OBJ_NAME = "Solid"
TABLE_NAME = "Collision_Table"
ATTR_NAME = "Stress"
LOG_FRAMES = (1, 5, 15, 30, 60, 90)


# --------------------------------------------------------------------------
# Configuration (single source of truth; CLI is generated from these fields)
# --------------------------------------------------------------------------

def opt(default, help="", short=None, flag=None):
    """Dataclass field carrying its CLI metadata."""
    return field(default=default,
                 metadata={"help": help, "short": short, "flag": flag})


@dataclass
class Config:
    """All tunables. Every field except `stl` is a CLI flag (underscores ->
    dashes; bools get --x/--no-x). Units are whatever the STL uses."""
    stl: str = ""   # path to STL ("" = first .stl near this script)

    # timing / loading
    frames: int = opt(120, "last frame (= cache end)", "f")
    ramp_frames: int = opt(60, "pressure rises linearly up to this frame",
                           "r", "ramp")
    pressure: float = opt(1.0, "final pressure; stable range ~0.05..1.0", "p")
    wall: float = opt(1.0, "inner shell thickness (match your CAD wall; the "
                           "STL carries no wall info)", "w")
    max_edge: float = opt(5.0, "refine edges longer than this")
    max_verts: int = opt(30000, "refinement vertex cap (self-collision cost "
                                "grows ~quadratically)", "m")
    remesh_target: int = opt(0, "0 = off; N = QuadriFlow to ~N triangles",
                             flag="remesh")

    # scene
    gravity: bool = opt(True, "drop onto a table; off = pressure only")
    drop_height: float = opt(5.0, "initial height above the table")
    table_size: float = opt(300.0, "collision table edge length")

    # cloth physics
    cloth_quality: int = opt(5, "cloth solver steps per frame")
    mass: float = opt(0.3)
    air_damping: float = opt(2.0)
    tension: float = opt(80.0)
    compression: float = opt(3.0)
    shear: float = opt(40.0)
    bending: float = opt(0.1)
    damping: float = opt(50.0, "tension/compression/shear damping")
    bending_damping: float = opt(1.0)
    collision_distance: float = opt(0.3)
    collision_quality: int = opt(3, "collision iterations per step", "q")
    self_distance: float = opt(0.1)
    self_friction: float = opt(5.0)

    # stress coloring
    stress: bool = opt(True, "compute and show the strain coloring")
    stress_scale: float = opt(0.15, "fixed strain mapped to full red "
                                    "(used with --no-stress-auto)", "s")
    stress_auto: bool = opt(True, "scale = p95 of all non-zero strain values")
    stress_start_frame: int = opt(6, "skip the drop/impact phase")
    smooth_iterations: int = opt(2, "strain neighbor smoothing passes")
    setup_viewport: bool = opt(True, "switch 3D views to material preview "
                                     "(GUI only)")

    def validate(self, parser=None):
        def err(msg):
            if parser is not None:
                parser.error(msg)
            raise ValueError(msg)
        if self.frames < 2:
            err("--frames must be >= 2")
        if not 2 <= self.ramp_frames <= self.frames:
            err(f"--ramp must be in 2..--frames ({self.frames})")
        if self.pressure < 0:
            err("--pressure must be >= 0")
        if self.wall <= 0:
            err("--wall must be > 0")
        if self.max_edge <= 0 or self.max_verts <= 0:
            err("--max-edge and --max-verts must be > 0")
        if self.remesh_target < 0:
            err("--remesh must be >= 0")
        if self.drop_height < 0:
            err("--drop-height must be >= 0")
        if self.collision_quality < 1 or self.cloth_quality < 1:
            err("--collision-quality and --cloth-quality must be >= 1")
        if self.stress_scale <= 0:
            err("--stress-scale must be > 0 (use --no-stress to disable)")
        if not 1 <= self.stress_start_frame <= self.frames:
            err(f"--stress-start-frame must be in 1..--frames ({self.frames})")
        if self.smooth_iterations < 0:
            err("--smooth-iterations must be >= 0")


def config_from_dict(d):
    """Config from a plain dict (unknown keys raise TypeError)."""
    return Config(**d)


def parse_args(argv=None):
    """Build a Config from CLI args (Blender passes everything after '--')."""
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser(
        description="Inflate an imported STL as a cloth pressure chamber.")
    p.add_argument("stl", nargs="?", default=None,
                   help="path to the STL (default: first .stl near this script)")
    for f in fields(Config):
        if f.name == "stl":
            continue
        meta = f.metadata
        names = ["--" + (meta.get("flag") or f.name.replace("_", "-"))]
        if meta.get("short"):
            names.insert(0, "-" + meta["short"])
        kw = {"dest": f.name, "default": f.default, "help": meta.get("help")}
        if f.type is bool:
            kw["action"] = argparse.BooleanOptionalAction
        else:
            kw["type"] = f.type
        p.add_argument(*names, **kw)
    args = vars(p.parse_args(argv))
    args["stl"] = os.path.abspath(os.path.expanduser(args["stl"])) \
        if args["stl"] else ""
    cfg = Config(**args)
    cfg.validate(p)
    return cfg


# --------------------------------------------------------------------------
# NumPy mesh helpers (no Python loops over mesh data)
# --------------------------------------------------------------------------

def get_co(me):
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def get_edges(me):
    ed = np.empty(len(me.edges) * 2, dtype=np.int32)
    me.edges.foreach_get("vertices", ed)
    return ed.reshape(-1, 2)


def get_tris(me):
    """(n, 3) vertex indices; requires a fully triangulated mesh."""
    if len(me.loops) != 3 * len(me.polygons):
        raise ValueError("mesh is not fully triangulated")
    t = np.empty(len(me.polygons) * 3, dtype=np.int32)
    me.polygons.foreach_get("vertices", t)
    return t.reshape(-1, 3)


def signed_volume(co, tris):
    a, b, c = co[tris[:, 0]], co[tris[:, 1]], co[tris[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


@dataclass
class Topology:
    """Rest-pose data captured once; pure NumPy (unit-testable without bpy)."""
    ed: np.ndarray        # (E, 2) edge vertex indices
    tris: np.ndarray      # (T, 3) triangle vertex indices
    inv_rest: np.ndarray  # (E,) 1 / rest length (0 for degenerate edges)
    inv_deg: np.ndarray   # (V,) 1 / vertex degree (clipped to >= 1)
    src: np.ndarray       # (2E,) directed edges for neighbor averaging
    dst: np.ndarray

    @classmethod
    def from_arrays(cls, co, ed, tris):
        rest = np.linalg.norm(co[ed[:, 0]] - co[ed[:, 1]], axis=1)
        inv_rest = np.zeros_like(rest)
        ok = rest > 1e-9
        inv_rest[ok] = 1.0 / rest[ok]
        deg = np.bincount(ed.ravel(), minlength=len(co)).clip(1)
        return cls(ed, tris, inv_rest, 1.0 / deg,
                   np.concatenate([ed[:, 0], ed[:, 1]]),
                   np.concatenate([ed[:, 1], ed[:, 0]]))


def compute_strain(co, topo, iterations=2):
    """Per-vertex tensile strain max(0, l - l0)/l0, neighbor-smoothed.

    Edge strain -> vertex mean -> `iterations` passes of (self + neighbor
    mean)/2. Smoothing and mesh resolution both affect peak heights, so the
    color scale is not transferable between different resolutions.
    """
    ed, n = topo.ed, len(co)
    length = np.linalg.norm(co[ed[:, 0]] - co[ed[:, 1]], axis=1)
    strain = np.maximum(length * topo.inv_rest - 1.0, 0.0) * (topo.inv_rest > 0)
    v = (np.bincount(ed[:, 0], weights=strain, minlength=n)
         + np.bincount(ed[:, 1], weights=strain, minlength=n)) * topo.inv_deg
    for _ in range(iterations):
        nb = np.bincount(topo.src, weights=v[topo.dst], minlength=n)
        v = 0.5 * (v + nb * topo.inv_deg)
    return v


def strain_to_rgba(v, scale):
    """Strain -> flat float32 RGBA (green -> yellow -> red), linear."""
    t = np.clip(v / scale, 0.0, 1.0)
    rgba = np.empty((len(t), 4), dtype=np.float32)
    rgba[:, 0] = np.minimum(1.0, 2 * t)
    rgba[:, 1] = np.minimum(1.0, 2 * (1 - t))
    rgba[:, 2] = 0.0
    rgba[:, 3] = 1.0
    return rgba.ravel()


# --------------------------------------------------------------------------
# STL discovery
# --------------------------------------------------------------------------

def candidate_dirs():
    """Directories to search for an STL, in priority order: real __file__
    (a fake one like "Text" is ignored), saved .blend, text-editor .py files,
    -P arguments, cwd."""
    dirs = []
    f = globals().get("__file__")
    if f and os.path.isfile(f):
        dirs.append(os.path.dirname(os.path.abspath(f)))
    if bpy.data.filepath:
        dirs.append(os.path.dirname(os.path.abspath(bpy.data.filepath)))
    for t in bpy.data.texts:
        if t.filepath and t.filepath.lower().endswith(".py"):
            fp = bpy.path.abspath(t.filepath)
            if os.path.isfile(fp):
                dirs.append(os.path.dirname(fp))
    for a in sys.argv:
        if a.lower().endswith(".py") and os.path.isfile(a):
            dirs.append(os.path.dirname(os.path.abspath(a)))
    dirs.append(os.getcwd())
    return list(dict.fromkeys(d for d in dirs if d))


def find_stl(stl_path=""):
    """Explicit path, else the first .stl (alphabetical) in candidate dirs."""
    if stl_path:
        if not os.path.isfile(stl_path):
            raise FileNotFoundError("STL not found: " + stl_path)
        return stl_path
    searched = []
    for here in candidate_dirs():
        stls = sorted(f for f in os.listdir(here)
                      if f.lower().endswith(".stl") and not f.startswith("."))
        if stls:
            if len(stls) > 1:
                log.info("several .stl files in %s - using %s", here, stls[0])
            return os.path.join(here, stls[0])
        searched.append(here)
    raise RuntimeError("No .stl found. Searched: " + ", ".join(searched)
                       + " - pass an STL path or set Config.stl.")


# --------------------------------------------------------------------------
# Scene cleanup (re-running must not accumulate objects)
# --------------------------------------------------------------------------

def remove_previous():
    """Remove objects/meshes/materials created by an earlier run."""
    _COLOR_DATA.clear()
    for name in (OBJ_NAME, TABLE_NAME):
        o = bpy.data.objects.get(name)
        if o is not None:
            me = o.data
            bpy.data.objects.remove(o, do_unlink=True)
            if me is not None and me.users == 0:
                bpy.data.meshes.remove(me)
    for m in [m for m in bpy.data.materials
              if m.name.startswith("StressMaterial") and m.users == 0]:
        bpy.data.materials.remove(m)


# --------------------------------------------------------------------------
# Mesh preparation
# --------------------------------------------------------------------------

def import_stl(path, name):
    before = set(bpy.data.objects)
    bpy.ops.wm.stl_import(filepath=path)
    obj = next(o for o in bpy.data.objects if o not in before)
    obj.name = obj.data.name = name
    return obj


def weld_and_orient(bm, dist=1e-4):
    """Weld duplicates and make normals consistent (outward per component).
    Returns (non_manifold_edge_count, signed_volume)."""
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=dist)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
    return non_manifold, bm.calc_volume(signed=True)


def _apply_modifier(obj, mod):
    with bpy.context.temp_override(object=obj, active_object=obj):
        bpy.ops.object.modifier_apply(modifier=mod.name)


def _decimate(obj, ratio):
    mod = obj.modifiers.new("PreDecimate", 'DECIMATE')
    mod.ratio = ratio
    _apply_modifier(obj, mod)
    return len(obj.data.polygons)


def _quadriflow(obj, target_quads):
    with bpy.context.temp_override(object=obj, active_object=obj):
        bpy.ops.object.quadriflow_remesh(
            target_faces=target_quads, use_mesh_symmetry=False,
            use_preserve_sharp=True, use_preserve_boundary=True, mode='FACES')


QF_ABORT_MAX_TRIES = 6


def remesh_to_target(obj, target_tris, tris_original, vol_original):
    """QuadriFlow-remesh to ~target_tris triangles. Returns True on success.

    target_tris counts TRIANGLES (QuadriFlow gets target_tris // 2 quads).
    QuadriFlow sometimes aborts instantly (triangle count unchanged); then the
    input is decimated to the midpoint between source and target and the
    attempt repeated, at most QF_ABORT_MAX_TRIES times, with a decimate-only
    fallback. The result is validated by volume loss and open edges.
    """
    if abs(tris_original - target_tris) <= target_tris * 0.15:
        log.info("remesh skipped: %d triangles, target %d (within 15%%)",
                 tris_original, target_tris)
        return True

    target_quads = max(4, target_tris // 2)
    log.info("remesh (QuadriFlow): target %d tris = %d quads (original %d)",
             target_tris, target_quads, tris_original)
    src_tris = len(obj.data.polygons)
    for attempt in range(1, QF_ABORT_MAX_TRIES + 1):
        before = len(obj.data.polygons)
        _quadriflow(obj, target_quads)
        if len(obj.data.polygons) != before:
            break                                   # QuadriFlow accepted
        mid = max(target_tris, (src_tris + target_tris) // 2)
        if mid >= before:
            log.warning("attempt %d: QuadriFlow keeps aborting - "
                        "decimate-only to %d", attempt, target_tris)
            _decimate(obj, target_tris / max(1, before))
            break
        log.info("attempt %d: QuadriFlow aborted - decimating to %d",
                 attempt, mid)
        src_tris = _decimate(obj, mid / max(1, before))
        if src_tris >= before:
            log.warning("decimate no longer shrinks - giving up remesh")
            return False
    else:
        log.warning("QuadriFlow failed after %d attempts - giving up remesh",
                    QF_ABORT_MAX_TRIES)
        return False

    # QuadriFlow can leave micro-holes at sharp edges: close, weld, validate.
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if not e.is_manifold])
    open_edges, vol_new = weld_and_orient(bm, 1e-5)
    n_new = len(bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    loss = 1.0 - vol_new / vol_original if vol_original > 0 else 0.0
    log.info("remesh result: %d faces, volume %.1f (original %.1f, loss "
             "%.2f%%), open edges=%d", n_new, vol_new, vol_original,
             loss * 100, open_edges)
    if loss > 0.05 or open_edges > 2:
        log.warning("remesh result unusable (loss > 5%% or > 2 open edges)")
        return False
    return True


def load_stl(path, cfg):
    """Import, clean, optionally remesh, then build the inner shell."""
    obj = import_stl(path, OBJ_NAME)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    open_edges, vol0 = weld_and_orient(bm)
    n_tris = len(bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    co, ed = get_co(obj.data), get_edges(obj.data)
    longest = np.linalg.norm(co[ed[:, 0]] - co[ed[:, 1]], axis=1).max(initial=0)
    log.info("STL %s: verts=%d tris=%d volume=%.1f longest_edge=%.3f "
             "open_edges=%d", path, len(co), n_tris, vol0, longest, open_edges)
    if open_edges:
        log.warning("mesh is not watertight (%d open/non-manifold edges) - "
                    "Solidify and pressure will misbehave", open_edges)

    if cfg.remesh_target > 0:
        backup = obj.data.copy()
        if not remesh_to_target(obj, cfg.remesh_target, n_tris, vol0):
            rejected, obj.data = obj.data, backup   # restore pristine mesh
            bpy.data.meshes.remove(rejected)
        else:
            bpy.data.meshes.remove(backup)
        obj.data.name = OBJ_NAME

    # Inner shell. use_even_offset=False: even offset pushes vertices far out
    # at sharp convex edges (spikes).
    mod = obj.modifiers.new("Solidify", 'SOLIDIFY')
    mod.thickness = cfg.wall
    mod.offset = -1.0          # inward
    mod.use_even_offset = False
    _apply_modifier(obj, mod)
    return obj


def prepare_chamber(obj, cfg):
    """Orient both shells (outward from their own volume), triangulate and
    refine long edges up to max_verts."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])

    for _ in range(8):
        lengths = [(e.calc_length(), e) for e in bm.edges]
        long_edges = [(l, e) for l, e in lengths if l > cfg.max_edge]
        budget = cfg.max_verts - len(bm.verts)
        if not long_edges or budget <= 0:
            break
        capped = len(long_edges) > budget   # one new vertex per cut edge
        if capped:
            long_edges.sort(key=lambda t: t[0], reverse=True)
            long_edges = long_edges[:budget]
        bmesh.ops.subdivide_edges(bm, edges=[e for _, e in long_edges],
                                  cuts=1, use_grid_fill=True)
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces
                                         if len(f.verts) > 3])
        if capped:
            break

    bm.to_mesh(obj.data)
    bm.free()
    log.info("chamber ready: %d verts, %d tris", len(obj.data.vertices),
             len(obj.data.polygons))


def ingest(cfg):
    """E - load the STL and build the chamber. Returns the object."""
    obj = load_stl(find_stl(cfg.stl), cfg)
    prepare_chamber(obj, cfg)
    return obj


# --------------------------------------------------------------------------
# Scene + cloth
# --------------------------------------------------------------------------

def create_table(z, size):
    bpy.ops.mesh.primitive_plane_add(size=size, location=(0.0, 0.0, z))
    table = bpy.context.object
    table.name = TABLE_NAME
    table.modifiers.new("Collision", 'COLLISION')
    table.collision.thickness_outer = 0.05
    table.collision.cloth_friction = 10.0
    table.collision.damping = 0.8
    table.display_type = 'WIRE'
    table.hide_render = True
    return table


def setup_cloth(obj, cfg):
    cloth = obj.modifiers.new("Cloth", 'CLOTH')
    s = cloth.settings
    s.quality = cfg.cloth_quality
    s.mass = cfg.mass
    s.air_damping = cfg.air_damping
    s.tension_stiffness = cfg.tension
    s.compression_stiffness = cfg.compression
    s.shear_stiffness = cfg.shear
    s.bending_stiffness = cfg.bending
    s.tension_damping = s.compression_damping = s.shear_damping = cfg.damping
    s.bending_damping = cfg.bending_damping
    s.effector_weights.gravity = 1.0 if cfg.gravity else 0.0
    s.use_pressure = True
    s.use_pressure_volume = False

    c = cloth.collision_settings
    c.use_collision = cfg.gravity            # no table -> no collision needed
    c.distance_min = cfg.collision_distance
    c.collision_quality = cfg.collision_quality
    c.use_self_collision = True              # shells must not interpenetrate
    c.self_distance_min = cfg.self_distance
    c.self_friction = cfg.self_friction
    c.self_impulse_clamp = 0.0

    # Pressure ramp: two keyframes, forced LINEAR (the default is Bezier).
    # Done via the preference so it also works with Blender 5's layered
    # actions, where fcurve access changed.
    path = 'modifiers["Cloth"].settings.uniform_pressure_force'
    edit = bpy.context.preferences.edit
    old_interp = edit.keyframe_new_interpolation_type
    edit.keyframe_new_interpolation_type = 'LINEAR'
    try:
        s.uniform_pressure_force = 0.0
        obj.keyframe_insert(path, frame=1)
        s.uniform_pressure_force = cfg.pressure
        obj.keyframe_insert(path, frame=cfg.ramp_frames)
    finally:
        edit.keyframe_new_interpolation_type = old_interp

    cloth.point_cache.frame_start = 1
    cloth.point_cache.frame_end = cfg.frames
    return cloth


def place_in_scene(obj, cfg):
    """Lift the object (drop), add the table, then attach cloth. The cloth is
    attached last so it starts from the final rest position."""
    scene = bpy.context.scene
    scene.use_gravity = True
    scene.gravity = (0.0, 0.0, -9.81)
    scene.frame_start, scene.frame_end = 1, cfg.frames
    if cfg.gravity:
        table_z = float(get_co(obj.data)[:, 2].min())
        obj.data.transform(Matrix.Translation((0.0, 0.0, cfg.drop_height)))
        obj.data.update()
        create_table(table_z, cfg.table_size)
    setup_cloth(obj, cfg)


# --------------------------------------------------------------------------
# Bake (the one and only simulation run)
# --------------------------------------------------------------------------

def ensure_stress_attribute(obj):
    """Create the color attribute (all green = strain 0). Runs BEFORE the
    bake so the base mesh is final when the cache is created."""
    me = obj.data
    if ATTR_NAME not in me.color_attributes:
        me.color_attributes.new(ATTR_NAME, 'FLOAT_COLOR', 'POINT')
    me.color_attributes[ATTR_NAME].data.foreach_set(
        "color", strain_to_rgba(np.zeros(len(me.vertices)), 1.0))
    me.update()


def bake_cache(obj, cfg):
    scene = bpy.context.scene
    scene.frame_set(1)
    t0 = time.perf_counter()
    with bpy.context.temp_override(scene=scene, object=obj, active_object=obj):
        bpy.ops.ptcache.bake_all(bake=True)
    if not obj.modifiers["Cloth"].point_cache.is_baked:
        raise RuntimeError("cloth cache bake failed - strain would be "
                           "measured on a re-simulation")
    log.info("cloth cache baked in %.1fs", time.perf_counter() - t0)


# --------------------------------------------------------------------------
# Measure: read the baked cache once per frame
# --------------------------------------------------------------------------

def measure(obj, cfg, topo):
    """Step through the baked cache; per frame fetch the evaluated positions
    ONCE and derive both log statistics and tensile strain from them.

    Returns an (n_frames, n_verts) float32 strain array for frames
    stress_start_frame..frames, or None when coloring is off.
    """
    scene = bpy.context.scene
    n = len(obj.data.vertices)
    start = cfg.stress_start_frame
    strains = (np.empty((cfg.frames - start + 1, n), dtype=np.float32)
               if cfg.stress else None)
    log_frames = {f for f in LOG_FRAMES if f <= cfg.frames} | {cfg.frames}

    for f in range(1, cfg.frames + 1):
        scene.frame_set(f)
        if f not in log_frames and (strains is None or f < start):
            continue
        ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        co = get_co(ev.data)
        if f in log_frames:
            log.info("frame %3d: z %7.2f .. %7.2f | volume %9.1f", f,
                     co[:, 2].min(), co[:, 2].max(),
                     signed_volume(co, topo.tris))
        if strains is not None and f >= start:
            strains[f - start] = compute_strain(co, topo,
                                                cfg.smooth_iterations)
    return strains


# --------------------------------------------------------------------------
# Present: material, colors, scrub handler
# --------------------------------------------------------------------------

def add_stress_material(obj, setup_viewport=True):
    # New materials already ship with a node tree (use_nodes is deprecated).
    mat = bpy.data.materials.new("StressMaterial")
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = ATTR_NAME
    attr.attribute_type = 'GEOMETRY'
    nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    mat.diffuse_color = (0.0, 0.75, 0.0, 1.0)   # solid-shading fallback
    obj.data.materials.clear()
    obj.data.materials.append(mat)

    if setup_viewport and not bpy.app.background:
        for screen in bpy.data.screens:
            for area in screen.areas:
                if area.type == 'VIEW_3D':
                    for space in area.spaces:
                        if space.type == 'VIEW_3D':
                            space.shading.type = 'MATERIAL'
                            space.shading.use_scene_world = False
                            space.shading.use_scene_lights = False


# Module-level color state (instead of a per-run closure): one handler serves
# every run, and re-running the script cannot leave stale handlers behind.
# Per frame only float32 strain is stored; RGBA is computed on demand.
_COLOR_DATA = {}   # object name -> dict(strains, start, scale, green, last)


def apply_colors(obj, rgba):
    obj.data.color_attributes[ATTR_NAME].data.foreach_set("color", rgba)


def _rgba_for_frame(d, f):
    k = f - d["start"]
    if k < 0 or len(d["strains"]) == 0:
        return d["green"]                     # drop phase: neutral
    return strain_to_rgba(d["strains"][min(k, len(d["strains"]) - 1)],
                          d["scale"])


@bpy.app.handlers.persistent
def _stress_frame_handler(scene):
    for name, d in list(_COLOR_DATA.items()):
        obj = bpy.data.objects.get(name)
        if obj is None or ATTR_NAME not in obj.data.color_attributes:
            _COLOR_DATA.pop(name, None)
            continue
        f = scene.frame_current
        if d["last"] == f:
            continue    # skip the write: it tags the mesh for re-evaluation
        apply_colors(obj, _rgba_for_frame(d, f))
        d["last"] = f


def _register_handler():
    for h in list(bpy.app.handlers.frame_change_post):
        if getattr(h, "__name__", "") == "_stress_frame_handler":
            bpy.app.handlers.frame_change_post.remove(h)
    bpy.app.handlers.frame_change_post.append(_stress_frame_handler)


def pick_scale(strains, cfg):
    """Auto: p95 of the NON-ZERO values over all frames (untouched regions
    must not drag the percentile to ~0). Fixed: cfg.stress_scale."""
    if not cfg.stress_auto:
        return cfg.stress_scale
    pos = strains[strains > 0]
    return max(float(np.percentile(pos, 95)), 1e-9) if pos.size else 1e-9


def present(obj, cfg, strains):
    """A - material, per-frame colors, scrub handler (cache is baked, so the
    color writes cannot invalidate it)."""
    if strains is None:
        return
    add_stress_material(obj, cfg.setup_viewport)
    scale = pick_scale(strains, cfg)
    log.info("color scale: %.4f (strain at full red)", scale)
    _COLOR_DATA[obj.name] = {
        "strains": strains, "start": cfg.stress_start_frame, "scale": scale,
        "green": strain_to_rgba(np.zeros(strains.shape[1]), 1.0), "last": None}
    _register_handler()
    bpy.context.scene.frame_set(1)
    _stress_frame_handler(bpy.context.scene)   # also covers background runs


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------

def run(cfg):
    """Full pipeline: ingest -> place -> bake -> measure -> present.
    Returns the chamber object.

    For an existing mesh instead of an STL, skip ingest() and call:
        chamber.prepare_chamber(obj, cfg)   # closed surface
        chamber.run_from_object(obj, cfg)
    """
    cfg.validate()
    remove_previous()
    return run_from_object(ingest(cfg), cfg)


def run_from_object(obj, cfg):
    place_in_scene(obj, cfg)
    me = obj.data
    topo = Topology.from_arrays(get_co(me), get_edges(me), get_tris(me))
    if cfg.stress:
        ensure_stress_attribute(obj)
    bake_cache(obj, cfg)
    strains = measure(obj, cfg, topo)
    present(obj, cfg, strains)
    return obj


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(parse_args(argv))


if __name__ == "__main__":
    main()
