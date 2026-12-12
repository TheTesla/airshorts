"""Inflate an imported STL as a cloth pressure chamber (Blender 5.x library).

Library layout -- import what you need, or run as a script:

    import airshorts_frei_auf_tisch_lite_2_stl as chamber
    cfg = chamber.Config(stl="part.stl", frames=120)
    chamber.run(cfg)

Pipeline:
    load STL -> (optional) remesh to target triangle count -> build inner
    shell (Solidify) -> cloth setup -> simulate (gravity + pressure ramp)
    -> per-frame tensile strain -> color attribute (green/yellow/red)
    -> bake point cache so playback is instant.

Cloth cache notes (Blender 5.3 behavior, measured):
    - Writing to the base mesh (even just foreach_set on a color attribute)
      invalidates a NON-baked cloth cache; Blender then re-simulates on the
      next frame_set and produces a slightly different (path-dependent)
      result.
    - A BAKED cache survives color writes: volume diff 0.0000%, scrubbing
      fast. Therefore the pipeline bakes the cache FIRST, then computes and
      writes colors freely.
    - Strain is measured tension-only (compression clamped to 0): cloth
      wrinkles are compression and would only add color noise.
"""

import argparse
import logging
import os
import sys
from dataclasses import dataclass

import bmesh
import bpy
import numpy as np
from mathutils import Matrix

log = logging.getLogger("airshorts")


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

@dataclass
class Config:
    """All tunables in one place; every field maps to a CLI flag (see
    parse_args). Units are whatever the STL uses (the sim is unitless)."""
    stl: str = ""                 # path to STL ("" = first .stl near this script)
    frames: int = 120
    ramp_frames: int = 60         # pressure rises linearly up to this frame
    pressure: float = 1.0         # stable range ~0.05..1.0 (5.0 explodes)
    wall: float = 1.0             # inner shell thickness (Solidify offset).
                                  # NOTE: STL carries no wall info; set this to
                                  # match the wall thickness of the source CAD.
    max_edge: float = 5.0         # refinement threshold (smaller = slower)
    max_verts: int = 30000        # refinement cap (self-collision scales ~quadratic)
    remesh_target: int = 0        # 0 = off; >0 = target triangle count
    use_gravity: bool = True      # False = pressure only, no drop/table
    drop_height: float = 5.0
    table_size: float = 300.0
    tension: float = 80.0
    compression: float = 3.0
    shear: float = 40.0
    bending: float = 0.1
    collision_quality: int = 3    # collision iterations per step
    stress_scale: float = 0.15    # strain mapped to full red; 0 = coloring off
    stress_auto: bool = True      # calibrate scale to p95 of all frames
    stress_start_frame: int = 6   # skip the drop/impact phase
    smooth_iterations: int = 2    # strain neighbor smoothing passes

    def validate(self, parser=None):
        """Raise/argparse-error on invalid combinations."""
        def err(msg):
            if parser is not None:
                parser.error(msg)
            raise ValueError(msg)
        if self.ramp_frames > self.frames:
            err(f"--ramp ({self.ramp_frames}) must not exceed --frames ({self.frames})")
        if self.pressure < 0:
            err("--pressure must be >= 0")
        if self.remesh_target < 0:
            err("--remesh must be >= 0")
        if self.collision_quality < 1:
            err("--collision-quality must be >= 1")
        if self.stress_scale < 0:
            err("--stress-scale must be >= 0")
        if self.stress_start_frame < 1:
            err("--stress-start-frame must be >= 1")


def parse_args(argv=None):
    """Build a Config from CLI args (Blender passes everything after '--')."""
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser(
        description="Inflates an imported STL as a cloth pressure chamber.")
    p.add_argument("stl", nargs="?", default=None,
                   help="path to the STL (default: first .stl near this script)")
    p.add_argument("-f", "--frames", type=int, default=Config.frames)
    p.add_argument("-r", "--ramp", type=int, default=Config.ramp_frames)
    p.add_argument("-p", "--pressure", type=float, default=Config.pressure)
    p.add_argument("-w", "--wall", type=float, default=Config.wall,
                   help="inner shell thickness (match your CAD wall)")
    p.add_argument("-m", "--max-verts", type=int, default=Config.max_verts)
    p.add_argument("-q", "--collision-quality", type=int,
                   default=Config.collision_quality)
    p.add_argument("-s", "--stress-scale", type=float, default=Config.stress_scale,
                   help="strain mapped to full red; 0 = coloring off; "
                        "ignored with --stress-auto")
    p.add_argument("--stress-auto", dest="stress_auto", action="store_true",
                   default=Config.stress_auto,
                   help="auto-calibrate the color scale (p95 over all frames)")
    p.add_argument("--no-stress-auto", dest="stress_auto", action="store_false",
                   help="use the fixed scale from -s instead")
    p.add_argument("--stress-start-frame", type=int,
                   default=Config.stress_start_frame)
    p.add_argument("--remesh", type=int, default=Config.remesh_target,
                   help="0 = no remesh; N = remesh to ~N triangles")
    p.add_argument("--no-gravity", action="store_true",
                   help="pressure only, no drop/table")
    args = p.parse_args(argv)
    cfg = Config(
        stl=os.path.abspath(os.path.expanduser(args.stl)) if args.stl else "",
        frames=args.frames, ramp_frames=args.ramp, pressure=args.pressure,
        wall=args.wall, max_verts=args.max_verts,
        collision_quality=args.collision_quality, stress_scale=args.stress_scale,
        stress_auto=args.stress_auto, stress_start_frame=args.stress_start_frame,
        remesh_target=args.remesh, use_gravity=not args.no_gravity,
    )
    cfg.validate(p)
    return cfg


# --------------------------------------------------------------------------
# STL discovery
# --------------------------------------------------------------------------

def candidate_dirs():
    """Directories to search for an STL, in priority order.

    1. Real __file__ (CLI run with -P). A fake __file__ like "Text" is
       deliberately ignored - its dirname would point into the Blender
       install or "/".
    2. Saved .blend directory
    3. Directories of .py files loaded in the text editor (GUI runs)
    4. Directories from -P arguments
    5. cwd as a last resort
    """
    import sys
    dirs = []
    try:
        f = __file__
        if f and os.path.isfile(f):
            dirs.append(os.path.dirname(os.path.abspath(f)))
    except NameError:
        pass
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
    out = []
    for d in dirs:
        if d and d not in out:
            out.append(d)
    return out


def find_stl(stl_path, default=""):
    """Resolve the STL path: explicit argument -> configured default ->
    first .stl found in the candidate directories."""
    if stl_path:
        if not os.path.isfile(stl_path):
            raise FileNotFoundError("STL not found: " + stl_path)
        return stl_path
    if default:
        p = os.path.abspath(os.path.expanduser(default))
        if not os.path.isfile(p):
            raise FileNotFoundError("STL not found (Config.stl): " + p)
        return p
    searched = []
    for here in candidate_dirs():
        stls = sorted(f for f in os.listdir(here)
                      if f.lower().endswith(".stl") and not f.startswith("."))
        if stls:
            if len(stls) > 1:
                log.info("several .stl files in %s - using the first "
                         "(alphabetical): %s", here, stls[0])
            return os.path.join(here, stls[0])
        searched.append(here)
    raise RuntimeError("No .stl found. Searched: " + ", ".join(searched)
                       + " - pass an STL path or set Config.stl.")


# --------------------------------------------------------------------------
# Remesh (QuadriFlow with abort-bug workaround)
# --------------------------------------------------------------------------

QF_ABORT_MAX_TRIES = 6   # max iterations of the QuadriFlow/decimate approach


def _qf_aborted(obj, tris_before):
    """Detect the QuadriFlow abort bug: triangle count unchanged = aborted.
    (Blender 5.3 sometimes aborts instantly with a misleading 'must be
    manifold' warning even on watertight, consistently-normalized meshes.)"""
    return len(obj.data.polygons) == tris_before


def _decimate(obj, ratio):
    """Shrink the mesh by a Decimate modifier; return the new triangle count."""
    mod = obj.modifiers.new("PreDecimate", 'DECIMATE')
    mod.ratio = ratio
    with bpy.context.temp_override(object=obj, active_object=obj):
        bpy.ops.object.modifier_apply(modifier=mod.name)
    return len(obj.data.polygons)


def _quadriflow(obj, target_quads):
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.quadriflow_remesh(target_faces=target_quads,
                                     use_mesh_symmetry=False,
                                     use_preserve_sharp=True,
                                     use_preserve_boundary=True,
                                     mode='FACES')


def remesh_to_target(obj, target_tris, tris_original, vol_original):
    """QuadriFlow-remesh the outer shell to ~target_tris triangles.

    Semantics: QuadriFlow's target_faces counts QUADS; this parameter counts
    TRIANGLES (QuadriFlow receives target_tris // 2). Otherwise a remesh to
    20000 would inflate a 27k-triangle mesh to 40k.

    Robustness: QuadriFlow aborts instantly on some meshes (measured: a
    203k-triangle STL aborts, an 82k icosphere works - not a plain size
    limit). Strategy: try QuadriFlow first; on abort, decimate the input to
    the midpoint between source and target and retry, iterating (binary
    approach) until QuadriFlow accepts or the mesh is small enough for a
    decimate-only fallback. At most QF_ABORT_MAX_TRIES iterations.
    """
    if abs(tris_original - target_tris) <= target_tris * 0.15:
        log.info("remesh skipped: %d triangles, target %d (within 15%%)",
                 tris_original, target_tris)
        return True

    target_quads = max(4, target_tris // 2)
    log.info("remesh (QuadriFlow): target %d triangles = %d quads "
             "(original %d)", target_tris, target_quads, tris_original)

    src_tris = len(obj.data.polygons)
    lo = target_tris           # QuadriFlow always accepts meshes this small
    for attempt in range(1, QF_ABORT_MAX_TRIES + 1):
        tris_before = len(obj.data.polygons)
        _quadriflow(obj, target_quads)
        if not _qf_aborted(obj, tris_before):
            break
        mid = max(target_tris, (src_tris + lo) // 2)
        if mid >= tris_before:
            # Cannot decimate further: decimate straight to target as a
            # last resort (quality lower than QuadriFlow but usable).
            log.warning("attempt %d: QuadriFlow keeps aborting - "
                        "falling back to decimate-only to %d", attempt,
                        target_tris)
            _decimate(obj, target_tris / max(1, tris_before))
            break
        log.info("attempt %d: QuadriFlow aborted - decimating to %d "
                 "(midpoint of %d and %d)", attempt, mid, lo, src_tris)
        new_n = _decimate(obj, mid / max(1, tris_before))
        if new_n >= tris_before:
            log.warning("decimate no longer shrinks - giving up remesh")
            return False
        src_tris = new_n
    else:
        log.warning("QuadriFlow failed after %d approach iterations - "
                    "giving up remesh", QF_ABORT_MAX_TRIES)
        return False

    # QuadriFlow can leave micro-holes at sharp edges: close them, clean up,
    # recompute normals, then validate the result by volume loss.
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if not e.is_manifold])
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    vol_new = bm.calc_volume(signed=True)
    boundary = sum(1 for e in bm.edges if not e.is_manifold)
    n_new = len(bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    loss = 1.0 - vol_new / vol_original if vol_original > 0 else 0.0
    log.info("QuadriFlow: %d triangles, volume %.1f (original %.1f, "
             "loss %.2f%%), boundary=%d", n_new, vol_new, vol_original,
             loss * 100, boundary)
    # Tiny boundary leftovers (T-junctions at sharp edges) are harmless for
    # the cloth sim; the hard criterion is real volume loss.
    if loss > 0.05 or boundary > 2:
        log.warning("QuadriFlow result unusable (volume loss > 5%% or > 2 "
                    "boundary edges) - rejecting remesh")
        return False
    return True


# --------------------------------------------------------------------------
# Load + chamber build
# --------------------------------------------------------------------------

def _new_objects_from(before):
    return [o for o in bpy.data.objects if o not in before]


def _name_object(obj, name):
    obj.name = name
    obj.data.name = name


def load_stl(path, name, cfg):
    """Load an STL as the outer shell and remesh if configured.

    Returns (object, stats) where stats carries the pre-remesh triangle
    count and signed volume (used to validate the remesh).
    """
    before = set(bpy.data.objects)
    bpy.ops.wm.stl_import(filepath=path)
    obj = _new_objects_from(before)[0]
    _name_object(obj, name)

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    n0_v, n0_f = len(bm.verts), len(bm.faces)
    area0 = sum(f.calc_area() for f in bm.faces)
    edge_max0 = max((e.calc_length() for e in bm.edges), default=0.0)
    vol0 = bm.calc_volume(signed=True)
    bm.free()
    log.info("STL import: %s", path)
    log.info("  original: verts=%d triangles=%d area=%.1f longest_edge=%.3f",
             n0_v, n0_f, area0, edge_max0)

    if cfg.remesh_target > 0:
        if not remesh_to_target(obj, cfg.remesh_target, n0_f, vol0):
            # Rejected remesh: reload the pristine geometry.
            mesh_old = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if mesh_old.users == 0:
                bpy.data.meshes.remove(mesh_old)
            before = set(bpy.data.objects)
            bpy.ops.wm.stl_import(filepath=path)
            obj = _new_objects_from(before)[0]
            _name_object(obj, name)

    # Inner shell via Solidify (offset inward by cfg.wall).
    # use_even_offset=False: even offset rotates faces around shared edges
    # and pushes vertices far out at sharp convex edges (spikes!).
    mod = obj.modifiers.new("Solidify", 'SOLIDIFY')
    mod.thickness = cfg.wall
    mod.offset = -1.0          # negative = inward
    mod.use_even_offset = False
    with bpy.context.temp_override(object=obj, active_object=obj):
        bpy.ops.object.modifier_apply(modifier=mod.name)
    return obj, {"tris": n0_f, "volume": vol0}


def check_watertight(obj):
    """Return (boundary_edge_count, signed_volume) after normal fix-up."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    boundary = sum(1 for e in bm.edges if not e.is_manifold)
    volume = bm.calc_volume(signed=True)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return boundary, volume


def prepare_chamber(obj, cfg):
    """Weld duplicates, fix normals, triangulate, refine long edges."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    n0 = len(bm.verts)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
    log.info("removed %d duplicate vertices before refinement", n0 - len(bm.verts))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])

    for _ in range(8):
        long_edges = [e for e in bm.edges if e.calc_length() > cfg.max_edge]
        if not long_edges or len(bm.verts) > cfg.max_verts:
            break
        bmesh.ops.subdivide_edges(bm, edges=long_edges, cuts=1, use_grid_fill=True)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)

    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    log.info("verts after prepare_chamber: %d", len(obj.data.vertices))


# --------------------------------------------------------------------------
# Strain measurement (NumPy pipeline)
# --------------------------------------------------------------------------

def stress_init(obj):
    """Capture rest lengths and vertex degrees as NumPy arrays.

    Must run after refinement and before the simulation: topology no longer
    changes afterwards, only positions (cloth). Also creates the 'Stress'
    color attribute (all green - identical to the color scale at strain 0).
    Returns a state dict usable by smoothed_strain().
    """
    me = obj.data
    ed = np.empty(len(me.edges) * 2, dtype=np.int32)
    me.edges.foreach_get("vertices", ed)
    ed = ed.reshape(-1, 2)
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    rest = np.linalg.norm(co[ed[:, 0]] - co[ed[:, 1]], axis=1)
    deg = np.bincount(ed.ravel(), minlength=len(me.vertices)).clip(1)
    src = np.concatenate([ed[:, 0], ed[:, 1]])
    dst = np.concatenate([ed[:, 1], ed[:, 0]])
    cnt = np.bincount(src, minlength=len(me.vertices))
    if "Stress" not in me.color_attributes:
        me.color_attributes.new("Stress", 'FLOAT_COLOR', 'POINT')
    green = strain_to_rgba(np.zeros(len(me.vertices)), 1.0)
    me.color_attributes["Stress"].data.foreach_set("color", green)
    me.update()
    return {"ed": ed, "rest": rest, "deg": deg,
            "src": src, "dst": dst, "cnt": cnt}


def smoothed_strain(obj, state, iterations=2):
    """Tensile strain max(0, l - l0)/l0 per vertex, neighbor-smoothed.

    Tension only: cloth wrinkles are compression and would only add noise.
    Smoothing is a plain neighborhood mean per pass (bincount-based, C speed).
    Note: smoothing and mesh resolution both affect peak heights - the color
    scale is not transferable between different max_verts/remesh settings.
    """
    ed, rest, deg = state["ed"], state["rest"], state["deg"]
    src, dst, cnt = state["src"], state["dst"], state["cnt"]
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    n = len(ev.data.vertices)
    co = np.empty(n * 3)
    ev.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    length = np.linalg.norm(co[ed[:, 0]] - co[ed[:, 1]], axis=1)
    strain = np.maximum(0.0, length - rest) / rest
    v = (np.bincount(ed[:, 0], weights=strain, minlength=n)
         + np.bincount(ed[:, 1], weights=strain, minlength=n)) / deg
    for _ in range(max(0, iterations)):
        v = (v + np.bincount(src, weights=v[dst], minlength=n) / cnt) / 2.0
    return v


def strain_to_rgba(v, scale):
    """Map strain values to RGBA (green -> yellow -> red), linear scale."""
    t = np.clip(v / scale, 0, 1)
    r = np.minimum(1.0, 2 * t)
    g = np.minimum(1.0, 2 * (1 - t))
    rgba = np.stack([r, g, np.zeros_like(t), np.ones_like(t)], axis=1)
    return rgba.ravel().astype(np.float32)


def write_colors(obj, rgba):
    """Write an RGBA array into the base mesh's 'Stress' attribute."""
    obj.data.color_attributes["Stress"].data.foreach_set("color", rgba)


def green_rgba(n_verts):
    rgba = np.zeros(n_verts * 4, dtype=np.float32)
    rgba[1::4] = 1.0
    rgba[3::4] = 1.0
    return rgba


def add_stress_material(obj):
    """Material displaying the 'Stress' color attribute + viewport setup.

    The attribute lives in the base mesh: visible in material preview/render
    via the attribute node; in solid shading additionally via viewport
    option Color Type = 'Stress'. All 3D views are switched to material
    preview so it shows up immediately.
    """
    # New materials ship with a node tree (incl. Principled BSDF) by default;
    # setting Material.use_nodes is deprecated (removed in Blender 6.0).
    mat = bpy.data.materials.new("StressMaterial")
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None:
        bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "Stress"
    attr.attribute_type = 'GEOMETRY'
    nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    mat.diffuse_color = (0.0, 0.75, 0.0, 1.0)   # solid-shading fallback

    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type != 'VIEW_3D':
                continue
            for space in area.spaces:
                if space.type == 'VIEW_3D':
                    space.shading.type = 'MATERIAL'
                    space.shading.use_scene_world = False
                    space.shading.use_scene_lights = False
    log.info("StressMaterial attached; 3D views set to material preview")


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------

def create_table(z, size):
    bpy.ops.mesh.primitive_plane_add(size=size, location=(0.0, 0.0, z))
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
    """(min_z, max_z, signed volume) of the evaluated mesh."""
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    zs = [v.co.z for v in ev.data.vertices]
    bm = bmesh.new()
    bm.from_mesh(ev.data)
    vol = bm.calc_volume(signed=True)
    bm.free()
    return min(zs), max(zs), vol


def setup_cloth(obj, cfg):
    """Attach and configure the Cloth modifier (pressure ramp via keyframes)."""
    cloth = obj.modifiers.new("Cloth", 'CLOTH')
    s = cloth.settings
    s.quality = 5
    s.mass = 0.3
    s.air_damping = 2.0
    s.tension_stiffness = cfg.tension
    s.compression_stiffness = cfg.compression
    s.shear_stiffness = cfg.shear
    s.bending_stiffness = cfg.bending
    s.tension_damping = 50.0             # less ringing
    s.compression_damping = 50.0
    s.shear_damping = 50.0
    s.bending_damping = 1.0
    s.effector_weights.gravity = 1.0 if cfg.use_gravity else 0.0

    c = cloth.collision_settings
    c.use_collision = cfg.use_gravity    # no table -> no collision needed
    c.distance_min = 0.3
    c.collision_quality = cfg.collision_quality
    c.use_self_collision = True          # shell layers must not interpenetrate
    c.self_distance_min = 0.1
    c.self_friction = 5.0
    c.self_impulse_clamp = 0.0

    s.use_pressure = True
    s.use_pressure_volume = False

    # Pressure ramp via keyframes.
    path = 'modifiers["Cloth"].settings.uniform_pressure_force'
    s.uniform_pressure_force = 0.0
    obj.keyframe_insert(path, frame=1)
    s.uniform_pressure_force = cfg.pressure
    obj.keyframe_insert(path, frame=cfg.ramp_frames)

    cloth.point_cache.frame_start = 1
    cloth.point_cache.frame_end = cfg.frames
    return cloth


def install_color_handler(obj, cfg, baked):
    """Register the frame-change handler that restores baked colors when
    scrubbing. Colors come from `baked` (frame -> rgba), so the handler only
    writes the base-mesh attribute and never touches the depsgraph.

    A baked cache survives these writes (measured: volume diff 0.0000%).
    Handlers from earlier script runs are removed to avoid ReferenceErrors
    on objects that no longer exist.

    Performance note (measured on Blender 5.3, 18.9k verts): writing the
    color attribute on every frame change roughly halves playback speed
    (the write tags the mesh for depsgraph re-evaluation). To keep playback
    fast, the write is skipped when the baked colors for the current frame
    are already in the attribute (track the last written frame on the
    object). Clear `obj["stress_last_frame"]` to force a rewrite.
    """

    @bpy.app.handlers.persistent
    def stress_frame_handler(scene):
        try:
            o = bpy.data.objects.get(obj.name, None)
        except ReferenceError:
            o = None
        if o is None or o.name not in bpy.data.objects:
            try:
                bpy.app.handlers.frame_change_post.remove(
                    stress_frame_handler)
            except ValueError:
                pass
            return
        if cfg.stress_scale <= 0:
            return
        try:
            ca = o.data.color_attributes.get("Stress")
        except ReferenceError:
            return
        if ca is None:
            return
        f = scene.frame_current
        try:
            if int(o.get("stress_last_frame", -1)) == f:
                return   # colors for this frame already written
        except (ReferenceError, TypeError):
            pass
        rgba = baked.get(f)
        if rgba is None:
            rgba = baked.get(0)   # frame 0 = neutral green (drop phase)
        if rgba is None:
            return
        ca.data.foreach_set("color", rgba)
        try:
            o["stress_last_frame"] = f
        except ReferenceError:
            pass

    for h in list(bpy.app.handlers.frame_change_post):
        if getattr(h, "__name__", "") == "stress_frame_handler" \
                and h is not stress_frame_handler:
            bpy.app.handlers.frame_change_post.remove(h)
    if stress_frame_handler not in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.append(stress_frame_handler)
    return stress_frame_handler


def simulate(obj, cfg, state):
    """Run the cloth simulation frame by frame; return {frame: strain} for
    frames >= cfg.stress_start_frame ({} if coloring is disabled)."""
    scene = bpy.context.scene
    scene.use_gravity = True
    scene.gravity = (0.0, 0.0, -9.81)
    scene.frame_start, scene.frame_end = 1, cfg.frames

    strains = {}
    for f in range(1, cfg.frames + 1):
        scene.frame_set(f)
        if f in (1, 5, 15, 30, 60, 90, cfg.frames):
            zmin, zmax, vol = evaluated_stats(obj)
            log.info("frame %3d: z %7.2f .. %7.2f | volume %9.1f",
                     f, zmin, zmax, vol)
        if state is not None and f >= cfg.stress_start_frame:
            strains[f] = smoothed_strain(obj, state, cfg.smooth_iterations)
    return strains


def colorize_and_bake(obj, cfg, strains):
    """Compute the color scale, write per-frame colors into `baked`, write
    the last frame into the base mesh, then bake the point cache.

    Order matters (measured on Blender 5.3): the cache must be baked BEFORE
    the final color write; a baked cache survives color writes (volume diff
    0.0000%), while a free cache is invalidated by them.
    """
    scene = bpy.context.scene
    baked = {0: green_rgba(len(obj.data.vertices))}
    for f in range(1, min(cfg.stress_start_frame, cfg.frames + 1)):
        baked[f] = baked[0]

    if strains:
        all_v = np.concatenate(list(strains.values()))
        if cfg.stress_auto:
            scale = max(float(np.percentile(all_v, 95)), 1e-9)
        else:
            scale = max(cfg.stress_scale, 1e-9)
        last = max(strains)
        for f, v in strains.items():
            baked[f] = strain_to_rgba(v, scale)
        log.info("color scale: %.4f (strain at full red)", scale)
    else:
        last = 0

    try:
        bpy.ops.ptcache.bake_all()
        pc = obj.modifiers["Cloth"].point_cache
        log.info("cloth cache baked: is_baked=%s", pc.is_baked)
    except Exception as ex:  # pragma: no cover - Blender-internal
        log.warning("ptcache.bake_all failed (%s) - playback will "
                    "re-simulate and colors may drift", ex)

    ca = obj.data.color_attributes.get("Stress")
    if ca is not None:
        write_colors(obj, baked[last])
    scene.frame_set(1)
    return baked


# --------------------------------------------------------------------------
# Pipeline (EVA-style stages)
# --------------------------------------------------------------------------

def ingest(cfg):
    """E - Eingabe: resolve the STL, load it, build the chamber.

    Returns (obj, stl_path). Raises if no STL is found.
    """
    stl_path = find_stl(cfg.stl, cfg.stl)
    obj, _stats = load_stl(stl_path, "Solid", cfg)
    boundary, vol0 = check_watertight(obj)
    log.info("start: boundary=%d volume=%.1f | STL: %s", boundary, vol0,
             stl_path)
    if boundary:
        log.warning("mesh is not watertight (boundary edges=%d) - Solidify "
                    "and pressure will misbehave", boundary)
    prepare_chamber(obj, cfg)
    return obj, stl_path


def place_in_scene(obj, cfg):
    """V - scene setup: attach cloth, lift the object (drop height) and add
    the collision table when gravity is on.

    Cloth must be attached here (not later): the modifier snapshots the mesh
    state at attachment, and the strain reference lengths are captured from
    the mesh as it enters the simulation.
    """
    setup_cloth(obj, cfg)
    if cfg.use_gravity:
        obj.data.transform(Matrix.Translation((0.0, 0.0, cfg.drop_height)))
        obj.data.update()
        min_z = min(v.co.z for v in obj.data.vertices) - cfg.drop_height
        create_table(min_z, cfg.table_size)


def measure(obj, cfg):
    """V - Verarbeitung (simulation): run the cloth sim and collect per-frame
    tensile strain. Returns (strains, state); state is None when coloring
    is disabled."""
    state = stress_init(obj) if cfg.stress_scale > 0 else None
    strains = simulate(obj, cfg, state)
    return strains, state


def present(obj, cfg, strains, state):
    """A - Ausgabe: color attribute, material, cache bake, scrub handler."""
    if state is not None:
        add_stress_material(obj)
    baked = colorize_and_bake(obj, cfg, strains)
    if state is not None:
        install_color_handler(obj, cfg, baked)
    bpy.context.scene.frame_set(1)
    return baked


def run(cfg):
    """Full pipeline (EVA): ingest -> place -> measure -> present.

    `cfg` is a Config instance; for programmatic use a plain dict with the
    same keys also works (see config_from_dict). Returns the chamber object.

    For an existing Blender mesh instead of an STL file, skip `ingest()` and
    call the stages directly:

        obj = <your mesh object>            # closed, triangulated surface
        cfg = chamber.config_from_dict({"frames": 120})
        chamber.prepare_chamber(obj, cfg)
        chamber.place_in_scene(obj, cfg)
        strains, state = chamber.measure(obj, cfg)
        chamber.present(obj, cfg, strains, state)
    """
    obj, _stl = ingest(cfg)
    place_in_scene(obj, cfg)
    strains, state = measure(obj, cfg)
    present(obj, cfg, strains, state)
    return obj


def config_from_dict(d):
    """Build a Config from a plain dict (unknown keys raise TypeError via
    the dataclass). Useful for programmatic use without argparse."""
    return Config(**d)


def main(argv=None):
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(message)s")
    cfg = parse_args(argv)
    run(cfg)


if __name__ == "__main__":
    main()
