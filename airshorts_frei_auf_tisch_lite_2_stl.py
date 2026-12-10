import argparse
import bpy
import bmesh
import os
import sys
import numpy as np
from mathutils import Matrix, Vector

# --- Parameter (defaults, overridable via command line) -----------------
STL_PATH = ""           # Pfad zur STL-Datei (leer = erste .stl im Skript-Verzeichnis)
WALL = 1.0              # Wandstaerke der Innenschale (Solidify-Offset)
MAX_EDGE = 5.0          # kleiner = feiner, aber deutlich langsamer
REMESH_TARGET = 0       # 0 = kein Remesh; >0 = Ziel-Dreieckszahl (Voxel-Remesh)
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
MAX_VERTS = 30000       # Abbruchgrenze der Verfeinerung (Selbstkollision skaliert quadratisch!)
COLLISION_QUALITY = 3   # Kollisions-Iterationen pro Schritt: hoeher = stabiler, linear teurer
STRESS_SCALE = 0.15     # Zug-Dehnung (strain), die dem Rot-Ende der Farbskala entspricht;
                        # 0 = Faerbung aus. Tipp: nach einem Blick auf die Console-
                        # Ausgabe "strain max" kalibrieren (Rot-Ende ~ max strain).
STRESS_START_FRAME = 6  # Strain-Messung beginnt hier: davor faellt das Objekt auf
                        # den Tisch (Impact-Spitzen bis 400% wuerden die Skala
                        # einfrieren). Nach der Auftreffphase starten.


# --- Kommandozeile --------------------------------------------------------
# Aufruf: blender -b --factory-startup -P airshorts_frei_auf_tisch_lite_2_stl.py -- \
#             [-o airshorts.stl] [-f 120] [-r 60] [-p 1.0] [-w 1.0] [--no-gravity]
# Blender reicht alles nach '--' an das Skript durch.
def parse_args():
    global FRAMES, RAMP_FRAMES, PRESSURE, WALL, MAX_VERTS, USE_GRAVITY, REMESH_TARGET
    global COLLISION_QUALITY, STRESS_SCALE, STRESS_START_FRAME
    p = argparse.ArgumentParser(
        description="Inflates an imported STL as a cloth pressure chamber.")
    p.add_argument("stl", nargs="?", default=None,
                   help="Pfad zur STL-Datei (default: erste .stl im Skript-Verzeichnis)")
    p.add_argument("-f", "--frames", type=int, default=FRAMES,
                   help="Anzahl Simulationsframes (default: %(default)s)")
    p.add_argument("-r", "--ramp", type=int, default=RAMP_FRAMES,
                   help="Frame, bis zu dem der Druck linear ansteigt (default: %(default)s)")
    p.add_argument("-p", "--pressure", type=float, default=PRESSURE,
                   help="Zieldruck uniform_pressure_force (default: %(default)s)")
    p.add_argument("-w", "--wall", type=float, default=WALL,
                   help="Wandstaerke des Solidify-Offsets (default: %(default)s)")
    p.add_argument("-m", "--max-verts", type=int, default=MAX_VERTS,
                   help="Abbruchgrenze der Verfeinerung (default: %(default)s)")
    p.add_argument("-q", "--collision-quality", type=int, default=COLLISION_QUALITY,
                   help="Kollisions-Iterationen pro Schritt (default: %(default)s); "
                        "kleiner = schneller")
    p.add_argument("-s", "--stress-scale", type=float, default=STRESS_SCALE,
                   help="Zug-Dehnung (strain), die dem Rot-Ende der Farb-"
                        "skala entspricht; 0 = Faerbung aus (default: %(default)s)")
    p.add_argument("--stress-start-frame", type=int, default=STRESS_START_FRAME,
                   help="Frame, ab dem der Strain gemessen wird (default: "
                        "%(default)s); davor wird neutral gruen angezeigt")
    p.add_argument("--remesh", type=int, default=REMESH_TARGET, dest="remesh",
                   help="0 = kein Remesh; N = auf ca. N Dreiecke remeshen "
                        "(default: %(default)s)")
    p.add_argument("--no-gravity", action="store_true",
                   help="nur Druck, ohne Fall und Tisch-Effekt")
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])

    # Globale Parameter aus den Argumenten uebernehmen
    FRAMES = a.frames
    RAMP_FRAMES = a.ramp
    PRESSURE = a.pressure
    WALL = a.wall
    MAX_VERTS = a.max_verts
    USE_GRAVITY = not a.no_gravity
    REMESH_TARGET = a.remesh
    COLLISION_QUALITY = a.collision_quality
    STRESS_SCALE = a.stress_scale
    STRESS_START_FRAME = a.stress_start_frame
    if RAMP_FRAMES > FRAMES:
        p.error(f"--ramp ({RAMP_FRAMES}) darf nicht groesser als --frames ({FRAMES}) sein")
    if PRESSURE < 0:
        p.error("--pressure muss >= 0 sein")
    if REMESH_TARGET < 0:
        p.error("--remesh muss >= 0 sein")
    if COLLISION_QUALITY < 1:
        p.error("--collision-quality muss >= 1 sein")
    if STRESS_SCALE < 0:
        p.error("--stress-scale muss >= 0 sein")
    if STRESS_START_FRAME < 1:
        p.error("--stress-start-frame muss >= 1 sein")
    return os.path.abspath(os.path.expanduser(a.stl)) if a.stl else ""


# --- STL einlesen --------------------------------------------------------
def candidate_dirs():
    """Kandidaten-Verzeichnisse in Prioritaet.

    1. Echtes __file__ (CLI-Run mit -P)
    2. Text-Datablocks aus dem Blender-Texteditor (GUI-Run): deren filepath
       ist der Pfad der geladenen Datei. Ein Fake-__file__ wie "Text" wird
       bewusst IGNORIERT - dirname davon wuerde ins Blender-App-Verzeichnis
       oder nach "/" zeigen.
    3. Gespeicherte .blend
    4. -P script.py aus der Kommandozeile
    5. cwd (letzte Zuflucht)
    """
    dirs = []
    try:
        f = __file__
        if f and os.path.isfile(f):
            dirs.append(os.path.dirname(os.path.abspath(f)))
    except NameError:
        pass
    for t in bpy.data.texts:                   # GUI-Texteditor-Quellen
        if t.filepath:
            fp = bpy.path.abspath(t.filepath)
            if os.path.isfile(fp):
                dirs.append(os.path.dirname(fp))
    if bpy.data.filepath:                      # gespeicherte .blend
        dirs.append(os.path.dirname(os.path.abspath(bpy.data.filepath)))
    for t in bpy.data.texts:                   # Texteditor: geladene .py-Dateien
        if t.filepath:
            fp = bpy.path.abspath(t.filepath)  # "//..." relativ zur .blend aufloesen
            if os.path.isfile(fp) and fp.lower().endswith(".py"):
                dirs.append(os.path.dirname(fp))
    for a in sys.argv:                         # -P script.py aus der Kommandozeile
        if a.lower().endswith(".py") and os.path.isfile(a):
            dirs.append(os.path.dirname(os.path.abspath(a)))
    dirs.append(os.getcwd())                   # letzte Zuflucht
    out = []
    for d in dirs:
        if d and d not in out:
            out.append(d)
    return out


def find_stl(stl_path):
    """Aufloesung: Argument -> STL_PATH-Konstante -> erstes Kandidatenverz. mit .stl."""
    if stl_path:
        if not os.path.isfile(stl_path):
            raise FileNotFoundError("STL nicht gefunden: " + stl_path)
        return stl_path
    if STL_PATH:
        return os.path.abspath(os.path.expanduser(STL_PATH))
    searched = []
    for here in candidate_dirs():
        stls = sorted(f for f in os.listdir(here)
                      if f.lower().endswith(".stl") and not f.startswith("."))
        if stls:
            if len(stls) > 1:
                print("HINWEIS: mehrere .stl in", here,
                      "- nehme die erste (alphabetisch):", stls[0], flush=True)
            return os.path.join(here, stls[0])
        searched.append(here)
    raise RuntimeError("Keine .stl-Datei gefunden. Gesucht in: " + ", ".join(searched)
                       + " - STL-Pfad als Argument uebergeben oder STL_PATH setzen.")


def remesh_to_target(obj, target_tris, tris_original, vol_original):
    """QuadriFlow-Remesh der AUSSENKONTUR auf ca. target_tris DREIECKE.

    QuadriFlow statt Voxel: feature-erhaltend (scharfe Kanten bleiben scharf,
    duenne Strukturen bleiben intakt). Gemessen an Stefans STL: Volumenverlust
    0.2% gegenueber 49-97% beim Voxel-Remesh.

    WICHTIG (Semantik): QuadriFlows target_faces zaehlt QUADS; die STL-Stats
    und dieser Parameter zaehlen DREIECKE. QuadriFlow bekommt deshalb
    target_tris // 2 als Ziel. Sonst 'verkleinert' ein --remesh 20000 das
    27334-Dreiecke-Original auf 40000 Dreiecke (Aufblähen statt Verkleinern).
    """
    # Original schon nahe am Ziel? Dann ist gar kein Remesh noetig.
    if abs(tris_original - target_tris) <= target_tris * 0.15:
        print(f"Remesh uebersprungen: Original hat {tris_original} Dreiecke, "
              f"Ziel {target_tris} (innerhalb 15%)", flush=True)
        return True

    target_quads = max(4, target_tris // 2)
    print(f"  Remesh (QuadriFlow): Ziel {target_tris} Dreiecke "
          f"= {target_quads} Quads (urspruenglich {tris_original} Dreiecke)",
          flush=True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.quadriflow_remesh(target_faces=target_quads,
                                     use_mesh_symmetry=False,
                                     use_preserve_sharp=True,
                                     use_preserve_boundary=True,
                                     mode='FACES')

    # QuadriFlow kann an scharfen Kanten mikro-offene Kanten hinterlassen:
    # dicht machen + Normalen orden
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
    print(f"QuadriFlow: {n_new} Dreiecke, Volumen {vol_new:.1f} "
          f"(Original {vol_original:.1f}, Verlust {loss * 100:.2f}%), "
          f"boundary={boundary}", flush=True)
    # Kleine Boundary-Restmengen (T-Junctions an scharfen Kanten) sind fuer die
    # Cloth-Sim harmlos, solange sie wenige sind; haerte-Voraussetzung bleibt
    # der Volumen-Check (echter Geometrieverlust).
    if loss > 0.05 or boundary > 2:
        print("WARNUNG: QuadriFlow-Ergebnis unbrauchbar (Volumenverlust > 5% "
              "oder > 2 boundary edges) - Fallback auf Original-Geometrie "
              "(Subdivide-Pfad).", flush=True)
        return False
    return True


def import_stl(path, name):
    """STL als Aussenkontur laden, Innenschale per Solidify anhaengen."""
    before = set(bpy.data.objects)
    bpy.ops.wm.stl_import(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    obj = new[0]
    obj.name = name
    obj.data.name = name

    # Import-Statistik (vor allem Eingreifen)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    n0_v, n0_f = len(bm.verts), len(bm.faces)
    area0 = sum(f.calc_area() for f in bm.faces)
    edge_max0 = max((e.calc_length() for e in bm.edges), default=0.0)
    vol0 = bm.calc_volume(signed=True)
    bm.free()
    print(f"STL-Import: {path}", flush=True)
    print(f"  urspruenglich: verts={n0_v} dreiecke={n0_f} "
          f"flaeche={area0:.1f} laengste_kante={edge_max0:.3f}", flush=True)

    remesh_ok = True
    if REMESH_TARGET > 0:
        remesh_ok = remesh_to_target(obj, REMESH_TARGET, n0_f, vol0)
        if not remesh_ok:
            # Remesh verworfen: Original-Geometrie neu laden
            mesh_old = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if mesh_old.users == 0:
                bpy.data.meshes.remove(mesh_old)
            before = set(bpy.data.objects)
            bpy.ops.wm.stl_import(filepath=path)
            obj = [o for o in bpy.data.objects if o not in before][0]
            obj.name = name
            obj.data.name = name

    # Innenschale per Solidify (Offset um WALL nach innen).
    # use_even_offset=False: Even-Offset rotiert Faces um gemeinsame Kanten und
    # schiebt Vertices an scharfen Konvexkanten weit heraus (Spitzen!).
    mod = obj.modifiers.new("Solidify", 'SOLIDIFY')
    mod.thickness = WALL
    mod.offset = -1.0          # negativ = nach innen
    mod.use_even_offset = False
    with bpy.context.temp_override(object=obj, active_object=obj):
        bpy.ops.object.modifier_apply(modifier=mod.name)
    return obj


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
        if not long_edges or len(bm.verts) > MAX_VERTS:
            break
        bmesh.ops.subdivide_edges(bm, edges=long_edges, cuts=1, use_grid_fill=True)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)

    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    print("verts nach prepare_chamber:", len(obj.data.vertices))


def freeze_rest_lengths(obj):
    """Ruhe-Kantenlaengen als Edge-Float-Attribut 'rest_length' einfrieren.

    Muss NACH der Verfeinerung und VOR der Simulation laufen: die Topologie
    aendert sich danach nicht mehr, nur die Positionen (Cloth). Das Attribut
    ueberlebt den Cloth-Modifier und ist die Referenz fuer die Zug-Dehnung.
    """
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    layer = bm.edges.layers.float.new("rest_length")
    for e in bm.edges:
        e[layer] = e.calc_length()
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    print("rest_length eingefroren:", len(obj.data.edges), "Kanten", flush=True)


def stress_init(obj):
    """Ruhelaengen + Vertex-Grad als NumPy-Arrays erfassen (nach Verfeinerung).

    Claude-Ansatz: foreach_get/get auf Mesh-Ebene ist C-schnell und das
    Farb-Attribut landet im BASE-Mesh -> im Solid-Shading ueber
    Viewport-Overlay 'Attribut' sichtbar (GN-Attribute erscheinen nur in
    Material-Preview/Rendered).
    """
    import numpy as np
    me = obj.data
    ed = np.array([e.vertices[:] for e in me.edges])
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    rest = np.linalg.norm(co[ed[:, 0]] - co[ed[:, 1]], axis=1)
    deg = np.bincount(ed.ravel(), minlength=len(me.vertices)).clip(1)
    if "Stress" not in me.color_attributes:
        me.color_attributes.new("Stress", 'FLOAT_COLOR', 'POINT')
    # Startfarbe: alles gruen
    n = len(me.vertices)
    rgba = np.zeros((n, 4))
    rgba[:, 1] = 0.75
    rgba[:, 3] = 1.0
    me.color_attributes["Stress"].data.foreach_set("color", rgba.ravel())
    me.update()
    return ed, rest, deg


def stress_update(obj, state, stress_scale, peak=None, smooth_iterations=2):
    """Betrag der Dehnung (Zug + Kompression), auf Vertices mitteln, als
    Vertexfarbe schreiben.

    strain = |l_aktuell - l_rest| / l_rest
    Farbskala linear: 0 -> Gruen, stress_scale/2 -> Gelb, stress_scale -> Rot.
    peak: max ueber alle Frames (optional; AUS lassen fuer dynamische Farben,
    die dem aktuellen Frame folgen).

    smooth_iterations: Anzahl Glaettungspasses ueber die Vertex-Nachbarschaft.
    Die Cloth-Sim erzeugt hochfrequente Knitterfalten (Buckling-Artefakte der
    diskreten Loesung), die als "zufaelliges" Farb Rauschen erscheinen -
    Nachbar-Mittelung glättet sie zu technisch interpretierbaren Bereichen.
    """
    import numpy as np
    ed, rest, deg = state
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    n = len(ev.data.vertices)
    co = np.empty(n * 3)
    ev.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    length = np.linalg.norm(co[ed[:, 0]] - co[ed[:, 1]], axis=1)
    strain = np.abs(length - rest) / rest              # Betrag (Zug + Kompression)
    v = np.zeros(n)
    np.add.at(v, ed[:, 0], strain)
    np.add.at(v, ed[:, 1], strain)
    v /= deg

    # Glaettung: Nachbar-Mittelung ueber die Vertex-Adjazenz (sparse-free,
    # per bincount - C-Schnelligkeit). Jede Runde ersetzt v durch den Mean
    # aus sich selbst + allen Nachbarn (jaccard-gewichtet implizit).
    src = np.concatenate([ed[:, 0], ed[:, 1]])
    dst = np.concatenate([ed[:, 1], ed[:, 0]])
    for _ in range(max(0, smooth_iterations)):
        s = np.bincount(src, weights=v[dst], minlength=n)
        c = np.bincount(src, minlength=n)
        v = (v + s / np.maximum(c, 1)) / 2.0

    if peak is not None:
        v = np.maximum(v, peak)
    t = np.clip(v / stress_scale, 0, 1)
    r = np.minimum(1.0, 2 * t)                 # gruen -> gelb -> rot
    g = np.minimum(1.0, 2 * (1 - t))
    rgba = np.stack([r, g, np.zeros(n), np.ones(n)], axis=1).ravel()
    obj.data.color_attributes["Stress"].data.foreach_set("color", rgba)
    obj.data.update()
    return v


def add_stress_material(obj):
    """Material, das das 'Stress'-Farbattribut anzeigt, + Viewport-Setup.

    WICHTIG (Anzeige): Das 'Stress'-Attribut lebt im BASE-Mesh. Sichtbar ist es
    - im Solid-Shading: Viewport-Shading-Option 'Farbe' = 'Attribut' (Color Type
      = 'Stress'), ODER
    - im Material-Preview/Rendered: ueber den Attribute-Node im Material.
    Diese Funktion konfiguriert alle 3D-Views entsprechend, damit es sofort
    sichtbar ist.
    """
    mat = bpy.data.materials.new("StressMaterial")
    mat.use_nodes = True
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
    mat.diffuse_color = (0.0, 0.75, 0.0, 1.0)   # Fallback im Solid-Shading

    # Alle 3D-Views: Material-Preview-Shading (zeigt das Attribut-Material)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type != 'VIEW_3D':
                continue
            for space in area.spaces:
                if space.type == 'VIEW_3D':
                    space.shading.type = 'MATERIAL'
                    space.shading.use_scene_world = False
                    space.shading.use_scene_lights = False
    print("StressMaterial angehaengt (Attribute-Node 'Stress'), "
          "3D-Views auf Material-Preview gestellt", flush=True)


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
    c.collision_quality = COLLISION_QUALITY

    c.use_self_collision = True            # Folien dürfen sich nicht durchdringen
    c.self_distance_min = 0.1              # Mindestabstand zwischen den Lagen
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

    # Zug-Spannungs-Faerbung: NumPy-Pipeline (schreibt ins BASE-Mesh -> im
    # Solid-Shading sichtbar). Material nur einmal anhaengen; das per-Frame-
    # Update passiert in der Schleife unten (stress_update).
    # Stress-Verlauf erst ab STRESS_START_FRAME messen: davor faellt das Objekt
    # aus DROP_HEIGHT auf den Tisch - der Aufprall erzeugt Extrem-Strains
    # (bis 400%), die via Peak-Tracking die Skala fuer den Rest der Animation
    # einfrieren wuerden.
    # Peak-Tracking ist STANDARDMAESSIG AUS: Farben folgen dem aktuellen Frame
    # (dynamisch beim Aufblasen).
    state = None
    if STRESS_SCALE > 0:
        add_stress_material(obj)
        state = stress_init(obj)
        # state am Objekt speichern: der frame_change_post-Handler braucht
        # sie fuer Live-Updates beim Scrubben in der GUI. ed als INT (Kanten-
        # Indizes, keine Floats - numpy fancy indexing mit floats wirft).
        obj["stress_state_ed"] = state[0].ravel().astype(int).tolist()
        obj["stress_state_rest"] = state[1].tolist()
        obj["stress_state_deg"] = state[2].tolist()

        def stress_frame_handler(scene):
            o = bpy.data.objects.get(obj.name)
            if o is None or STRESS_SCALE <= 0:
                return
            ed = np.array(o["stress_state_ed"], dtype=int).reshape(-1, 2)
            rest = np.array(o["stress_state_rest"])
            deg = np.array(o["stress_state_deg"])
            stress_update(o, (ed, rest, deg), STRESS_SCALE, None)

        if stress_frame_handler not in bpy.app.handlers.frame_change_post:
            bpy.app.handlers.frame_change_post.append(stress_frame_handler)

    scene = bpy.context.scene
    scene.use_gravity = True
    scene.gravity = (0.0, 0.0, -9.81)
    scene.frame_start, scene.frame_end = 1, FRAMES

    print("STL min z (Start) =", min_z + (DROP_HEIGHT if USE_GRAVITY else 0.0),
          "| Tisch z =", min_z if USE_GRAVITY else "-", flush=True)
    peak = None
    for f in range(1, FRAMES + 1):
        scene.frame_set(f)
        print("Frame", f, "fertig", flush=True)
        if f in (1, 5, 15, 30, 60, 90, FRAMES):
            zmin, zmax, vol = evaluated_stats(obj)
            line = (f"Frame {f:3d}: z {zmin:7.2f} .. {zmax:7.2f} | Volumen {vol:9.1f}")
            # strain-Statistik des aktuellen Frames (aus den Live-Farben)
            if state is not None and f >= STRESS_START_FRAME:
                ca = obj.data.color_attributes.get("Stress")
                if ca:
                    cols = np.empty(len(ca.data) * 4)
                    ca.data.foreach_get("color", cols)
                    cols = cols.reshape(-1, 4)
                    line += (f" | Farbe r mean {cols[:,0].mean():.2f} "
                             f"max {cols[:,0].max():.2f}")
            print(line, flush=True)
    return obj


# --- Hauptteil ----------------------------------------------------------
stl_file = parse_args()
stl_file = find_stl(stl_file)
solid = import_stl(stl_file, "Solid")
boundary, vol0 = check(solid)
print("Start: boundary =", boundary, " Volumen =", round(vol0, 1),
      "| STL:", stl_file, flush=True)
if boundary:
    print("WARNUNG: Mesh ist nicht dicht (boundary edges =", boundary,
          ") - Solidify/Druck werden falsch arbeiten!")
prepare_chamber(solid)
freeze_rest_lengths(solid)
inflate(solid)
bpy.context.scene.frame_set(1)
