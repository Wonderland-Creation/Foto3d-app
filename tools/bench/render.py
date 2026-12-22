"""Banco di prova Foto3D — 1) foto di prova dai modelli veri.

Per ogni oggetto del banco: carica la mesh vera, la mette dritta (su = +Z di Blender, davanti verso chi guarda),
la rende con Cycles da davanti (luce morbida da studio, materiale «gesso» se il modello non ha colori) e salva:
  <out>/<nome>/foto.png   foto RGBA 512×512 (fondo trasparente)
  <out>/<nome>/lato.png   la stessa cosa dal lato sinistro del soggetto (a 80°, non a 90: una foto a mano libera)
  <out>/<nome>/vero.npz   vertici e triangoli della mesh vera nel sistema di TripoSG (Y su, davanti +Z), già
                           centrata nel suo riquadro (le misure poi la riallineano comunque)

Uso:  python render.py <cartella dei modelli scaricati> <cartella di uscita> [oggetto]   (serve il modulo bpy di Blender)
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = Path(__file__).resolve().parent


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 48
    sc.cycles.use_denoising = False
    sc.render.resolution_x = sc.render.resolution_y = 512
    sc.render.film_transparent = True
    sc.view_settings.view_transform = "Standard"
    w = bpy.data.worlds.new("mondo")
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.8, 0.8, 0.8, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = 0.25
    sc.world = w
    return sc


def load(path: Path):
    before = set(bpy.data.objects)
    if path.suffix.lower() == ".obj":
        bpy.ops.wm.obj_import(filepath=str(path))  # file Y su (come quasi tutti gli OBJ) → Blender Z su
    elif path.suffix.lower() in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(path))
    else:
        raise ValueError(path)
    objs = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    if not objs:
        raise RuntimeError(f"nessuna mesh in {path}")
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    if len(objs) > 1:
        bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active
    o.parent = None
    return o


def clay(o):
    m = bpy.data.materials.new("gesso")
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (0.78, 0.76, 0.72, 1)
    b.inputs["Roughness"].default_value = 0.65
    o.data.materials.clear()
    o.data.materials.append(m)


def main(src: Path, out: Path, only=None):
    cfg = json.loads((HERE / "oggetti.json").read_text())
    for it in cfg["oggetti"]:
        name = it["nome"]
        if only and name != only:
            continue
        f = src / it["file"]
        if not f.exists():
            print(f"[render] manca {f}: salto", flush=True)
            continue
        sc = reset()
        o = load(f)
        # dritto: rotazione dell'oggetto (gradi, XYZ) scelta guardando le prove
        rx, ry, rz = (math.radians(a) for a in it.get("ruota", [0, 0, 0]))
        o.matrix_world = Matrix.Rotation(rz, 4, "Z") @ Matrix.Rotation(ry, 4, "Y") @ Matrix.Rotation(rx, 4, "X") @ o.matrix_world
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        me = o.data
        me.calc_loop_triangles()
        V = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", V)
        V = V.reshape(-1, 3)
        lo, hi = V.min(0), V.max(0)
        c = (lo + hi) / 2
        s = 1.8 / float((hi - lo).max())
        o.location = (-c[0] * s, -c[1] * s, -c[2] * s)
        o.scale = (s, s, s)
        bpy.ops.object.transform_apply(location=True, scale=True)
        V = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", V)
        V = V.reshape(-1, 3)
        T = np.empty(len(me.loop_triangles) * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", T)
        T = T.reshape(-1, 3)
        if not it.get("colori", False) or not me.materials:
            clay(o)
        for p in o.data.polygons:
            p.use_smooth = True

        # camera da davanti (Blender guarda da -Y verso +Y), un filo dall'alto come una foto a mano
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        cam.data.lens = 50
        sc.collection.objects.link(cam)
        el = math.radians(it.get("elevazione", 5))
        dist = 4.2
        cam.location = (0, -dist * math.cos(el), dist * math.sin(el))
        cam.rotation_euler = (math.pi / 2 - el, 0, 0)
        sc.camera = cam
        for nm, loc, en, size in (("key", (-3, -4, 4), 260, 3), ("fill", (4, -3, 1), 70, 4), ("rim", (0, 4, 4), 140, 3)):
            L = bpy.data.objects.new(nm, bpy.data.lights.new(nm, "AREA"))
            L.data.energy = en
            L.data.size = size
            L.location = loc
            L.rotation_euler = (-Vector(loc)).to_track_quat("-Z", "Y").to_euler()  # verso il centro
            sc.collection.objects.link(L)
        od = out / name
        od.mkdir(parents=True, exist_ok=True)
        sc.render.filepath = str(od / "foto.png")
        bpy.ops.render.render(write_still=True)
        a = math.radians(80)  # il suo lato sinistro è alla destra di chi guarda: +X
        cam.location = (dist * math.cos(el) * math.sin(a), -dist * math.cos(el) * math.cos(a), dist * math.sin(el))
        cam.rotation_euler = (math.pi / 2 - el, 0, a)
        sc.render.filepath = str(od / "lato.png")
        bpy.ops.render.render(write_still=True)
        # sistema di TripoSG: x = X, y = Z (su), z = -Y (davanti verso chi guarda)
        Vt = np.stack([V[:, 0], V[:, 2], -V[:, 1]], 1).astype(np.float32)
        np.savez_compressed(od / "vero.npz", v=Vt, f=T)
        print(f"[render] {name}: {len(Vt)} vertici, {len(T)} triangoli", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else None)
