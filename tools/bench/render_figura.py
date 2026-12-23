"""Banco delle teste a parte (TripoSR): una testa vera su un corpo semplice, a figura intera. Il viso è un sesto del soggetto, come
in una foto normale a una persona in piedi. Salva <out>/figura-<nome>/foto.png (2048×2048, fondo trasparente) e vero.npz (sistema di
TripoSG) con «testa» = vertici della testa.   Uso: python render_figura.py <modelli> <uscita>   (serve bpy)
"""
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render as R  # noqa: E402

TESTE = {"planck": ("max-planck.obj", 180), "lee": ("LeePerrySmith.glb", 0), "igea": ("igea.obj", 0)}
# corpo: (centro, semiassi) in unità della scena; la testa sta sopra z = 0.62
CORPO = [((0, .02, .12), (.36, .2, .5)), ((0, .02, .42), (.44, .17, .17)), ((0, 0, .62), (.13, .13, .2)), ((-.5, 0, .1), (.1, .1, .42)), ((.5, 0, .1), (.1, .1, .42)),
         ((0, .02, -.35), (.34, .21, .25)), ((-.17, 0, -.8), (.15, .16, .6)), ((.17, 0, -.8), (.15, .16, .6))]


def verts(o):
    me = o.data; me.calc_loop_triangles()
    V = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", V)
    T = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("vertices", T)
    return V.reshape(-1, 3), T.reshape(-1, 3)


def main(src: Path, out: Path):
    for name, (fn, rz) in TESTE.items():
        sc = R.reset(); sc.render.resolution_x = sc.render.resolution_y = 2048
        o = R.load(src / fn); o.matrix_world = Matrix.Rotation(math.radians(rz), 4, "Z") @ o.matrix_world
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        V, _ = verts(o); lo, hi = V.min(0), V.max(0); s = .62 / float(hi[2] - lo[2]); c = (lo + hi) / 2
        o.location = (-c[0] * s, -c[1] * s, .62 - lo[2] * s); o.scale = (s, s, s); bpy.ops.object.transform_apply(location=True, scale=True)
        parts = [o]
        for loc, ax in CORPO:
            bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=40, location=loc); b = bpy.context.object; b.scale = ax
            bpy.ops.object.transform_apply(location=True, scale=True); parts.append(b)
        Vs, Fs, Id, base = [], [], [], 0
        for k, b in enumerate(parts):
            R.clay(b)
            for p in b.data.polygons: p.use_smooth = True
            v, t = verts(b); Vs.append(v); Fs.append(t + base); Id.append(np.full(len(v), k == 0)); base += len(v)
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); cam.data.lens = 50; sc.collection.objects.link(cam)
        el, dist = math.radians(3), 4.6; cam.location = (0, -dist * math.cos(el), dist * math.sin(el)); cam.rotation_euler = (math.pi / 2 - el, 0, 0); sc.camera = cam
        for nm, loc, en, size in (("key", (-3, -4, 4), 260, 3), ("fill", (4, -3, 1), 70, 4), ("rim", (0, 4, 4), 140, 3)):
            L = bpy.data.objects.new(nm, bpy.data.lights.new(nm, "AREA")); L.data.energy = en; L.data.size = size; L.location = loc
            L.rotation_euler = (-Vector(loc)).to_track_quat("-Z", "Y").to_euler(); sc.collection.objects.link(L)
        od = out / f"figura-{name}"; od.mkdir(parents=True, exist_ok=True); sc.render.filepath = str(od / "foto.png"); bpy.ops.render.render(write_still=True)
        V = np.concatenate(Vs); np.savez_compressed(od / "vero.npz", v=np.stack([V[:, 0], V[:, 2], -V[:, 1]], 1).astype(np.float32), f=np.concatenate(Fs), testa=np.concatenate(Id))
        print("figura", name, len(V), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
