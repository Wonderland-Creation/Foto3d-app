"""Banco dei volti — foto di gruppo resa con Blender.

Tre teste vere una accanto all'altra (Max Planck, Lee Perry-Smith, Igea): nella foto intera ogni viso occupa circa
un quinto del soggetto, quindi nei 224 pixel che TripoSG legge è largo ~30–40 pixel, come in una foto di gruppo vera.

Salva in <out>/gruppo/:
  foto.png     RGBA 1536×1536, fondo trasparente (la foto «del telefono», a piena risoluzione)
  vero.npz     v, f = mesh vera di tutta la scena nel sistema di TripoSG (x, y su, z davanti verso chi guarda);
               id = a quale testa appartiene ogni vertice; P = proiezione 3×4 dal sistema di TripoSG ai pixel della foto

Uso:  python render_gruppo.py <cartella dei modelli> <cartella di uscita>   (serve il modulo bpy di Blender)
"""
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render as R  # noqa: E402

SIZE = 1536
TESTE = [("max-planck.obj", (0, 0, 180), -1.75), ("LeePerrySmith.glb", (0, 0, 0), 0.0), ("igea.obj", (0, 0, 0), 1.75)]


def main(src: Path, out: Path):
    sc = R.reset()
    sc.render.resolution_x = sc.render.resolution_y = SIZE
    sc.cycles.samples = 32
    Vs, Fs, Ids = [], [], []
    base = 0
    for k, (fn, rot, x) in enumerate(TESTE):
        o = R.load(src / fn)
        rx, ry, rz = (math.radians(a) for a in rot)
        from mathutils import Matrix
        o.matrix_world = Matrix.Rotation(rz, 4, "Z") @ Matrix.Rotation(ry, 4, "Y") @ Matrix.Rotation(rx, 4, "X") @ o.matrix_world
        bpy.ops.object.select_all(action="DESELECT"); o.select_set(True); bpy.context.view_layer.objects.active = o
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        me = o.data
        V = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", V); V = V.reshape(-1, 3)
        lo, hi = V.min(0), V.max(0); c = (lo + hi) / 2
        s = 1.6 / float(hi[2] - lo[2])  # stessa altezza per tutte le teste
        o.location = (-c[0] * s + x, -c[1] * s, -c[2] * s); o.scale = (s, s, s)
        bpy.ops.object.transform_apply(location=True, scale=True)
        me.calc_loop_triangles()
        V = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", V); V = V.reshape(-1, 3)
        T = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("vertices", T); T = T.reshape(-1, 3)
        R.clay(o)
        for p in o.data.polygons:
            p.use_smooth = True
        Vs.append(V); Fs.append(T + base); Ids.append(np.full(len(V), k, np.int8)); base += len(V)

    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.lens = 50
    sc.collection.objects.link(cam)
    el = math.radians(4); dist = 9.0
    cam.location = (0, -dist * math.cos(el), dist * math.sin(el))
    cam.rotation_euler = (math.pi / 2 - el, 0, 0)
    sc.camera = cam
    for nm, loc, en, size in (("key", (-5, -7, 6), 900, 5), ("fill", (7, -5, 2), 260, 6), ("rim", (0, 6, 6), 400, 5)):
        L = bpy.data.objects.new(nm, bpy.data.lights.new(nm, "AREA"))
        L.data.energy = en; L.data.size = size; L.location = loc
        L.rotation_euler = (-Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        sc.collection.objects.link(L)
    od = out / "gruppo"
    od.mkdir(parents=True, exist_ok=True)
    sc.render.filepath = str(od / "foto.png")
    bpy.ops.render.render(write_still=True)

    # proiezione: Blender (X, Y, Z) → pixel; poi espressa nel sistema di TripoSG (x = X, y = Z, z = −Y)
    bpy.context.view_layer.update()
    W = cam.matrix_world.inverted()
    f = cam.data.lens / cam.data.sensor_width * SIZE
    K = np.array([[f, 0, SIZE / 2], [0, f, SIZE / 2], [0, 0, 1]], np.float64)
    M = np.array(W)[:3]  # camera: guarda verso −Z, y su
    flip = np.diag([1.0, -1.0, -1.0])  # → x destra, y giù, z avanti (pixel)
    P_bl = K @ flip @ M
    B = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], np.float64)  # TripoSG → Blender
    P = P_bl @ B
    V = np.concatenate(Vs); F = np.concatenate(Fs); I = np.concatenate(Ids)
    Vt = np.stack([V[:, 0], V[:, 2], -V[:, 1]], 1).astype(np.float32)
    np.savez_compressed(od / "vero.npz", v=Vt, f=F, id=I, P=P)
    print(f"[gruppo] {len(Vt)} vertici, {len(F)} triangoli", flush=True)

    # una testa per volta, ritagliata dalla stessa foto (riquadro della testa + 10%): è quello che vedrebbe TripoSG
    # se ogni persona si generasse da sola. vero.npz = solo quella testa.
    from PIL import Image
    im = Image.open(od / "foto.png")
    h = np.c_[Vt, np.ones(len(Vt))] @ P.T
    uv = h[:, :2] / h[:, 2:]
    for k in range(len(TESTE)):
        m = I == k
        lo, hi = uv[m].min(0), uv[m].max(0)
        c = (lo + hi) / 2; side = float((hi - lo).max()) * 1.2
        box = tuple(int(round(x)) for x in (c[0] - side / 2, c[1] - side / 2, c[0] + side / 2, c[1] + side / 2))
        dk = out / f"testa-{k}"
        dk.mkdir(parents=True, exist_ok=True)
        im.crop(box).save(dk / "foto.png")
        keep = np.nonzero(m)[0]; remap = -np.ones(len(Vt), np.int64); remap[keep] = np.arange(len(keep))
        Fk = F[np.all(m[F], 1)]
        np.savez_compressed(dk / "vero.npz", v=Vt[keep], f=remap[Fk], box=np.array(box))
        print(f"[gruppo] testa-{k}: ritaglio {box}", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
