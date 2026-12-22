"""Banco del rilievo e del voto: i ritocchi dell'app, col codice VERO dell'app (tools/bench/cli/Banco.kt).

Per un oggetto già reso (render.py) e un latente di TripoSG già calcolato (bench_triposg.py):
  1. mappe delle normali della foto con ogni rete disponibile (Sapiens, MoGe-2 S/B/L), stessa preparazione di
     NormalEngine.kt; se MediaPipe trova un viso, anche la passata ad alta risoluzione sul viso;
  2. la mesh come la fa l'app (griglia 257 + rifinitura sulla superficie vera) e le varianti del rilievo;
  3. misura contro la mesh vera: tutto l'oggetto e solo il davanti (la parte che la foto vede: è lì che lavora il rilievo).
Con «voto»: prende tutte le forme .ply di un oggetto (altri semi, altre configurazioni, DetailGen3D), le misura con la
foto e contro la mesh vera: dice se il voto dell'app sa riconoscere la forma migliore.

Uso: python bench_rilievo.py rilievo <TripoSG> <reti> <rese/oggetto> <latente.npy> <lavoro> <uscita.json> <comando banco>
     python bench_rilievo.py voto    <TripoSG> <reti> <rese/oggetto> <cartella con le .ply> <lavoro> <uscita.json> <comando banco>
La cartella <reti> ha meta.json (sezione normals) e i file .onnx.
"""
import json
import math
import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_triposg as B  # noqa: E402

PREP, RATIO = 512, 0.85   # come engine.imageSize / fgRatio
FINE = int(os.environ.get("FOTO3D_BENCH_RES", "385"))  # 96·k + 1
NP = 200_000


# ------------------------------------------------------------------ foto e normali
def photo(rese: Path, d: Path, name="foto"):
    im = np.asarray(Image.open(rese / f"{name}.png").convert("RGBA")).astype(np.float32) / 255
    a = im[..., 3:]
    rgb = im[..., :3] * a + 0.55 * (1 - a)      # uno sfondo c'è sempre in una foto vera
    H, W = a.shape[:2]
    ys, xs = np.nonzero(a[..., 0] > 0.03)
    x0, y0, cw, ch = int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1
    side = int(round(max(cw, ch) / RATIO))
    (d / f"{name}.txt").write_text(f"{PREP} {x0} {y0} {cw} {ch} {side} {W} {H}")
    big = np.zeros((side, side), np.float32)
    ox, oy = (side - cw) // 2, (side - ch) // 2
    big[oy:oy + ch, ox:ox + cw] = a[y0:y0 + ch, x0:x0 + cw, 0]
    m = np.asarray(Image.fromarray((big * 255).astype(np.uint8)).resize((PREP, PREP), Image.BILINEAR)).astype("<f4") / 255
    m.astype("<f4").tofile(d / ("maschera.f32" if name == "foto" else f"maschera_{name}.f32"))
    pad = 0.04 * max(cw, ch)
    return rgb, (x0 - pad, y0 - pad, x0 + cw + pad, y0 + ch + pad)


def faces(rgb, task):
    if not task or not Path(task).exists():
        return []
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision
        o = vision.FaceLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_buffer=Path(task).read_bytes()), num_faces=6)
        H, W = rgb.shape[:2]
        with vision.FaceLandmarker.create_from_options(o) as det:
            r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray((rgb * 255).astype(np.uint8))))
        out = []
        for f in r.face_landmarks:
            x = np.array([p.x * W for p in f]); y = np.array([p.y * H for p in f])
            c, s = ((x.min() + x.max()) / 2, (y.min() + y.max()) / 2), max(np.ptp(x), np.ptp(y)) * 0.8
            out.append((c[0] - s, c[1] - s, c[0] + s, c[1] + s))
        return out
    except Exception as e:  # senza MediaPipe si misura lo stesso, senza la passata sul viso
        print("visi non cercati:", repr(e)[:200], flush=True)
        return []


def run_net(ses, sp, rgb, b):
    """NormalEngine.run1: la zona centrata nel riquadro della rete, bordo nero, media d'area."""
    H, W = sp["h"], sp["w"]
    h, w = rgb.shape[:2]
    step = max((b[2] - b[0]) / W, (b[3] - b[1]) / H)
    ox, oy = (b[0] + b[2]) / 2 - W * step / 2, (b[1] + b[3]) / 2 - H * step / 2
    rad = int(np.clip(int(step / 2), 0, 3))
    acc, cnt = np.zeros((H, W, 3), np.float32), np.zeros((H, W, 1), np.float32)
    jj, ii = np.mgrid[0:H, 0:W]
    for dy in range(-rad, rad + 1):
        for dx in range(-rad, rad + 1):
            X = np.trunc(ox + (ii + 0.5) * step + dx * step / (2 * rad + 1)).astype(int)
            Y = np.trunc(oy + (jj + 0.5) * step + dy * step / (2 * rad + 1)).astype(int)
            ok = (X >= 0) & (Y >= 0) & (X < w) & (Y < h)
            acc[ok] += rgb[Y[ok], X[ok]]
            cnt[ok] += 1
    x = acc / np.maximum(cnt, 1)
    x = (x * (255 if sp.get("scale255") else 1) - np.array(sp["mean"], np.float32)) / np.array(sp["std"], np.float32)
    x = (x.transpose(2, 0, 1)[None] if sp.get("layout", "nchw") == "nchw" else x[None]).astype(np.float32)
    feeds = {sp["input"]: x, **{k: np.array(v, np.int64) for k, v in sp.get("extra", {}).items()}}
    o = ses.run([sp["output"]], feeds)[0]
    o = o[0].transpose(1, 2, 0) if o.shape[1] == 3 else o[0]
    l = np.linalg.norm(o, axis=-1, keepdims=True)
    n = np.where(l > 1e-6, o / np.maximum(l, 1e-6), np.nan).astype("<f4")
    return dict(x0=ox, y0=oy, step=step * W / n.shape[1], n=n)


def nmap_sample(m, X, Y):
    from scipy.ndimage import map_coordinates
    fx, fy = (X - m["x0"]) / m["step"] - 0.5, (Y - m["y0"]) / m["step"] - 0.5
    h, w = m["n"].shape[:2]
    out = np.stack([map_coordinates(m["n"][..., c], [fy, fx], order=1, mode="nearest") for c in range(3)], -1)
    ok = (fx >= 0) & (fy >= 0) & (fx <= w - 1.001) & (fy <= h - 1.001)
    return out / np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-6), ok


def paste(main, fm, fb):
    h, w = main["n"].shape[:2]
    j, i = np.mgrid[0:h, 0:w]
    X, Y = main["x0"] + (i + 0.5) * main["step"], main["y0"] + (j + 0.5) * main["step"]
    r = np.hypot((X - (fb[0] + fb[2]) / 2) / ((fb[2] - fb[0]) / 2), (Y - (fb[1] + fb[3]) / 2) / ((fb[3] - fb[1]) / 2))
    t = np.clip((1 - r) / 0.3, 0, 1)
    g = (t * t * (3 - 2 * t))[..., None]
    s, ok = nmap_sample(fm, X, Y)
    g = np.where(ok[..., None], g, 0)
    n = main["n"] * (1 - g) + s * g
    main["n"] = (n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)).astype("<f4")


def normals(nets: Path, rgb, box, fcs, d: Path):
    import onnxruntime as ort
    meta = json.loads((nets / "meta.json").read_text())["normals"]
    done = []
    for k, sp in meta.items():
        if not (nets / sp["file"]).exists():
            continue
        if (d / f"normali_{k}.f32").exists():
            done.append(k)
            continue
        import time
        t = time.time()
        so = ort.SessionOptions()
        so.enable_cpu_mem_arena = so.enable_mem_pattern = False  # sta anche in 8 GB
        ses = ort.InferenceSession(str(nets / sp["file"]), so, providers=["CPUExecutionProvider"])
        m = run_net(ses, sp, rgb, box)
        for fb in fcs:
            paste(m, run_net(ses, sp, rgb, fb), fb)
        del ses
        h, w = m["n"].shape[:2]
        np.concatenate([np.array([m["x0"], m["y0"], m["step"], w, h], "<f4"), m["n"].reshape(-1)]).astype("<f4").tofile(d / f"normali_{k}.f32")
        Image.fromarray(((np.nan_to_num(m["n"]) * 0.5 + 0.5) * 255).astype(np.uint8)).save(d / f"normali_{k}.png")
        print(f"normali {k}: {time.time() - t:.1f}s, {len(fcs)} visi", flush=True)
        done.append(k)
    return done


# ------------------------------------------------------------------ forme
def to_app(p):  # TripoSG (x, y, z) → app (z, x, y)
    return p[:, [2, 0, 1]]


def to_sg(p):
    return p[:, [1, 2, 0]]


def read_bin(f):
    b = f.read_bytes()
    nv, nt = np.frombuffer(b, "<i4", 2)
    return to_sg(np.frombuffer(b, "<f4", nv * 3, 8).reshape(-1, 3)), np.frombuffer(b, "<i4", nt * 3, 8 + nv * 12).reshape(-1, 3)


def write_bin(f, v, t):
    f.write_bytes(np.array([len(v), len(t)], "<i4").tobytes() + to_app(v).astype("<f4").tobytes() + t.astype("<i4").tobytes())


def fields(sg: Path, lat, d: Path):
    from scipy.ndimage import map_coordinates
    e = B.Engine(sg)
    e.so.enable_cpu_mem_arena = e.so.enable_mem_pattern = False
    e.surface(np.load(lat), FINE, keep_field=True)
    F = e.last_field if e.meta.get("inside_positive", True) else -e.last_field
    b = float(e.meta.get("bounds", 1.005))
    F = F.transpose(1, 0, 2)  # [y, x, z] di TripoSG = [Z, Y, X] dell'app: indice i + n (j + n k)
    np.ascontiguousarray(F).astype("<f4").tofile(d / "fine.f32")
    q = np.linspace(0, FINE - 1, 257, dtype=np.float32)
    yx = np.stack(np.meshgrid(q, q, indexing="ij")).reshape(2, -1)
    with open(d / "campo.f32", "wb") as fh:  # una fetta per volta: poca memoria
        for z in q:
            fh.write(map_coordinates(F, np.vstack([np.full((1, yx.shape[1]), z, np.float32), yx]), order=1).astype("<f4").tobytes())
    (d / "campo.txt").write_text(f"257 {FINE} {b}")
    # i valori lontani dalla superficie non servono: tagliati, il file si comprime bene
    np.savez_compressed(d / "campo16.npz", fine=np.clip(F, -6, 6).astype(np.float16), latente=np.load(lat))


# ------------------------------------------------------------------ misure contro la mesh vera
class Truth:
    """Mesh vera normalizzata; allineamento di una forma (lato, rotazione, scala) e misure, anche solo sul davanti."""

    def __init__(self, gt, el=5.0):
        from scipy.spatial import cKDTree
        G, self.Gn = B.sample_surface(gt["v"], gt["f"], NP, 2)
        self.G = B.normalize(G)
        self.tree = cKDTree(self.G)
        e = math.radians(el)
        self.eye = np.array([0, math.sin(e), math.cos(e)])
        self.gf = self.front(self.G, self.Gn)

    def front(self, P, N):
        """punti visti dalla foto: rivolti verso la camera e non coperti"""
        r = np.array([1.0, 0, 0]); u = np.cross(self.eye, r)
        x, y, z = P @ r, P @ u, P @ self.eye
        k = 260
        c = (np.clip(((x + 0.7) / 1.4 * k).astype(int), 0, k - 1) * k + np.clip(((y + 0.7) / 1.4 * k).astype(int), 0, k - 1))
        zb = np.full(k * k, -np.inf)
        np.maximum.at(zb, c, z)
        return (N @ self.eye > 0.15) & (z > zb[c] - 0.02)

    def align(self, v, f):
        P, _ = B.sample_surface(v, f, 60_000, 1)
        lo, hi = P.min(0), P.max(0)
        c, s = (lo + hi) / 2, float((hi - lo).max())
        Q = (P - c) / s
        g = self.G[:60_000]
        Ry = B.yaw_start(Q, g)
        _, (R, t, sc) = B.icp_sim(Q @ Ry.T, g)
        return lambda p: sc * (((p - c) / s) @ Ry.T) @ R.T + t

    def measure(self, v, f, tr):
        from scipy.spatial import cKDTree
        P, N = B.sample_surface(tr(v), f, NP, 1)
        tp = cKDTree(P)
        dp, jp = self.tree.query(P, workers=-1)
        dg, jg = tp.query(self.G, workers=-1)
        cp, cg = np.abs((N * self.Gn[jp]).sum(1)), np.abs((self.Gn * N[jg]).sum(1))
        pf = self.front(P, N)
        out = {}
        for tag, a, b, na, nb in (("", dp, dg, cp, cg), ("davanti_", dp[pf], dg[self.gf], cp[pf], cg[self.gf])):
            out[tag + "chamfer"] = round(float((a.mean() + b.mean()) / 2 * 100), 4)
            for tau, key in ((0.005, "f05"), (0.01, "f1")):
                x, y = float((a < tau).mean()), float((b < tau).mean())
                out[tag + key] = round(200 * x * y / max(x + y, 1e-9), 2)
            out[tag + "normali"] = round(float((na.mean() + nb.mean()) / 2), 4)
        return out


# nome, forza, limite mm, onda lenta (archi), coseno sotto cui la foto non conta, sfumatura al bordo (archi; negativa = senza togliere prima la parte lenta), giri
VARIANTI = [("g120", 1.0, 1.2, 120, 0.25, -8, 1), ("g120x2", 1.0, 1.2, 120, 0.25, -8, 2), ("g120x3", 1.0, 1.2, 120, 0.25, -8, 3), ("g240x2", 1.0, 1.2, 240, 0.25, -8, 2),
            ("g500x2", 1.0, 2.5, 500, 0.25, -16, 2), ("g120f16", 1.0, 1.2, 120, 0.15, -16, 1)]


def run(cmd, what, d):
    r = subprocess.run(shlex.split(cmd) + [what, str(d)], capture_output=True, text=True)
    print(r.stdout, flush=True)
    if r.returncode:
        raise RuntimeError(f"banco {what}: {r.stderr[-1500:]}")


def photo_scores(d):
    out = {}
    for l in (d / "misure.txt").read_text().splitlines():
        n, k, v = l.split(";")
        if v not in ("null", "NaN"):
            out.setdefault(n, {})[k] = round(float(v), 4)
    return out


def picture(d: Path, names, out: Path, T, tr):
    """foto, normali e forme viste da davanti (luce radente), per guardarle"""
    ims = [Image.open(p).convert("RGB").resize((360, 360)) for p in sorted(d.glob("normali_*.png"))]
    for n in names:
        v, f = read_bin(d / f"mesh_{n}.bin")
        ims.append(shade(tr(v), f, T.eye))
    W = Image.new("RGB", (360 * len(ims), 380), (30, 30, 30))
    from PIL import ImageDraw
    dr = ImageDraw.Draw(W)
    for i, im in enumerate(ims):
        W.paste(im, (360 * i, 20))
    labels = [p.stem for p in sorted(d.glob("normali_*.png"))] + list(names)
    for i, l in enumerate(labels):
        dr.text((360 * i + 6, 4), l, fill=(255, 255, 255))
    W.save(out)


def shade(v, f, eye, S=360):
    r = np.array([1.0, 0, 0]); u = np.cross(eye, r)
    P, N = B.sample_surface(v, f, 1_500_000, 5)
    x = ((P @ r + 0.55) / 1.1 * S).astype(int); y = ((0.55 - P @ u) / 1.1 * S).astype(int); z = P @ eye
    ok = (x >= 0) & (y >= 0) & (x < S) & (y < S)
    x, y, z, N = x[ok], y[ok], z[ok], N[ok]
    o = np.argsort(z)
    img = np.full((S, S), 0.12)
    L = np.array([-0.75, 0.45, 0.5]); L /= np.linalg.norm(L)
    img[y[o], x[o]] = np.clip(N[o] @ L, 0, 1) * 0.85 + 0.1
    return Image.fromarray((img * 255).astype(np.uint8)).convert("RGB")


def main(mode, sg, nets, rese, src, d, out, cmd):
    d.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    rgb, box = photo(rese, d)
    if (rese / "lato.png").exists():
        photo(rese, d, "lato")
    fcs = faces(rgb, os.environ.get("FOTO3D_FACE_TASK", ""))
    ks = normals(nets, rgb, box, fcs, d)
    T = Truth(np.load(rese / "vero.npz"))
    res = {"visi": len(fcs), "forme": {}}
    if mode == "rilievo":
        if not (d / "campo.txt").exists():
            fields(sg, src, d)
        (d / "varianti.txt").write_text("\n".join(f"{k}.{n};{k};{s};{mm};{lw};{g};{ft};{gi}" for k in ks for n, s, mm, lw, g, ft, gi in VARIANTI))
        run(cmd, "forma", d)
        v, f = read_bin(d / "mesh_base.bin")
        tr = T.align(v, f)
        for p in sorted(d.glob("mesh_*.bin")):
            v, f = read_bin(p)
            # il rilievo non sposta la forma: stesso allineamento; con la profondità cambiata si riallinea
            res["forme"][p.stem[5:]] = T.measure(v, f, T.align(v, f) if p.stem[5:].startswith("lato") else tr)
        picture(d, ["prima", "base"] + [f"{k}.{n}" for k in ks for n in ("g120", "g120x2") if (d / f"mesh_{k}.{n}.bin").exists()], out.with_suffix(".png"), T, tr)
    else:
        from detailgen3d_refine import read_ply
        for p in sorted(src.glob("*.ply")):
            v, f = read_ply(p)
            v, f = np.asarray(v, np.float32), np.asarray(f)
            n = p.stem.split("__", 1)[-1]
            write_bin(d / f"mesh_{n}.bin", v, f)
            res["forme"][n] = T.measure(v, f, T.align(v, f))
        run(cmd, "misura", d)
    if mode == "rilievo":
        run(cmd, "misura", d)
    for n, s in photo_scores(d).items():
        res["forme"].setdefault(n, {})["foto"] = s
    out.write_text(json.dumps(res, indent=1))
    for n, m in res["forme"].items():
        print(n, json.dumps(m), flush=True)


if __name__ == "__main__":
    a = sys.argv
    main(a[1], Path(a[2]), Path(a[3]), Path(a[4]), Path(a[5]), Path(a[6]), Path(a[7]), a[8])
