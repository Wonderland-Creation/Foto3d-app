"""Banco dei ritratti: la nuca (Nape) e i lineamenti (FaceAlign) di TripoSG prima e dopo, col codice vero dell'app (cli/BancoViso.kt).

Per un volto già reso (render.py) e una sua forma (latente .npy, o campo16.npz della release «banco-rilievo»):
  - prepara foto, maschera, normali MoGe-2 e punti del viso;
  - fa girare BancoViso: mesh_prima.bin (l'app com'è) e mesh_viso.bin (nuca controllata, lineamenti corretti);
  - misura contro la mesh VERA, senza passare dalla foto: i punti di MediaPipe si cercano sulle due mesh e su quella vera, in creta, da davanti e da
    ±20°, e si confrontano nel piano dopo averli sovrapposti (media in % della larghezza del viso); più forma e normali del davanti.
Uso: python bench_viso.py <rese/oggetto> <forma> <reti> <face_landmarker.task> <lavoro> "<java -cp … BancoVisoKt>" [cartella di TripoSG, per i latenti]
"""
import json
import math
import re
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_rilievo as R  # noqa: E402
from rileva import detector, points  # noqa: E402


def prepare(rese: Path, field: Path, nets: Path, task, d: Path, sg=None):
    from scipy.ndimage import map_coordinates
    d.mkdir(parents=True, exist_ok=True)
    rgb, box = R.photo(rese, d)
    det = detector(str(task))
    f, _ = points(det, (rgb * 255).astype(np.uint8))
    if not f:
        raise SystemExit("nessun viso nella foto")
    f[0].astype("<f4").tofile(d / "viso.f32")
    x0, y0 = f[0][:, 0].min(), f[0][:, 1].min(); x1, y1 = f[0][:, 0].max(), f[0][:, 1].max()
    c, s = ((x0 + x1) / 2, (y0 + y1) / 2), max(x1 - x0, y1 - y0) * 0.8
    R.normals(nets, rgb, box, [(c[0] - s, c[1] - s, c[0] + s, c[1] + s)], d)
    a = np.array((d / "foto.txt").read_text().split(), float)
    print(f"viso: {max(x1 - x0, y1 - y0) / max(a[3], a[4]):.2f} del soggetto", flush=True)
    if field.suffix == ".npy":
        R.fields(sg, field, d)
    elif not (d / "campo.txt").exists():
        F = np.load(field)["fine"].astype(np.float32); N = F.shape[0]
        F.tofile(d / "fine.f32")
        q = np.linspace(0, N - 1, 257, dtype=np.float32); yx = np.stack(np.meshgrid(q, q, indexing="ij")).reshape(2, -1)
        with open(d / "campo.f32", "wb") as fh:
            for z in q:
                fh.write(map_coordinates(F, np.vstack([np.full((1, yx.shape[1]), z, np.float32), yx]), order=1).astype("<f4").tobytes())
        (d / "campo.txt").write_text(f"257 {N} 1.005")


def raster(v, f, yaw, S=512, zoom=1.0, cy=0.0, el=5.0):
    """resa in creta ortografica (z-buffer per triangolo): immagine e, per pixel, il punto 3D"""
    e, y = math.radians(el), math.radians(yaw)
    eye = np.array([math.sin(y) * math.cos(e), math.sin(e), math.cos(y) * math.cos(e)]); r = np.array([math.cos(y), 0, -math.sin(y)]); u = np.cross(eye, r)
    X = np.stack([S / 2 + v @ r * S * zoom, S / 2 - (v @ u - cy) * S * zoom, v @ eye], 1)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, f[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    f = f[fn @ eye > 0]
    z = np.full(S * S, -np.inf); P = np.zeros((S * S, 3)); N = np.zeros((S * S, 3))
    A, B_, C = X[f[:, 0]], X[f[:, 1]], X[f[:, 2]]
    lo = np.floor(np.minimum(np.minimum(A, B_), C)[:, :2]).astype(int); hi = np.ceil(np.maximum(np.maximum(A, B_), C)[:, :2]).astype(int)
    w = np.max(hi - lo, 1) + 1; den = (B_[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (C[:, 0] - A[:, 0]) * (B_[:, 1] - A[:, 1])
    for m in np.unique(w):
        t = np.nonzero((w == m) & (np.abs(den) > 1e-9))[0]
        for dy in range(m):
            for dx in range(m):
                px, py = lo[t, 0] + dx, lo[t, 1] + dy
                bx = ((px + .5 - A[t, 0]) * (C[t, 1] - A[t, 1]) - (C[t, 0] - A[t, 0]) * (py + .5 - A[t, 1])) / den[t]
                cx = ((B_[t, 0] - A[t, 0]) * (py + .5 - A[t, 1]) - (px + .5 - A[t, 0]) * (B_[t, 1] - A[t, 1])) / den[t]
                ok = (bx >= -1e-6) & (cx >= -1e-6) & (bx + cx <= 1 + 1e-6) & (px >= 0) & (py >= 0) & (px < S) & (py < S)
                if not ok.any():
                    continue
                q = t[ok]; bq, cq = bx[ok][:, None], cx[ok][:, None]; i = py[ok] * S + px[ok]
                zz = (X[f[q, 0], 2] * (1 - bq[:, 0] - cq[:, 0]) + X[f[q, 1], 2] * bq[:, 0] + X[f[q, 2], 2] * cq[:, 0])
                np.maximum.at(z, i, zz); win = zz >= z[i]; i, q, bq, cq = i[win], q[win], bq[win], cq[win]
                P[i] = v[f[q, 0]] * (1 - bq - cq) + v[f[q, 1]] * bq + v[f[q, 2]] * cq
                N[i] = vn[f[q, 0]] * (1 - bq - cq) + vn[f[q, 1]] * bq + vn[f[q, 2]] * cq
    hit = np.isfinite(z); L = r * -0.35 + u * 0.5 + eye * 0.8
    c = 0.2 + 0.8 * np.clip((N @ L) / np.maximum(np.linalg.norm(N, axis=1), 1e-9) / 1.006, 0, 1)
    im = np.where(hit[:, None], c[:, None] * np.array([235, 200, 180]), 40).astype(np.uint8).reshape(S, S, 3)
    P[~hit] = np.nan
    return im, P.reshape(S, S, 3)


def marks(det, v, f, yaw, cy, zoom):
    """i 468 punti del viso sulla mesh in creta (pixel di 640) e il punto 3D sotto ciascuno"""
    im, P = raster(v, f, yaw, 640, zoom, cy)
    l, _ = points(det, im)
    if not l:
        return None, None, im
    ij = np.clip(np.round(l[0][:468, :2] - 0.5).astype(int), 0, 639)
    return l[0][:468, :2].astype(float), P[ij[:, 1], ij[:, 0]], im


def onto(a, b):
    """a sovrapposto a b nel piano: rotazione, scala e spostamento"""
    ma, mb = a.mean(0), b.mean(0); A, B = a - ma, b - mb; U, S, Vt = np.linalg.svd(B.T @ A); D = np.diag([1, np.sign(np.linalg.det(U @ Vt))])
    return (S * np.diag(D)).sum() / (A ** 2).sum() * A @ (U @ D @ Vt).T + mb


MOUTH = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409, 78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 191,
         80, 81, 82, 13, 312, 311, 310, 415]


def main(rese, field, nets, task, d, cmd, sg=None):
    if not (d / "viso.f32").exists() or not (d / "campo.txt").exists():
        prepare(rese, field, nets, task, d, sg)
    for p in d.glob("mesh_*.bin"):
        p.unlink()
    r = subprocess.run(shlex.split(cmd) + [str(d), f"{sys.executable} {Path(__file__).resolve().parent / 'rileva.py'} {task}"], capture_output=True, text=True)
    print(r.stdout, flush=True)
    if r.returncode:
        raise SystemExit(r.stderr[-1500:])
    said = r.stdout; num = lambda k: (lambda m: float(m.group(1)) if m else None)(re.search(k, said))  # noqa: E731
    out = {"foto_prima": num(r"tolta la fotocamera ([\d.]+)"), "foto_dopo": num(r"lineamenti: da [\d.]+ a ([\d.]+)"), "orbite_dietro": num(r"orbite (-?[\d.]+)"),
           "nuca_spianata": "spianata" in said}
    gt = np.load(rese / "vero.npz"); T = R.Truth(gt); V = R.B.normalize(gt["v"].astype(np.float64)); det = detector(str(task))
    # inquadratura del viso, dalla mesh vera
    _, q, _ = marks(det, V, gt["f"], 0, 0.0, 0.95)
    q = q[np.isfinite(q[:, 0])]; cy = float(q[:, 1].mean()); zoom = float(0.6 / np.ptp(q[:, 1]))
    true = {y: marks(det, V, gt["f"], y, cy, zoom) for y in (0, -20, 20)}
    v0, f0 = R.read_bin(d / "mesh_prima.bin"); tr = T.align(v0, f0); ims = [true[0][2]]
    for n in ("prima", "viso"):
        v, f = R.read_bin(d / f"mesh_{n}.bin"); m = T.measure(v, f, tr); v = tr(v); e, em = [], []
        for y, (g, _, _) in true.items():
            p, _, im = marks(det, v, f, y, cy, zoom)
            if y == 0:
                ims.append(im)
            if p is None or g is None:
                continue
            x = 100 * np.linalg.norm(onto(p, g) - g, axis=1) / np.ptp(g[:, 0]); e.append(x.mean()); em.append(x[MOUTH].mean())
        out[n] = {"lineamenti": round(float(np.mean(e)), 2) if e else None, "bocca": round(float(np.mean(em)), 2) if e else None, "viste": len(e),
                  **{k: m[k] for k in ("davanti_chamfer", "davanti_f1", "davanti_normali", "f1")}}
    print(d.name, json.dumps(out), flush=True)
    from PIL import Image
    back = [np.asarray(Image.open(d / f"dietro_{k}.png").convert("RGB").resize((640, 640))) for k in ("prima", "dopo") if (d / f"dietro_{k}.png").exists()]
    Image.fromarray(np.hstack(ims + back)).resize((320 * (len(ims) + len(back)), 320)).save(d / "confronto.png")
    (d / "viso.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = sys.argv
    main(Path(a[1]), Path(a[2]), Path(a[3]), Path(a[4]), Path(a[5]), a[6], Path(a[7]) if len(a) > 7 else None)
