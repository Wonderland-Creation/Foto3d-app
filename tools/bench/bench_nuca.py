"""Banco della nuca: il secondo viso che TripoSG a volte rifà dietro la testa, trovato e tolto col codice vero dell'app (cli/BancoNuca.kt).

  1. la nuca di una forma vera, per i falsi allarmi (<forma> = latente .npy, o campo16.npz della release «banco-rilievo»);
  2. sulla stessa forma stampa dietro il rilievo del davanti a tre forze, la fa pulire e misura quanto la superficie torna quella vera.
Uso: python bench_nuca.py <rese/oggetto> <forma> <reti> <face_landmarker.task> <lavoro> "<java -cp … BancoNucaKt>" [cartella di TripoSG, per i latenti]
"""
import math
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_rilievo as R  # noqa: E402
from rileva import detector, points  # noqa: E402

S = 700


def prepare(rese: Path, field: Path, nets: Path, task, d: Path, sg=None):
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


def view(d):
    """vista.txt più l'inquadratura della foto (ox, oy, s)"""
    k = [int(x) for x in (d / "foto.txt").read_text().split()]
    return np.array([float(x) for x in (d / "vista.txt").read_text().split()] + [k[1] - (k[5] - k[3]) / 2, k[2] - (k[5] - k[4]) / 2, k[5] / k[0]])


def depth(v, f, back):
    """altezza della superficie vista da davanti o da dietro (non specchiata), griglia S×S su [-0.55, 0.55]"""
    _, P = raster(v, f, 180 if back else 0, S, 1 / 1.1, 0.0, 0.0)
    P = P[..., 2]
    return -P[:, ::-1] if back else P


def stamp(d, name, k, out):
    """sulla nuca di una forma buona il rilievo del suo stesso davanti (occhi, occhiali, naso), come fa a volte TripoSG: la nuca di partenza è la verità"""
    v, f = R.read_bin(d / f"mesh_{name}.bin")
    a = view(d); pts = np.fromfile(d / "viso.f32", "<f4").reshape(-1, 3)[:468]
    c, sc = (v.min(0) + v.max(0)) / 2, np.ptp(v, axis=0).max(); q = (v - c) / sc
    unit = 1 / abs(a[4]) / a[12]; w = np.ptp(pts[:, 0]) * unit / sc
    # centro del viso nel modello (y, z dell'app = x, y di TripoSG), camera quasi dritta
    dy, hx, hy = a[1], a[2], a[3]; h = ((pts[:, 0].mean() - a[10]) / a[12] - a[5]) / a[4]; z = ((pts[:, 1].mean() - a[11]) / a[12] - a[7]) / a[6]
    F, B = depth(q, f, False), depth(q, f, True); ny = hy * h + dy * 0.0; cx, cy = (ny - c[0]) / sc, (z - c[1]) / sc
    n = lambda x: (x / 1.1 + 0.5) * S  # noqa: E731
    yy, xx = np.mgrid[0:S, 0:S]; X, Y = ((xx + .5) / S - .5) * 1.1, (.5 - (yy + .5) / S) * 1.1
    r = np.hypot((X - cx) / (0.62 * w), (Y - cy) / (0.75 * w)); m = np.isfinite(F).astype(float); s = 0.3 * w / 1.1 * S
    hp = np.where(m > 0, F, 0); low = gaussian_filter(hp, s) / np.maximum(gaussian_filter(m, s), 1e-3); rel = np.where(m > 0, F - low, 0) * np.clip((1.25 - r) / 0.25, 0, 1)
    P = np.stack([(0.5 - q[:, 1] / 1.1) * S - .5, n(q[:, 0]) - .5]); bz = map_coordinates(np.nan_to_num(B, nan=9.), P, order=1, mode="nearest")
    on = np.abs(-q[:, 2] - bz) < 0.02; add = map_coordinates(rel, P, order=1, mode="nearest") * on * k
    o = v.copy(); o[:, 2] -= add * sc
    R.write_bin(d / f"mesh_{out}.bin", o.astype(np.float32), f)


def normals(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); o = np.zeros_like(v, dtype=float)
    for k in range(3):
        np.add.at(o, f[:, k], n)
    return o / np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-12)


def main(rese, field, nets, task, d, cmd, sg=None):
    if not (d / "campo.txt").exists():
        prepare(rese, field, nets, task, d, sg)

    def run(*more):
        r = subprocess.run(shlex.split(cmd) + [str(d), f"{sys.executable} {Path(__file__).resolve().parent / 'rileva.py'} {task}", *more], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(r.stderr[-1500:])
        print(d.name, r.stdout.strip(), flush=True)
    run()
    g, t = R.read_bin(d / "mesh_prima.bin"); ng = normals(g, t)
    for k in (0.3, 0.6, 1.0):
        n = f"finta{k}"; (d / f"mesh_{n}_pulita.bin").unlink(missing_ok=True); stamp(d, "prima", k, n); run(n)
        if not (d / f"mesh_{n}_pulita.bin").exists():
            continue
        a, c = R.read_bin(d / f"mesh_{n}.bin")[0], R.read_bin(d / f"mesh_{n}_pulita.bin")[0]; on = np.abs(a - c).max(1) > 1e-5
        off = [np.degrees(np.arccos(np.clip((normals(x, t) * ng).sum(1)[on], -1, 1))).mean() for x in (a, c)]
        print(f"{d.name} {n}: superficie storta rispetto alla nuca vera {off[0]:.1f}° → {off[1]:.1f}°", flush=True)


if __name__ == "__main__":
    a = sys.argv
    main(Path(a[1]), Path(a[2]), Path(a[3]), Path(a[4]), Path(a[5]), a[6], Path(a[7]) if len(a) > 7 else None)
