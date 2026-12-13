"""Banco dei volti: misura il viso, non la scena.

Per la scena di gruppo (render_gruppo.py) e un latente di TripoSG già generato (bench_triposg.py):
  base     la forma di TripoSG com'è
  rilievo  la stessa forma con il davanti dei visi portato sui 478 punti di MediaPipe (volti.py)
Misure (dopo un solo allineamento di tutta la scena alla mesh vera):
  scena    le misure solite del banco (chamfer, F-score, normali) su tutto
  visi     per ogni viso, solo dentro il contorno del viso e sulla parte vista dalla camera:
             err   distanza media in % della larghezza del viso (più basso = meglio)
             f2/f4 F-score: % entro il 2% / 4% della larghezza del viso (più alto = meglio)
             nor   coerenza delle normali (1 = stesse pieghe: naso, occhi, bocca)
Salva anche le immagini dei visi (vero / base / rilievo) per guardarli.

Uso: python bench_volti.py <cartella TripoSG> <rese/gruppo> <latente.npy> <uscita> [<mesh base .ply>]
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_triposg as B  # noqa: E402
import volti  # noqa: E402


def read_ply(p):
    from detailgen3d_refine import read_ply as r
    return r(p)


def project(P, x):
    h = np.c_[x, np.ones(len(x))] @ P.T
    return h[:, :2] / h[:, 2:], h[:, 2]


def visible(uv, dep, size, tol):
    """Punti visti dalla camera: profondità entro tol dalla più vicina nello stesso pixel (griglia a 2 px)."""
    k = 2
    i = np.clip((uv[:, 0] / k).astype(int), 0, size // k - 1); j = np.clip((uv[:, 1] / k).astype(int), 0, size // k - 1)
    Z = np.full((size // k) ** 2, np.inf)
    np.minimum.at(Z, j * (size // k) + i, dep)
    return dep <= Z[j * (size // k) + i] + tol


def face_metrics(Pp, Pn, Gp, Gn, P, size, ovals):
    """Misure dentro ogni contorno di viso (pixel) sulle parti viste. Pp/Gp: punti forma/vera nello spazio vero."""
    from scipy.spatial import cKDTree
    uvP, dP = project(P, Pp); uvG, dG = project(P, Gp)
    scale = float(np.ptp(Gp, 0).max())
    visP = visible(uvP, dP, size, 0.01 * scale); visG = visible(uvG, dG, size, 0.01 * scale)
    tP, tG = cKDTree(Pp), cKDTree(Gp)
    out = []
    for ov in ovals:
        inP = volti._in_poly(uvP[:, 0], uvP[:, 1], ov) & visP
        inG = volti._in_poly(uvG[:, 0], uvG[:, 1], ov) & visG
        width = float(np.ptp(Gp[inG, 0]))
        dp, jp = tG.query(Pp[inP], workers=-1); dg, jg = tP.query(Gp[inG], workers=-1)
        r = {"err": round(100 * (dp.mean() + dg.mean()) / 2 / width, 2)}
        for tau, key in ((0.02, "f2"), (0.04, "f4")):
            pr, rc = float((dp < tau * width).mean()), float((dg < tau * width).mean())
            r[key] = round(100 * 2 * pr * rc / max(pr + rc, 1e-9), 1)
        n1 = np.abs((Pn[inP] * Gn[jp]).sum(1)).mean(); n2 = np.abs((Gn[inG] * Pn[jg]).sum(1)).mean()
        r["nor"] = round(float((n1 + n2) / 2), 3)
        r["punti"] = [int(inP.sum()), int(inG.sum())]
        out.append(r)
    return out


def shade(v, f, P, box, size=360):
    """Immagine grigia della mesh vista dalla camera della foto, ritagliata sul riquadro (u0, v0, u1, v1)."""
    uv, dep = project(P, v)
    u0, v0, u1, v1 = box
    sx = size / (u1 - u0)
    X = (uv[:, 0] - u0) * sx; Y = (uv[:, 1] - v0) * sx
    img = np.ones((size, size)); zb = np.full((size, size), np.inf)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = np.cross(b - a, c - a); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    L = np.array([-0.4, 0.5, 0.75]); L /= np.linalg.norm(L)
    lit = np.abs(n @ L) * 0.8 + 0.15  # il verso delle facce cambia fra mesh: luce su entrambe le facce
    keep = np.nonzero((X[f].max(1) >= 0) & (X[f].min(1) < size) & (Y[f].max(1) >= 0) & (Y[f].min(1) < size))[0]
    for t in keep:
        xs, ys, ds = X[f[t]], Y[f[t]], dep[f[t]]
        x0, x1 = max(int(xs.min()), 0), min(int(np.ceil(xs.max())), size - 1)
        y0, y1 = max(int(ys.min()), 0), min(int(np.ceil(ys.max())), size - 1)
        if x1 < x0 or y1 < y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        d = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
        if abs(d) < 1e-12:
            continue
        w0 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / d
        w1 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / d
        w2 = 1 - w0 - w1
        m = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not m.any():
            continue
        z = w0 * ds[0] + w1 * ds[1] + w2 * ds[2]
        sub = zb[y0:y1 + 1, x0:x1 + 1]
        upd = m & (z < sub)
        sub[upd] = z[upd]
        img[y0:y1 + 1, x0:x1 + 1][upd] = lit[t]
    return (img * 255).astype(np.uint8)


def main(sgdir, rdir, latp, out, base_ply=None):
    out.mkdir(parents=True, exist_ok=True)
    gt = np.load(rdir / "vero.npz")
    P = gt["P"]
    rgba = np.asarray(Image.open(rdir / "foto.png").convert("RGBA"))
    size = rgba.shape[1]
    alpha = rgba[..., 3]
    rgb = (rgba[..., :3] * (alpha[..., None] / 255.0) + 255 * (1 - alpha[..., None] / 255.0)).astype(np.uint8)

    det = volti.landmarker(sys_task())
    faces = volti.find_faces(det, rgb)
    B.log(f"visi trovati: {len(faces)}")
    lms = [p for p in (volti.face_points(det, rgb, fc) for fc in faces) if p is not None]
    ovals = [L[volti.OVAL, :2] for L in lms]
    eng = B.Engine(sgdir)
    fld = out / "campo.npy"
    if fld.exists():
        F = np.load(fld)
    else:
        eng.surface(np.load(latp), keep_field=True)
        F = eng.last_field
        np.save(fld, F)
    b = float(eng.meta.get("bounds", 1.005))
    inside_neg = not eng.meta.get("inside_positive", True)

    def mesh(Fx):
        from skimage import measure
        v, f, _, _ = measure.marching_cubes(Fx, 0.0)
        v = (v / (Fx.shape[0] - 1) * 2 * b - b).astype(np.float32)
        return v, (f[:, ::-1] if inside_neg else f).astype(np.int32)

    v0, f0 = mesh(F)
    B.save_ply(out / "base.ply", v0, f0)
    B.log(f"forma base: {len(v0)} vertici")


    F1, notes = volti.relief_grid(F, b, lms, alpha, inside_neg)
    for n in notes:
        B.log(n)
    v1, f1 = mesh(F1)
    B.save_ply(out / "rilievo.ply", v1, f1)
    forms = {"base": (v0, f0), "rilievo": (v1, f1)}

    # un allineamento solo (sulla forma base), lo stesso per le due forme
    G, Gn = B.sample_surface(gt["v"], gt["f"], 400_000, 2)
    res = {}
    T = None
    for name, (vv, ff) in forms.items():
        Pp, Pn = B.sample_surface(vv, ff, 400_000, 1)
        if T is None:
            # prima i riquadri (scala e centro), poi ICP con scala
            s0 = float(np.ptp(G, 0).max() / np.ptp(Pp, 0).max())
            t0 = (G.min(0) + G.max(0)) / 2 - s0 * (Pp.min(0) + Pp.max(0)) / 2
            _, (R, t, s) = B.icp_sim(s0 * Pp + t0, G, iters=50)
            T = (R, s * R @ t0 + t, s * s0)
        R, t, s = T
        Pa = s * Pp @ R.T + t; Pna = Pn @ R.T
        res[name] = {"visi": face_metrics(Pa, Pna, G, Gn, P, size, ovals)}
        B.log(f"{name}: {res[name]}")
        # immagini dei visi
        va = s * vv @ R.T + t
        for k, ov in enumerate(ovals):
            c = ov.mean(0); w = float(np.ptp(ov[:, 0])) * 0.75
            box = (c[0] - w, c[1] - w, c[0] + w, c[1] + w)
            Image.fromarray(shade(va, ff, P, box)).save(out / f"viso{k}_{name}.png")
            if name == "base":
                Image.fromarray(shade(gt["v"], gt["f"], P, box)).save(out / f"viso{k}_vero.png")
    # tavola di confronto: righe = visi, colonne = vero / base / rilievo
    tiles = [[Image.open(out / f"viso{k}_{n}.png") for n in ("vero", "base", "rilievo")] for k in range(len(ovals))]
    if tiles:
        W = 360
        board = Image.new("L", (3 * W, len(tiles) * W), 255)
        for r, row in enumerate(tiles):
            for c, im in enumerate(row):
                board.paste(im, (c * W, r * W))
        board.save(out / "confronto_visi.png")
    res["note"] = notes
    (out / "volti.json").write_text(json.dumps(res, indent=1))
    return res


def sys_task():
    import os
    return os.environ.get("FOTO3D_FACE_TASK", "face_landmarker.task")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5] if len(sys.argv) > 5 else None)
