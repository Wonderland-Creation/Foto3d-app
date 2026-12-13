"""Banco dell'innesto: la forma di gruppo con le teste generate da sole rimesse al loro posto, misurata sui visi.

Uso: python bench_innesto.py <sg> <rese> <campo di gruppo .npy> <cartella latenti> <uscita> [vero|viso]
I latenti delle teste: <cartella>/testa-k__alta__latente.npy (ritaglio «vero») o testa-k_viso__alta__latente.npy
(ritaglio dal viso trovato; il riquadro è in <cartella>/testa-k_ritaglio.json).
Misure: (a) allineamento unico su tutta la scena, come bench_volti; (b) per testa, forma ritagliata e allineata da sola,
come misura_testa (confronto equo con la testa generata da sola).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_triposg as B  # noqa: E402
import bench_volti as BV  # noqa: E402
import innesto as IN  # noqa: E402
import volti  # noqa: E402


def field_of(eng, lat_path: Path, cache: Path):
    if cache.exists():
        return np.load(cache).astype(np.float32)
    eng.surface(np.load(lat_path), keep_field=True)
    F = eng.last_field.astype(np.float32)
    np.save(cache, F.astype(np.float16))
    return F


def make_query(eng, lat):
    """il decoder della testa come funzione dei punti (coordinate del banco), per interrogarlo nei punti esatti"""
    ort = eng.ort
    names = eng.meta.get("memory_names") or ["mem0"]
    s_lat = ort.InferenceSession(str(eng.d / "vae_latents.onnx"), eng.so)
    mm = dict(zip(names, s_lat.run(None, {"latents": lat})))
    del s_lat
    s_q = ort.InferenceSession(str(eng.d / "vae_query.onnx"), eng.so)
    chunk = int(os.environ.get("FOTO3D_BENCH_BLOCCO", "65536"))

    def q(P):
        out = np.empty(len(P), np.float32)
        for s0 in range(0, len(P), chunk):
            out[s0:s0 + chunk] = s_q.run(None, {"points": P[None, s0:s0 + chunk].astype(np.float32), **mm})[0].reshape(-1)
        return out
    return q


def per_head(v, f, rese, k, ovals_all, P, size):
    """forma ritagliata attorno alla testa k (già allineata alla scena) e riallineata da sola"""
    hv = np.load(rese / f"testa-{k}" / "vero.npz")
    lo, hi = hv["v"].min(0), hv["v"].max(0)
    pad = 0.1 * (hi - lo)
    keep = np.all((v >= lo - pad) & (v <= hi + pad), 1)
    fk = f[keep[f].all(1)]
    G, Gn = B.sample_surface(hv["v"], hv["f"], 400_000, 2)
    Pp, Pn = B.sample_surface(v, fk, 400_000, 1)
    _, (R, t, s) = B.icp_sim(Pp, G, iters=50)
    box = hv["box"]
    ov = [o for o in ovals_all if box[0] < o[:, 0].mean() < box[2]][0]
    return BV.face_metrics(s * Pp @ R.T + t, Pn @ R.T, G, Gn, P, size, [ov])[0], (R, t, s)


def main(sgdir, rese, campo, latdir, out, mode="vero"):
    out.mkdir(parents=True, exist_ok=True)
    eng = B.Engine(sgdir)
    b = float(eng.meta.get("bounds", 1.005))
    grp = np.load(rese / "gruppo" / "vero.npz")
    P = grp["P"]
    rgba = np.asarray(Image.open(rese / "gruppo" / "foto.png").convert("RGBA"))
    size = rgba.shape[1]
    alpha = rgba[..., 3]
    rgb = (rgba[..., :3] * (alpha[..., None] / 255.0) + 255 * (1 - alpha[..., None] / 255.0)).astype(np.uint8)
    det = volti.landmarker(os.environ.get("FOTO3D_FACE_TASK", "face_landmarker.task"))
    lms = [p for p in (volti.face_points(det, rgb, fc) for fc in volti.find_faces(det, rgb)) if p is not None]
    ovals = [L[volti.OVAL, :2] for L in lms]
    Fg = np.load(campo).astype(np.float32)
    F = Fg.copy()
    pose = {}
    for k in range(3):
        tag = f"testa-{k}" if mode == "vero" else f"testa-{k}_viso"
        lat = latdir / f"{tag}__alta__latente.npy"
        if not lat.exists():
            B.log(f"{tag}: manca il latente, salto")
            continue
        if mode == "vero":
            crop = [int(x) for x in np.load(rese / f"testa-{k}" / "vero.npz")["box"]]
        else:
            crop = json.loads((latdir / f"testa-{k}_ritaglio.json").read_text())["viso"]
        im = Image.fromarray(rgba).crop(tuple(crop))
        Fs = field_of(eng, lat, out / f"{tag}_campo16.npy")
        B.log(f"{tag}: ritaglio {crop}")
        exact = make_query(eng, np.load(lat)) if os.environ.get("FOTO3D_INNESTO_ESATTO") else None
        F, (R, t, s) = IN.graft(F, Fs, b, alpha, crop, np.asarray(im)[..., 3], log=B.log, query=exact,
                                icp=os.environ.get("FOTO3D_INNESTO_POSA", "icp") != "foto",
                                rotate=os.environ.get("FOTO3D_INNESTO_POSA", "icp") == "icp")
        pose[tag] = {"R": R.tolist(), "t": np.asarray(t).tolist(), "scala": s}
    forms = {"base": IN.mesh(Fg, b), "innesto": IN.mesh(F, b)}
    B.save_ply(out / "innesto.ply", *forms["innesto"])
    G, Gn = B.sample_surface(grp["v"], grp["f"], 400_000, 2)
    res = {"posa": pose}
    T = None
    for name, (vv, ff) in forms.items():
        Pp, Pn = B.sample_surface(vv, ff, 400_000, 1)
        if T is None:
            s0 = float(np.ptp(G, 0).max() / np.ptp(Pp, 0).max())
            t0 = (G.min(0) + G.max(0)) / 2 - s0 * (Pp.min(0) + Pp.max(0)) / 2
            _, (R, t, s) = B.icp_sim(s0 * Pp + t0, G, iters=50)
            T = (R, s * R @ t0 + t, s * s0)
        R, t, s = T
        va = s * vv @ R.T + t
        res[name] = {"scena": BV.face_metrics(s * Pp @ R.T + t, Pn @ R.T, G, Gn, P, size, ovals),
                     "testa": {}}
        for k in range(3):
            m, (R2, t2, s2) = per_head(va, ff, rese, k, ovals, P, size)
            res[name]["testa"][f"testa-{k}"] = m
            box = np.load(rese / f"testa-{k}" / "vero.npz")["box"]
            ov = [o for o in ovals if box[0] < o[:, 0].mean() < box[2]][0]
            c = ov.mean(0); w = float(np.ptp(ov[:, 0])) * 0.75
            bx = (c[0] - w, c[1] - w, c[0] + w, c[1] + w)
            Image.fromarray(BV.shade(s2 * va @ R2.T + t2, ff, P, bx)).save(out / f"testa-{k}_{name}.png")
            if name == "base":
                hv = np.load(rese / f"testa-{k}" / "vero.npz")
                Image.fromarray(BV.shade(hv["v"], hv["f"], P, bx)).save(out / f"testa-{k}_vero.png")
        B.log(f"{name}: {res[name]}")
        # vista della scena intera
        Image.fromarray(BV.shade(va, ff, P, (0, 0, size, size), size=720)).save(out / f"scena_{name}.png")
    W = 360
    board = Image.new("L", (3 * W, 3 * W), 255)
    for r in range(3):
        for c, n in enumerate(("vero", "base", "innesto")):
            p = out / f"testa-{r}_{n}.png"
            if p.exists():
                board.paste(Image.open(p), (c * W, r * W))
    board.save(out / "confronto_innesto.png")
    (out / "innesto.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    a = sys.argv
    main(Path(a[1]), Path(a[2]), Path(a[3]), Path(a[4]), Path(a[5]), a[6] if len(a) > 6 else "vero")
