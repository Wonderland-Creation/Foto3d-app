"""Banco di prova Foto3D — 2) TripoSG su foto di oggetti veri, misurato contro la mesh vera.

Per ogni oggetto reso da render.py (foto + mesh vera) e per ogni configurazione del motore:
  - prepara la foto come l'app (fondo bianco, soggetto centrato con margine 10% per lato, 256 px, centro 224 px);
  - genera la forma con lo stesso ciclo dell'app (stesso rumore per tutte le configurazioni: si confronta il motore,
    non la fortuna del seme);
  - estrae la superficie su griglia 385 (fitta solo vicino alla superficie, come l'app);
  - riallinea alla mesh vera (ICP con scala: una foto sola non dice la profondità assoluta) e misura:
      chamfer   distanza media fra le due superfici, in % del lato del riquadro (più basso = meglio)
      f05/f1/f2 F-score: % di superficie entro 0,5% / 1% / 2% del lato (più alto = meglio; f05 = dettaglio fine)
      normali   coerenza delle normali (1 = stesse pieghe e stessi piani; sensibile ai dettagli scolpiti)

Configurazioni (FOTO3D_BENCH_CONF, separate da virgola), nome = livello:passi:guida:gettoni
  alta_vecchia   = q8:30:0.6:2048   (l'«Alta» di prima)
  alta           = q8n:30:0.6:2048  (l'«Alta» dell'app: 30 passi, 8 bit veloce)
  alta_ufficiale = q8n:50:1:2048    (la nuova «Alta», impostazioni ufficiali; q8 se l'8 bit veloce non c'è)
  fp32_ufficiale = fp32:50:1:2048   (il motore originale a piena precisione: il tetto raggiungibile senza modifiche)

  <conf>@<seme>  = stessa configurazione con un altro rumore di partenza (es. «alta@2»): serve a vedere quanto cambia
                   la forma da un seme all'altro e se il voto dell'app sa scegliere quella giusta
  <conf>^6-9     = ferma dopo 6 e dopo 9 passi e tiene la stima della forma finale a quel punto (risultati <conf>^6 e
                   <conf>^9): serve a vedere se il seme migliore si riconosce già dopo pochi passi
  <conf>+dg      = la forma di <conf> rifinita con DetailGen3D (mesh + foto → dettaglio), vedi detailgen3d_refine.py

Uso: python bench_triposg.py <cartella TripoSG> <cartella dei rendering> <cartella risultati> [oggetto]
"""
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

T0 = time.time()
PRESETS = {
    "alta_vecchia": "q8:30:0.6:2048",
    "alta": "q8n:30:0.6:2048",
    "alta_ufficiale": "q8n:50:1:2048",
    "fp32_ufficiale": "fp32:50:1:2048",
    "q4_ufficiale": "q4:50:1:2048",
}
FILES = {"fp32": "transformer_fp32.onnx", "q16": "transformer_q16.onnx", "q8": "transformer_q8.onnx",
         "q8n": "transformer_q8n.onnx", "q4": "transformer.onnx"}
RES = int(os.environ.get("FOTO3D_BENCH_RES", "385"))
NPTS = int(os.environ.get("FOTO3D_BENCH_PUNTI", "100000"))
CHUNK = int(os.environ.get("FOTO3D_BENCH_BLOCCO", "65536"))


def log(m):
    print(f"[banco {int(time.time() - T0)}s] {m}", flush=True)


# ------------------------------------------------------------------ foto come nell'app
def prep_photo(png: Path, meta: dict) -> np.ndarray:
    from PIL import Image
    im = Image.open(png).convert("RGBA")
    a = np.asarray(im)[..., 3]
    ys, xs = np.nonzero(a > 8)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    side = max(x1 - x0, y1 - y0)
    full = int(round(side / 0.8))  # 10% di margine per lato
    canvas = Image.new("RGBA", (full, full), (255, 255, 255, 255))
    crop = im.crop((x0, y0, x1, y1))
    bg = Image.new("RGBA", crop.size, (255, 255, 255, 255))
    bg.alpha_composite(crop)
    canvas.paste(bg, ((full - (x1 - x0)) // 2, (full - (y1 - y0)) // 2))
    rgb = np.asarray(canvas.convert("RGB").resize((256, 256), Image.BICUBIC)).astype(np.float32) / 255
    imm = meta.get("image", {})
    crop_px = int((imm.get("size") or [224])[0])
    mean = np.array(imm.get("mean") or [0.485, 0.456, 0.406], np.float32)
    std = np.array(imm.get("std") or [0.229, 0.224, 0.225], np.float32)
    off = (256 - crop_px) // 2
    x = (rgb[off:off + crop_px, off:off + crop_px] - mean) / std
    return x.transpose(2, 0, 1)[None].astype(np.float32)


# ------------------------------------------------------------------ motore
class Engine:
    def __init__(self, d: Path):
        import onnxruntime as ort
        self.ort = ort
        self.d = d
        self.meta = json.loads((d / "meta.json").read_text())
        self.so = ort.SessionOptions()
        self.so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    def has(self, tier):
        f = self.d / FILES[tier]
        return f.exists() and (Path(str(f) + ".data").exists() or any(self.d.glob(FILES[tier].replace(".onnx", ".part*"))))

    def encode(self, pv):
        s = self.ort.InferenceSession(str(self.d / "image_encoder.onnx"), self.so)
        c = s.run(None, {"pixel_values": pv})[0]
        del s
        gc.collect()
        return c

    def sample(self, cond, tier, steps, cfg_frac, tokens, seed=1234, stops=()):
        m = self.meta
        S = m["schedule"].get(str(steps))
        if S is None:
            raise RuntimeError(f"nessuno schema a {steps} passi")
        C = int(m["latent_channels"])
        sign = float(m.get("step_sign", 1.0))
        g = float(m.get("guidance", 7.0))
        n_cfg = max(1, math.ceil(steps * cfg_frac))
        x = np.random.default_rng(seed).standard_normal((1, tokens, C)).astype(np.float32)
        c0 = np.zeros_like(cond)
        sess = self.ort.InferenceSession(str(self.d / FILES[tier]), self.so)
        t1 = time.time()
        early = {}
        for i in range(steps):
            tt = np.array([S["timesteps"][i]], np.float32)
            vc = sess.run(None, {"latents": x, "timestep": tt, "cond": cond})[0]
            if i < n_cfg:
                vu = sess.run(None, {"latents": x, "timestep": tt, "cond": c0})[0]
                v = vu + g * (vc - vu)
            else:
                v = vc
            x = x + sign * (S["sigmas"][i] - S["sigmas"][i + 1]) * v
            if i + 1 in stops:  # stima della forma finale da qui (come TripoSgEngine.screen)
                early[i + 1] = (x + sign * S["sigmas"][i + 1] * v, time.time() - t1)
                if i + 1 == max(stops):
                    break
            if i % 10 == 0:
                log(f"  passo {i + 1}/{steps}")
        sec = time.time() - t1
        del sess
        gc.collect()
        return (early if stops else x), sec

    def surface(self, lat, res=RES, keep_field=False):
        """griglia fitta solo vicino alla superficie: grossa a 97, poi res nelle celle attraversate"""
        from skimage import measure
        ort = self.ort
        names = self.meta.get("memory_names") or ["mem0"]
        b = float(self.meta.get("bounds", 1.005))
        s_lat = ort.InferenceSession(str(self.d / "vae_latents.onnx"), self.so)
        mm = dict(zip(names, s_lat.run(None, {"latents": lat})))
        del s_lat
        s_q = ort.InferenceSession(str(self.d / "vae_query.onnx"), self.so)

        def q(P):
            out = np.empty(len(P), np.float32)
            for s0 in range(0, len(P), CHUNK):
                out[s0:s0 + CHUNK] = s_q.run(None, {"points": P[None, s0:s0 + CHUNK].astype(np.float32), **mm})[0].reshape(-1)
            return out

        rc = 97
        k = (res - 1) // (rc - 1)
        gc_ = np.linspace(-b, b, rc, dtype=np.float32)
        Pc = np.stack(np.meshgrid(gc_, gc_, gc_, indexing="ij"), -1).reshape(-1, 3)
        Fc = q(Pc).reshape(rc, rc, rc)
        log(f"  campo grosso: min {Fc.min():.3f} max {Fc.max():.3f}, positivo {100 * (Fc > 0).mean():.1f}%")
        # celle grosse attraversate dalla superficie (più un bordo di una cella)
        sgn = Fc > 0
        cell = np.zeros((rc - 1,) * 3, bool)
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    cell |= sgn[dx:rc - 1 + dx, dy:rc - 1 + dy, dz:rc - 1 + dz] != sgn[:-1, :-1, :-1]
        from scipy import ndimage
        cell = ndimage.binary_dilation(cell, iterations=1)
        # griglia fine: fuori dalla fascia vale il valore grosso (il segno è giusto, la superficie non passa di lì)
        F = ndimage.zoom(Fc, (res - 1) / (rc - 1), order=1)[:res, :res, :res].astype(np.float32)
        idx = np.argwhere(cell)
        fine = np.zeros((res,) * 3, bool)
        for (i, j, l) in idx:
            fine[i * k:(i + 1) * k + 1, j * k:(j + 1) * k + 1, l * k:(l + 1) * k + 1] = True
        pts = np.argwhere(fine)
        gl = np.linspace(-b, b, res, dtype=np.float32)
        F[fine] = q(gl[pts])
        del s_q
        gc.collect()
        if keep_field:
            self.last_field = F
        v, f, _, _ = measure.marching_cubes(F, 0.0)
        v = (v / (res - 1) * 2 * b - b).astype(np.float32)
        # verso delle facce: skimage le gira verso i valori più alti, devono guardare fuori (il segno «dentro» dipende dalla conversione)
        if self.meta.get("inside_positive", True):
            f = f[:, ::-1]
        return v, f.astype(np.int32), int(len(pts))


# ------------------------------------------------------------------ misure
def sample_surface(v, f, n, seed=0):
    rng = np.random.default_rng(seed)
    a, b_, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cr = np.cross(b_ - a, c - a)
    area = np.linalg.norm(cr, axis=1)
    fi = rng.choice(len(f), n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    p = (1 - s)[:, None] * a[fi] + (s * (1 - r2))[:, None] * b_[fi] + (s * r2)[:, None] * c[fi]
    nr = cr[fi] / np.maximum(area[fi], 1e-12)[:, None]
    return p.astype(np.float64), nr.astype(np.float64)


def normalize(p):
    lo, hi = p.min(0), p.max(0)
    return (p - (lo + hi) / 2) / float((hi - lo).max())


def icp_sim(src, dst, iters=40):
    """src → dst: rotazione, traslazione e scala uniforme (Umeyama), corrispondenze reciproche più vicine, 90% migliori"""
    from scipy.spatial import cKDTree
    tree = cKDTree(dst)
    R, t, s = np.eye(3), np.zeros(3), 1.0
    cur = src.copy()
    for _ in range(iters):
        d, j = tree.query(cur, workers=-1)
        keep = d <= np.quantile(d, 0.9)
        A, B = cur[keep], dst[j[keep]]
        ma, mb = A.mean(0), B.mean(0)
        A0, B0 = A - ma, B - mb
        U, S, Vt = np.linalg.svd(B0.T @ A0 / len(A))
        D = np.eye(3)
        D[2, 2] = np.sign(np.linalg.det(U @ Vt))
        Ri = U @ D @ Vt
        si = float((S * np.diag(D)).sum() / (A0 ** 2).sum(1).mean())
        ti = mb - si * Ri @ ma
        cur = si * cur @ Ri.T + ti
        R, t, s = Ri @ R, si * Ri @ t + ti, si * s
    return cur, (R, t, s)


def yaw_start(P, G):
    """Da che lato guarda la forma: il motore può girare l'oggetto attorno alla verticale (Y). Si prova l'allineamento
    da 8 angoli su pochi punti e si tiene il migliore; se vince 0 (busti e statue visti da davanti) non cambia niente."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(3)
    p, g = P[rng.choice(len(P), 4000, replace=False)], G[rng.choice(len(G), 4000, replace=False)]
    tg = cKDTree(g)
    best = None
    for k in range(8):
        a = k * math.pi / 4
        Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        q, _ = icp_sim(p @ Ry.T, g, 15)
        e = float(tg.query(q)[0].mean() + cKDTree(q).query(g)[0].mean())
        if best is None or e < best[0] * 0.97:  # a parità resta il primo (0 gradi)
            best = (e, Ry)
    return best[1]


def metrics(pred_v, pred_f, gt_v, gt_f):
    from scipy.spatial import cKDTree
    P, Pn = sample_surface(pred_v, pred_f, NPTS, 1)
    G, Gn = sample_surface(gt_v, gt_f, NPTS, 2)
    G = normalize(G)
    lo, hi = P.min(0), P.max(0)
    c, sc = (lo + hi) / 2, float((hi - lo).max())
    P = (P - c) / sc
    Ry = yaw_start(P, G)
    P, Pn = P @ Ry.T, Pn @ Ry.T
    P2, (R, _, _) = icp_sim(P, G)
    Pn2 = Pn @ R.T
    dp, jp = cKDTree(G).query(P2, workers=-1)
    dg, jg = cKDTree(P2).query(G, workers=-1)
    out = {"chamfer": round(float((dp.mean() + dg.mean()) / 2 * 100), 3)}
    for tau, key in ((0.005, "f05"), (0.01, "f1"), (0.02, "f2")):
        pr, rc = float((dp < tau).mean()), float((dg < tau).mean())
        out[key] = round(100 * 2 * pr * rc / max(pr + rc, 1e-9), 2)
    nc1 = np.abs((Pn2 * Gn[jp]).sum(1)).mean()
    nc2 = np.abs((Gn * Pn2[jg]).sum(1)).mean()
    out["normali"] = round(float((nc1 + nc2) / 2), 4)
    return out


def save_ply(path, v, f):
    with open(path, "wb") as fh:
        fh.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\nproperty float x\nproperty float y\n"
                 f"property float z\nelement face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n".encode())
        fh.write(v.astype("<f4").tobytes())
        rec = np.empty(len(f), dtype=[("n", "u1"), ("i", "<i4", (3,))])
        rec["n"] = 3
        rec["i"] = f
        fh.write(rec.tobytes())


def main(sgdir: Path, renders: Path, outdir: Path, only: str | None):
    eng = Engine(sgdir)
    confs = [c.strip() for c in os.environ.get("FOTO3D_BENCH_CONF", "alta_vecchia,alta_ufficiale").split(",") if c.strip()]
    seed = int(os.environ.get("FOTO3D_BENCH_SEME", "1234"))
    outdir.mkdir(parents=True, exist_ok=True)
    objs = sorted(p.name for p in renders.iterdir() if (p / "foto.png").exists())
    if only:
        objs = [o for o in objs if o == only]
    results = {}
    for o in objs:
        gt = np.load(renders / o / "vero.npz")
        pv = prep_photo(renders / o / "foto.png", eng.meta)
        cond = eng.encode(pv)
        results[o] = {}
        for cname in confs:
            if cname.endswith("+dg"):
                # rifinitura DetailGen3D sulla forma di un'altra configurazione già calcolata in questo giro
                base = cname[:-3]
                src = outdir / f"{o}__{base.replace(':', '_')}.ply"
                if not src.exists():
                    log(f"{o} · {cname}: manca la forma di {base} (mettila prima nell'elenco), salto")
                    continue
                tag = cname.replace(":", "_").replace("+", "_")
                dst = outdir / f"{o}__{tag}.ply"
                import subprocess
                t1 = time.time()
                r = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "detailgen3d_refine.py"),
                                    os.environ.get("FOTO3D_DG_CODICE", "DetailGen3D"), str(src),
                                    str(renders / o / "foto.png"), str(dst)])
                if r.returncode != 0 or not dst.exists():
                    log(f"{o} · {cname}: rifinitura non riuscita")
                    continue
                from detailgen3d_refine import read_ply
                v, f = read_ply(dst)
                m = metrics(v, f, gt["v"], gt["f"])
                m.update({"livello": "detailgen3d", "base": base, "secondi_motore": round(time.time() - t1, 1), "facce": int(len(f))})
                results[o][cname] = m
                log(f"{o} · {cname}: {m}")
                (outdir / f"risultati_{only or 'tutti'}.json").write_text(json.dumps(results, indent=1))
                continue
            cbase, _, st = cname.partition("^")
            stops = tuple(int(z) for z in st.split("-")) if st else ()
            conf, _, sd = cbase.partition("@")
            cseed = int(sd) if sd else seed
            spec = PRESETS.get(conf, conf)
            tier, steps, cfg, tok = spec.split(":")
            if tier == "q8n" and not eng.has("q8n"):
                tier = "q8"
            if not eng.has(tier):
                log(f"{o} · {cname}: livello {tier} non scaricato, salto")
                continue
            log(f"{o} · {cname} ({tier}, {steps} passi, guida {cfg}, {tok} gettoni)")
            lat, sec = eng.sample(cond, tier, int(steps), float(cfg), int(tok), cseed, stops)
            for name, one, s1 in ([(f"{cbase}^{k}", l, t) for k, (l, t) in lat.items()] if stops else [(cname, lat, sec)]):
                tag = name.replace(":", "_").replace("@", "_s").replace("^", "_p")  # i nomi con «:» non passano negli artefatti di GitHub
                np.save(outdir / f"{o}__{tag}__latente.npy", one)
                v, f, nq = eng.surface(one, 193 if stops else RES)
                m = metrics(v, f, gt["v"], gt["f"])
                m.update({"livello": tier, "passi": int(steps), "guida": float(cfg), "gettoni": int(tok), "seme": cseed,
                          "secondi_motore": round(s1, 1), "facce": int(len(f))})
                results[o][name] = m
                save_ply(outdir / f"{o}__{tag}.ply", v, f)
                log(f"{o} · {name}: {m}")
                (outdir / f"risultati_{only or 'tutti'}.json").write_text(json.dumps(results, indent=1))
    return results


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else None)
