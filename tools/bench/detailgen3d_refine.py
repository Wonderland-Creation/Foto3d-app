"""Banco di prova Foto3D — rifinitura con DetailGen3D (VAST-AI, MIT): mesh grezza + foto → stessa forma con più dettaglio.

DetailGen3D parte dal latente della mesh grezza (non dal rumore) e lo «scolpisce» guardando la foto: è il candidato
per sostituire le correzioni fatte a mano (profondità, testa incollata). Qui si misura soltanto: se nel banco batte
TripoSG da solo, si porta nell'app.

Uso: python detailgen3d_refine.py <codice DetailGen3D> <mesh.ply> <foto.png> <uscita.ply>
Variabili: FOTO3D_DG_PASSI (50), FOTO3D_DG_GUIDA (10, come la demo ufficiale), FOTO3D_DG_RUMORE (0),
           FOTO3D_DG_PROFONDITA (8 → griglia 257³)
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

T0 = time.time()


def log(m):
    import resource
    picco = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    print(f"[dg3d {int(time.time() - T0)}s · picco {picco} MB] {m}", flush=True)


def read_ply(p):
    with open(p, "rb") as fh:
        h = b""
        while not h.endswith(b"end_header\n"):
            h += fh.read(1)
        lines = h.decode().split("\n")
        nv = int(next(l for l in lines if l.startswith("element vertex")).split()[-1])
        nf = int(next(l for l in lines if l.startswith("element face")).split()[-1])
        v = np.frombuffer(fh.read(nv * 12), "<f4").reshape(-1, 3).copy()
        rec = np.frombuffer(fh.read(nf * 13), dtype=[("n", "u1"), ("i", "<i4", (3,))])
        return v, rec["i"].copy()


def main(code: Path, mesh_in: Path, photo: Path, out: Path):
    sys.path.insert(0, str(code))
    import torch
    try:
        import torch_cluster  # noqa: F401
    except ImportError:
        # torch_cluster serve solo per il campionamento «più lontano» (FPS) dell'encoder: versione semplice in torch
        import types

        def fps(src, batch=None, ratio=0.25, random_start=False):
            n = src.shape[0]
            m = max(1, int(round(n * ratio)))
            idx = torch.empty(m, dtype=torch.long)
            dist = torch.full((n,), float("inf"))
            cur = 0
            for i in range(m):
                idx[i] = cur
                dist = torch.minimum(dist, ((src - src[cur]) ** 2).sum(1))
                cur = int(torch.argmax(dist))
            return idx

        sys.modules["torch_cluster"] = types.SimpleNamespace(fps=fps)
    import trimesh
    from PIL import Image
    from skimage import measure
    from huggingface_hub import snapshot_download
    from detailgen3d.inference_utils import generate_dense_grid_points
    from detailgen3d.pipelines.pipeline_detailgen3d import DetailGen3DPipeline

    torch.set_num_threads(os.cpu_count() or 4)
    steps = int(os.environ.get("FOTO3D_DG_PASSI", "50"))
    guide = float(os.environ.get("FOTO3D_DG_GUIDA", "10"))
    noise = int(os.environ.get("FOTO3D_DG_RUMORE", "0"))  # passo del programmatore: intero (indice dei timestep)
    depth = int(os.environ.get("FOTO3D_DG_PROFONDITA", "8"))

    wd = Path(os.environ.get("FOTO3D_DG_PESI", "pesi_detailgen3d"))
    snapshot_download(repo_id="VAST-AI/DetailGen3D", local_dir=str(wd))
    pipe = DetailGen3DPipeline.from_pretrained(str(wd)).to("cpu", dtype=torch.float32)
    log("DetailGen3D caricato")
    out.parent.mkdir(parents=True, exist_ok=True)

    # mesh grezza come nello script ufficiale: centrata, lato 1,9, 20 480 punti con normale
    v, f = read_ply(mesh_in)
    mesh = trimesh.Trimesh(v, f, process=False)
    c = mesh.bounding_box.centroid
    s = 1.9 / float(max(mesh.bounding_box.extents))
    mesh.apply_translation(-c)
    mesh.apply_scale(s)
    pts, fi = trimesh.sample.sample_surface(mesh, 1_000_000, seed=0)
    nor = mesh.face_normals[fi]
    ind = np.random.default_rng(0).choice(len(pts), 20480, replace=False)
    surface = torch.from_numpy(np.concatenate([pts[ind], nor[ind]], 1)).float()[None]

    # foto: fondo bianco, soggetto centrato con margine (come per TripoSG)
    im = Image.open(photo).convert("RGBA")
    a = np.asarray(im)[..., 3]
    ys, xs = np.nonzero(a > 8)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    side = max(x1 - x0, y1 - y0)
    full = int(round(side / 0.8))
    canvas = Image.new("RGBA", (full, full), (255, 255, 255, 255))
    crop = im.crop((x0, y0, x1, y1))
    bg = Image.new("RGBA", crop.size, (255, 255, 255, 255))
    bg.alpha_composite(crop)
    canvas.paste(bg, ((full - (x1 - x0)) // 2, (full - (y1 - y0)) // 2))
    image = canvas.convert("RGB").resize((512, 512), Image.BICUBIC)

    with torch.no_grad():
        lat = pipe.vae.encode(surface).latent_dist.sample(generator=torch.Generator().manual_seed(0))
        log(f"latente della forma grezza {tuple(lat.shape)}")
        t1 = time.time()
        lat2 = pipe(image, latents=lat, noise_aug_level=noise, generator=torch.Generator().manual_seed(42),
                    guidance_scale=guide, num_inference_steps=steps, output_type="latent").samples
        log(f"rifinitura: {steps} passi, guida {guide} · {time.time() - t1:.0f} s")
        lo, hi = np.array([-1.005] * 3), np.array([1.005] * 3)
        P, grid, bbox = generate_dense_grid_points(bbox_min=lo, bbox_max=hi, octree_depth=depth, indexing="ij")
        P = torch.from_numpy(P).float()
        # il decoder del VAE rifà 15 blocchi sui latenti a ogni chiamata: si fanno una volta sola (kv) e poi si
        # interroga la griglia a blocchi (vae.decode a blocchi rifaceva tutto 2000 volte → ore)
        vae = pipe.vae
        z = vae.post_quant(lat2)
        kv = z
        for b in vae.decoder.blocks[:-1]:
            kv = b(kv)
        log("latenti decodificati")
        blk = int(os.environ.get("FOTO3D_DG_BLOCCO", "8192"))

        def ask(pts):
            o = np.empty(len(pts), np.float32)
            for s0 in range(0, len(pts), blk):
                q = vae.embedder(torch.from_numpy(pts[s0:s0 + blk])[None])
                o[s0:s0 + blk] = vae.decoder(z, q, kv)[0].reshape(-1).numpy()
            return o

        # banda stretta: griglia grossa 65³, poi la griglia fine solo vicino al cambio di segno (come nell'app)
        from scipy import ndimage
        n = grid[0]
        k = (n - 1) // 64
        ax = np.linspace(lo[0], hi[0], 65, dtype=np.float32)
        G = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
        cg = ask(G).reshape(65, 65, 65)
        pos = cg > 0
        edge = np.zeros_like(pos)
        for a in range(3):
            d = np.diff(pos, axis=a)
            sl0 = [slice(None)] * 3; sl0[a] = slice(0, -1)
            sl1 = [slice(None)] * 3; sl1[a] = slice(1, None)
            edge[tuple(sl0)] |= d
            edge[tuple(sl1)] |= d
        edge = ndimage.binary_dilation(edge, iterations=2)
        up = np.repeat(np.repeat(np.repeat(edge, k, 0), k, 1), k, 2)
        up = up[:n, :n, :n]
        fine = ndimage.zoom(cg, n / 65, order=1)  # agli angoli: grossa i ↔ fine k·i
        idx = np.flatnonzero(up.reshape(-1))
        log(f"griglia grossa fatta, banda {len(idx) * 100 // up.size}% della fine")
        Pn = P.numpy()
        f2 = fine.reshape(-1).copy()
        f2[idx] = ask(Pn[idx])
        sdf = f2
        log(f"decodifica {grid} · {time.time() - t1:.0f} s")
    vv, ff, _, _ = measure.marching_cubes(sdf.reshape(grid), 0, method="lewiner")
    vv = vv / np.array(grid) * bbox + lo
    # di nuovo nel riquadro della mesh d'ingresso
    vv = vv / s + c
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from bench_triposg import save_ply
    save_ply(out, vv.astype(np.float32), ff.astype(np.int32))
    log(f"{len(ff)} facce → {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
