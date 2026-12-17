"""TripoSR sul PC: foto → mesh. Si lancia dalla cartella di TripoSR:  python motore_triposr.py foto cartella_uscita

Al posto di «torchmcubes» (va compilato con Visual Studio) usa i marching cubes di scikit-image.
Con 4 GB di scheda video: blocchi piccoli; se la memoria finisce li dimezza, poi passa al processore.
"""
import argparse
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comune import errore, memoria_finita, prog, quadrato, soggetto  # noqa: E402


def marching_cubes(livello: torch.Tensor, soglia: float):
    """Stessa interfaccia di torchmcubes: vertici con le coordinate in ordine inverso (TripoSR le rigira)."""
    from skimage import measure
    vol = livello.cpu().numpy()
    v, f, _, _ = measure.marching_cubes(vol, soglia)
    v = v.astype(np.float32)
    # facce verso l'esterno (volume positivo dopo che TripoSR ha rimesso gli assi in ordine x, y, z)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    if np.einsum("ij,ij->i", a.astype(np.float64), np.cross(b, c)).sum() < 0:
        f = f[:, ::-1]
    return torch.from_numpy(v[:, ::-1].copy()), torch.from_numpy(f.astype(np.int64).copy())


sys.modules["torchmcubes"] = types.SimpleNamespace(marching_cubes=marching_cubes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("foto")
    ap.add_argument("uscita")
    ap.add_argument("--risoluzione", type=int, default=256)
    ap.add_argument("--blocco", type=int, default=2048)
    ap.add_argument("--pesi", default="stabilityai/TripoSR")
    ap.add_argument("--dispositivo", default="auto")
    a = ap.parse_args()

    sys.path.insert(0, os.getcwd())
    from tsr.system import TSR

    dev = a.dispositivo if a.dispositivo != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    prog(0.05, "Carico TripoSR")
    model = TSR.from_pretrained(a.pesi, config_name="config.yaml", weight_name="model.ckpt")
    prog(0.2, "Preparo la foto")
    img = quadrato(soggetto(a.foto), 0.85, 127)

    tentativi = [(dev, a.blocco)]
    if dev == "cuda":
        tentativi += [("cuda", max(256, a.blocco // 4)), ("cpu", 8192)]
    for n, (d, blocco) in enumerate(tentativi):
        try:
            model.to(d)
            model.renderer.set_chunk_size(blocco)
            dove = "scheda video" if d == "cuda" else "processore"
            prog(0.3, f"Ricostruisco la forma ({dove})")
            with torch.no_grad():
                codici = model([img], device=d)
                prog(0.5, f"Estraggo la superficie {a.risoluzione} ({dove})")
                mesh = model.extract_mesh(codici, True, resolution=a.risoluzione)[0]
            break
        except RuntimeError as e:
            if not memoria_finita(e) or n == len(tentativi) - 1:
                raise
            print("Memoria della scheda video finita, riprovo in modo più leggero", flush=True)
            codici = None
            torch.cuda.empty_cache()
    if len(mesh.faces) == 0:
        errore("TripoSR ha prodotto un modello vuoto")
    Path(a.uscita).mkdir(parents=True, exist_ok=True)
    mesh.export(Path(a.uscita) / "mesh.glb")
    prog(0.95, "Forma pronta")


if __name__ == "__main__":
    main()
