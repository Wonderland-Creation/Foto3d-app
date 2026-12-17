"""TripoSG sul PC: foto → mesh. Si lancia dalla cartella di TripoSG:  python motore_triposg.py foto cartella_uscita

Stesso modello e stesso ciclo ufficiale, fatto in modo da stare in 4 GB di scheda video:
  - un pezzo alla volta sulla scheda (lettore d'immagine, poi trasformatore, poi VAE);
  - guida (CFG) in due passate separate invece che insieme;
  - 16 bit; se escono numeri non validi (capita sulle GTX 16xx) o la memoria finisce, rifà in 32 bit
    tenendo il modello in RAM e portando sulla scheda un blocco per volta (lento);
  - superficie con scikit-image: «diso» non serve (andrebbe compilato con CUDA e Visual Studio).
"""
import argparse
import gc
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comune import errore, memoria_finita, prog, quadrato, soggetto  # noqa: E402

sys.modules["diso"] = types.SimpleNamespace(DiffDMC=None)  # importato da TripoSG ma qui non usato
LIMITE = 1.005


def libera():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def leggi_foto(pesi: Path, img, dev):
    from transformers import BitImageProcessor, Dinov2Model
    proc = BitImageProcessor.from_pretrained(pesi, subfolder="feature_extractor_dinov2")
    enc = Dinov2Model.from_pretrained(pesi, subfolder="image_encoder_dinov2").to(dev).eval()
    with torch.no_grad():
        return enc(proc(img, return_tensors="pt").pixel_values.to(dev)).last_hidden_state.cpu()


def genera(pesi: Path, cond, a, dev, tipo, a_blocchi):
    """Il campionamento. Torna i latenti (su RAM) oppure None se sono usciti numeri non validi."""
    from triposg.models.transformers import TripoSGDiTModel
    from triposg.schedulers import RectifiedFlowScheduler
    dit = TripoSGDiTModel.from_pretrained(pesi, subfolder="transformer", torch_dtype=tipo).eval()
    if a_blocchi:
        from accelerate import cpu_offload
        cpu_offload(dit, torch.device(dev))
    else:
        dit.to(dev)
    sch = RectifiedFlowScheduler.from_pretrained(pesi, subfolder="scheduler")
    sch.set_timesteps(a.passi, device=dev)
    c = cond.to(dev, tipo)
    vuoto = torch.zeros_like(c)
    g = torch.Generator("cpu").manual_seed(a.seme)
    x = torch.randn((1, a.gettoni, dit.config.in_channels), generator=g).to(dev, tipo)
    inizio = time.time()
    with torch.no_grad():
        for i, t in enumerate(sch.timesteps):
            tt = t.expand(1)
            v = dit(x, tt, encoder_hidden_states=c, return_dict=False)[0]
            if a.guida > 1:
                vu = dit(x, tt, encoder_hidden_states=vuoto, return_dict=False)[0]
                v = vu + a.guida * (v - vu)
            x = sch.step(v, t, x, return_dict=False)[0].to(tipo)
            if not torch.isfinite(x).all():
                return None
            resta = (time.time() - inizio) / (i + 1) * (len(sch.timesteps) - i - 1)
            prog(0.1 + 0.6 * (i + 1) / len(sch.timesteps), f"Forma: passo {i + 1} di {a.passi}")
            print(f"@ETA {int(resta + 90)}", flush=True)
    return x.float().cpu()


def superficie(pesi: Path, latenti, a, dev):
    """Campo su griglia: prima grossa (97), poi fitta solo nelle celle attraversate dalla superficie."""
    from scipy import ndimage
    from skimage import measure
    from triposg.models.autoencoders import TripoSGVAEModel
    vae = TripoSGVAEModel.from_pretrained(pesi, subfolder="vae", torch_dtype=torch.float32).to(dev).eval()
    z = latenti.to(dev)

    def campo(punti, blocco=a.blocco):
        out = np.empty(len(punti), np.float32)
        for s in range(0, len(punti), 1_000_000):
            p = torch.from_numpy(punti[s:s + 1_000_000]).to(dev)[None]
            with torch.no_grad():
                out[s:s + p.shape[1]] = vae.decode(z, sampled_points=p, num_chunks=blocco).sample.reshape(-1).cpu().numpy()
        return out

    base = 97
    k = max(1, (a.risoluzione - 1) // (base - 1))
    res = (base - 1) * k + 1
    asse = np.linspace(-LIMITE, LIMITE, base, dtype=np.float32)
    prog(0.72, "Superficie: griglia grossa")
    grossa = campo(np.stack(np.meshgrid(asse, asse, asse, indexing="ij"), -1).reshape(-1, 3)).reshape(base, base, base)
    if k == 1:
        fitta = grossa
    else:
        dentro = grossa > 0
        angoli = [dentro[i:base - 1 + i, j:base - 1 + j, l:base - 1 + l] for i in (0, 1) for j in (0, 1) for l in (0, 1)]
        celle = np.logical_or.reduce(angoli) & ~np.logical_and.reduce(angoli)
        celle = ndimage.binary_dilation(celle, iterations=1)
        punti = np.zeros((res, res, res), bool)
        for ci in np.argwhere(celle):
            i, j, l = ci * k
            punti[i:i + k + 1, j:j + k + 1, l:l + k + 1] = True
        # fuori dalla buccia basta il segno: si ripete il valore grosso più vicino
        vicino = (np.arange(res) + k // 2) // k
        fitta = grossa[np.ix_(vicino, vicino, vicino)]
        idx = np.argwhere(punti)
        passo = 2 * LIMITE / (res - 1)
        prog(0.78, f"Superficie: {len(idx) / 1e6:.1f} milioni di punti")
        fitta[punti] = campo((idx * passo - LIMITE).astype(np.float32))
    if not (fitta.min() < 0 < fitta.max()):
        errore("TripoSG non ha trovato una superficie in questa foto")
    v, f, _, _ = measure.marching_cubes(fitta, 0.0)
    return v.astype(np.float32) * (2 * LIMITE / (res - 1)) - LIMITE, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("foto")
    ap.add_argument("uscita")
    ap.add_argument("--pesi", default="pretrained_weights/TripoSG")
    ap.add_argument("--passi", type=int, default=30)
    ap.add_argument("--guida", type=float, default=7.0)
    ap.add_argument("--seme", type=int, default=42)
    ap.add_argument("--gettoni", type=int, default=2048)
    ap.add_argument("--risoluzione", type=int, default=385)
    ap.add_argument("--blocco", type=int, default=10000)
    ap.add_argument("--facce", type=int, default=500000)
    ap.add_argument("--precisione", choices=["auto", "16", "32"], default="auto")
    ap.add_argument("--dispositivo", default="auto")
    a = ap.parse_args()

    sys.path.insert(0, os.getcwd())
    import trimesh
    pesi = Path(a.pesi).resolve()
    dev = a.dispositivo if a.dispositivo != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")

    prog(0.03, "Preparo la foto")
    img = quadrato(soggetto(a.foto), 0.8, 255)
    cond = leggi_foto(pesi, img, dev)
    libera()

    latenti = None
    sedici = dev == "cuda" and a.precisione in ("auto", "16")
    if sedici:
        prog(0.08, "Carico TripoSG (16 bit)")
        try:
            latenti = genera(pesi, cond, a, dev, torch.float16, False)
            if latenti is None:
                print("16 bit: numeri non validi, rifaccio in 32 bit", flush=True)
        except RuntimeError as e:
            if not memoria_finita(e):
                raise
            print("16 bit: memoria della scheda video finita, rifaccio a blocchi", flush=True)
        libera()
    if latenti is None:
        if a.precisione == "16" and dev == "cuda":
            errore("A 16 bit TripoSG non riesce su questa scheda: togli --precisione 16")
        prog(0.08, "Carico TripoSG (32 bit" + (", un blocco per volta: lento)" if dev == "cuda" else ")"))
        latenti = genera(pesi, cond, a, dev, torch.float32, dev == "cuda")
        if latenti is None:
            errore("TripoSG ha prodotto numeri non validi anche a 32 bit")
    libera()

    try:
        v, f = superficie(pesi, latenti, a, dev)
    except RuntimeError as e:
        if not memoria_finita(e):
            raise
        libera()
        a.blocco //= 4
        v, f = superficie(pesi, latenti, a, dev)
    mesh = trimesh.Trimesh(v, f, process=False)
    if mesh.volume < 0:
        mesh.invert()
    if a.facce and len(mesh.faces) > a.facce:
        prog(0.92, "Alleggerisco la mesh")
        mesh = mesh.simplify_quadric_decimation(face_count=a.facce)
    Path(a.uscita).mkdir(parents=True, exist_ok=True)
    mesh.export(Path(a.uscita) / "mesh.glb")
    prog(0.95, "Forma pronta")


if __name__ == "__main__":
    main()
