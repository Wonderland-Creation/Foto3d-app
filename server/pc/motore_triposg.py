"""TripoSG sul PC: foto → mesh. Si lancia dalla cartella di TripoSG:  python motore_triposg.py foto cartella_uscita

Stesso modello e stesso ciclo ufficiale, fatto in modo da stare in 4 GB di scheda video:
  - un pezzo alla volta sulla scheda (lettore d'immagine, poi trasformatore, poi VAE);
  - guida (CFG) in due passate separate invece che insieme;
  - 16 bit; se escono numeri non validi (capita sulle GTX 16xx) o la memoria finisce, rifà in 32 bit
    tenendo il modello in RAM e portando sulla scheda un blocco per volta (lento);
  - superficie con scikit-image: «diso» non serve (andrebbe compilato con CUDA e Visual Studio).

--forme N: il giro completo, come sul telefono (rifinisci.py). N forme intere da N semi diversi, ognuna votata con la foto; la migliore si
rifinisce: gusci vuoti riempiti, superficie presa dal motore punto per punto, rilievo dalle normali della foto, nuca controllata.
Senza Java o senza rifinitura.jar resta la superficie semplice di prima, con un avviso.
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
from comune import avviso, errore, memoria_finita, prog, quadrato, scalda, soggetto  # noqa: E402
import rifinisci  # noqa: E402

sys.modules["diso"] = types.SimpleNamespace(DiffDMC=None)  # importato da TripoSG ma qui non usato
LIMITE = 1.005


def libera():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def leggi_foto(pesi: Path, img, dev):
    from transformers import BitImageProcessor, Dinov2Model
    proc = BitImageProcessor.from_pretrained(pesi, subfolder="feature_extractor_dinov2")
    scalda(pesi / "image_encoder_dinov2")
    enc = Dinov2Model.from_pretrained(pesi, subfolder="image_encoder_dinov2").to(dev).eval()
    with torch.no_grad():
        return enc(proc(img, return_tensors="pt").pixel_values.to(dev)).last_hidden_state.cpu()


def genera(pesi: Path, cond, a, dev, tipo, a_blocchi, semi, pronta):
    """Il campionamento, una forma per seme: [pronta](k, latenti su RAM). False se sono usciti numeri non validi."""
    from triposg.models.transformers import TripoSGDiTModel
    from triposg.schedulers import RectifiedFlowScheduler
    scalda(pesi / "transformer")
    dit = TripoSGDiTModel.from_pretrained(pesi, subfolder="transformer", torch_dtype=tipo).eval()
    if a_blocchi:
        from accelerate import cpu_offload
        cpu_offload(dit, torch.device(dev))
    else:
        dit.to(dev)
    c = cond.to(dev, tipo)
    vuoto = torch.zeros_like(c)
    inizio, fatti, tot = time.time(), 0, a.passi * len(semi)
    with torch.no_grad():
        for k, seme in enumerate(semi):
            sch = RectifiedFlowScheduler.from_pretrained(pesi, subfolder="scheduler")
            sch.set_timesteps(a.passi, device=dev)
            g = torch.Generator("cpu").manual_seed(seme)
            x = torch.randn((1, a.gettoni, dit.config.in_channels), generator=g).to(dev, tipo)
            for i, t in enumerate(sch.timesteps):
                tt = t.expand(1)
                v = dit(x, tt, encoder_hidden_states=c, return_dict=False)[0]
                if a.guida > 1:
                    vu = dit(x, tt, encoder_hidden_states=vuoto, return_dict=False)[0]
                    v = vu + a.guida * (v - vu)
                x = sch.step(v, t, x, return_dict=False)[0].to(tipo)
                if not torch.isfinite(x).all():
                    return False
                fatti += 1
                resta = (time.time() - inizio) / fatti * (tot - fatti)
                quale = f"Forma {k + 1} di {len(semi)}" if len(semi) > 1 else "Forma"
                prog(0.1 + 0.5 * fatti / tot, f"{quale}: passo {i + 1} di {a.passi}")
                print(f"@ETA {int(resta + (60 + 45 * len(semi) if a.forme else 90))}", flush=True)
            pronta(k, x.float().cpu())
    return True


def superficie(pesi: Path, latenti, a, dev):
    """Campo su griglia: prima grossa (97), poi fitta solo nelle celle attraversate dalla superficie."""
    from scipy import ndimage
    from skimage import measure
    from triposg.models.autoencoders import TripoSGVAEModel
    scalda(pesi / "vae")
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


class Campo:
    """Il campo del motore per una forma, in punti qualsiasi: positivo = dentro."""

    def __init__(self, pesi: Path, dev, blocco):
        from triposg.models.autoencoders import TripoSGVAEModel
        scalda(pesi / "vae")
        self.vae = TripoSGVAEModel.from_pretrained(pesi, subfolder="vae", torch_dtype=torch.float32).to(dev).eval()
        self.dev, self.blocco = dev, blocco

    def di(self, latenti):
        z = latenti.to(self.dev)

        def campo(p):
            esce = np.empty(len(p), np.float32)
            for s in range(0, len(p), 1_000_000):
                q = torch.from_numpy(np.ascontiguousarray(p[s:s + 1_000_000], np.float32)).to(self.dev)[None]
                while True:
                    try:
                        with torch.no_grad():
                            esce[s:s + q.shape[1]] = -self.vae.decode(z, sampled_points=q, num_chunks=self.blocco).sample.reshape(-1).cpu().numpy()
                        break
                    except RuntimeError as e:
                        if not memoria_finita(e) or self.blocco < 2000:
                            raise
                        libera_cache()
                        self.blocco //= 2
            return esce
        return campo


def libera_cache():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def completa(foto, latenti, semi, normali, pesi, a, dev):
    """Vota le forme con la foto e rifinisce la migliore. Torna vertici e facce."""
    c = Campo(pesi, dev, a.blocco)
    n, uscita = len(latenti), Path(a.uscita)
    if (perche := normali.aspetta()):
        avviso(perche[0].upper() + perche[1:])
    voti, viste = [], []
    if n > 1:
        for k, x in enumerate(latenti):
            da = 0.62 + 0.2 * k / n
            prog(da, f"Voto: forma {k + 1} di {n}")
            try:
                v, f, voto, _ = rifinisci.rifinisci(foto, c.di(x), "voto", 161, LIMITE, 60000,
                                                      lambda _, t: t.startswith("voto") and print(f"forma {k + 1}, {t}", flush=True), lambda *_: None)
                viste.append(rifinisci.creta(v, f))
            except Exception as e:      # una forma vuota o rotta perde, non ferma le altre
                print(f"forma {k + 1}: {e}", flush=True)
                voto = -1.0
                viste.append(None)
            voti.append(voto)
            print(f"forma {k + 1}, seme {semi[k]}: voto {voto:.3f}", flush=True)
        ordine = sorted(range(n), key=lambda k: -voti[k])
        avviso(f"Provate {n} forme, somiglianza con la foto " + " · ".join(f"{k + 1}: {'?' if v < 0 else round(v * 100)}" for k, v in enumerate(voti))
               + f". Tenuta la {ordine[0] + 1}.")
        if any(viste):
            from PIL import Image, ImageDraw
            foglio = Image.new("L", (490 * n, 510), 255)
            for k, im in enumerate(viste):
                if im:
                    foglio.paste(im, (490 * k + 5, 25))
                ImageDraw.Draw(foglio).text((490 * k + 8, 6), f"forma {k + 1}, seme {semi[k]}: {voti[k]:.3f}" + (" (scelta)" if k == ordine[0] else ""), fill=0)
            foglio.save(uscita / "forme.png")
    else:
        ordine = [0]
    for k in ordine:
        try:
            v, f, voto, sagoma = rifinisci.rifinisci(foto, c.di(latenti[k]), "finale", a.griglia, LIMITE, a.facce,
                                                     lambda x, t: t.startswith("voto") or prog(0.83 + 0.11 * min(1.0, x), f"Rifinitura: {t}"), avviso)
            print(f"finita: forma {k + 1}, voto {voto:.3f}, sagoma {sagoma:.3f}, {len(f)} facce", flush=True)
            return v, f
        except Exception as e:
            print(f"rifinitura della forma {k + 1}: {e}", flush=True)
            sbaglio = e
    raise sbaglio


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
    ap.add_argument("--forme", type=int, default=0)
    ap.add_argument("--griglia", type=int, default=385)
    a = ap.parse_args()

    sys.path.insert(0, os.getcwd())
    import trimesh
    pesi = Path(a.pesi).resolve()
    dev = a.dispositivo if a.dispositivo != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")

    prog(0.03, "Preparo la foto")
    Path(a.uscita).mkdir(parents=True, exist_ok=True)
    if a.forme and (perche := rifinisci.manca()):
        avviso(f"Rifinitura completa saltata: {perche}. Una forma sola, superficie semplice")
        a.forme = 0
    foto = normali = None
    if a.forme:
        intera = soggetto(a.foto, ritaglia=False)
        foto = rifinisci.Foto(intera, Path(a.uscita))
        normali = rifinisci.Sfondo(rifinisci.normali, foto)      # sul processore, mentre la scheda fa le forme
        img = intera.crop(intera.getchannel("A").point(lambda x: 255 if x > 8 else 0).getbbox())
    else:
        img = soggetto(a.foto)
    img = quadrato(img, 1 / 1.2, 255)   # 10% di margine per lato, come TripoSG e come l'app
    cond = leggi_foto(pesi, img, dev)
    libera()

    # semi lontani fra loro; il primo è quello di sempre
    semi = [a.seme + k * 7919 for k in range(max(1, a.forme))]
    fatte = {}
    da_fare = lambda: [s for k, s in enumerate(semi) if k not in fatte]

    def pronta(k, x):
        fatte[semi.index(resto[k])] = x

    resto = da_fare()
    sedici = dev == "cuda" and a.precisione in ("auto", "16")
    if sedici:
        prog(0.08, "Carico TripoSG (16 bit)")
        try:
            if not genera(pesi, cond, a, dev, torch.float16, False, resto, pronta):
                print("16 bit: numeri non validi, rifaccio in 32 bit", flush=True)
        except RuntimeError as e:
            if not memoria_finita(e):
                raise
            print("16 bit: memoria della scheda video finita, rifaccio a blocchi", flush=True)
        libera()
    resto = da_fare()
    if resto and not (a.forme and fatte):   # se almeno una forma c'è, le altre non valgono ore di calcolo a blocchi
        if a.precisione == "16" and dev == "cuda":
            errore("A 16 bit TripoSG non riesce su questa scheda: togli --precisione 16")
        prog(0.08, "Carico TripoSG (32 bit" + (", un blocco per volta: lento)" if dev == "cuda" else ")"))
        if not genera(pesi, cond, a, dev, torch.float32, dev == "cuda", resto, pronta):
            errore("TripoSG ha prodotto numeri non validi anche a 32 bit")
    libera()

    if a.forme:
        try:
            v, f = completa(foto, [fatte[k] for k in sorted(fatte)], [semi[k] for k in sorted(fatte)], normali, pesi, a, dev)
        except Exception as e:
            avviso(f"Rifinitura completa non riuscita ({str(e)[:160]}): superficie semplice")
        else:
            trimesh.Trimesh(v, f, process=False).export(Path(a.uscita) / "mesh.glb")
            prog(0.95, "Forma pronta")
            return
        finally:
            foto.visi.chiudi()
            libera()
    latenti = fatte[min(fatte)]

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
