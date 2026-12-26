"""Parti comuni ai motori del PC: avanzamento per il server e foto pronta per il motore."""
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image


def prog(frazione, fase):
    print(f"@PROG {frazione:.3f} {fase}", flush=True)


def errore(msg):
    print(f"@ERR {msg}", flush=True)
    sys.exit(1)


def avviso(msg):
    """Una riga per chi riceve il modello (va negli «avvisi» del risultato)."""
    print(f"@AVVISO {msg}", flush=True)


_letti = set()


def scalda(cartella):
    """Legge in fila i pesi di una cartella prima che li chieda la libreria, che li prenderebbe a pezzetti di pochi KB: su un disco
    meccanico Hunyuan andava a 11 MB/s invece di 140. I dati restano nella memoria del disco di Windows, che si libera da sola.
    Una volta per processo: il motore che resta acceso (resta.py) i modelli li ha già."""
    if str(cartella) in _letti:
        return
    _letti.add(str(cartella))
    t0, letti, buf = time.time(), 0, bytearray(16 << 20)
    try:
        for f in sorted(p for p in Path(cartella).iterdir() if p.suffix in (".safetensors", ".bin")):
            with open(f, "rb", buffering=0) as h:
                while (n := h.readinto(buf)):
                    letti += n
    except OSError:
        return   # non trovata qui: ci pensa la libreria, come sempre
    s = max(.01, time.time() - t0)
    print(f"Letti {Path(cartella).name}: {letti / 1e9:.1f} GB in {s:.0f} s ({letti / 1e6 / s:.0f} MB/s)", flush=True)


def soggetto(percorso, ritaglia=True) -> Image.Image:
    """Soggetto scontornato (RGBA), ritagliato sul suo riquadro. Se la foto ha già lo sfondo trasparente lo si usa, altrimenti rembg (u2net)."""
    im = Image.open(percorso).convert("RGBA")
    if os.environ.get("FOTO3D_SCONTORNO", "si").strip().lower() in ("no", "0", "off"):
        return im  # foto intera così com'è: niente scontorno e niente ritaglio (config.json -> env -> FOTO3D_SCONTORNO)
    if np.asarray(im)[..., 3].min() > 250:
        import rembg
        im = rembg.remove(im, session=rembg.new_session("u2net")).convert("RGBA")
    ys, xs = np.nonzero(np.asarray(im)[..., 3] > 8)
    if len(xs) == 0:
        errore("Nella foto non ho trovato il soggetto: sfondo e soggetto si confondono")
    if not ritaglia:
        return im
    return im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))


def quadrato(im: Image.Image, occupa: float, sfondo: int) -> Image.Image:
    """Soggetto centrato in un quadrato a tinta unita, con il lato maggiore pari a «occupa» del quadrato."""
    lato = int(round(max(im.size) / occupa))
    out = Image.new("RGBA", (lato, lato), (sfondo, sfondo, sfondo, 255))
    out.alpha_composite(im, ((lato - im.width) // 2, (lato - im.height) // 2))
    return out.convert("RGB")


def memoria_finita(e: BaseException) -> bool:
    return "out of memory" in str(e).lower()
