"""Parti comuni ai motori del PC: avanzamento per il server e foto pronta per il motore."""
import os
import sys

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
