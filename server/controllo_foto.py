"""Controlli sulla foto PRIMA di far partire il motore (sul processore un lavoro dura ore: un errore va preso subito).

Nato da un caso vero (16/12/2026): all'app era stato mandato lo SCREENSHOT dell'app invece dell'immagine.
Lo scontornatore ha ritagliato il riquadro della foto e Hunyuan3D ha ricostruito, in 3 ore, una lastra piatta.

Solo numpy e PIL: si prova anche senza il motore (python controllo_foto.py foto.jpg ritaglio.png).
"""
import numpy as np
from PIL import Image

RAPPORTO_SCREENSHOT = 1.95   # 9:20 e simili; le foto della fotocamera sono 3:4 o al massimo 9:16 (1,78)
MIN_SOGGETTO = 0.005         # sotto lo 0,5% dell'immagine lo scontornatore non ha trovato niente
MAX_SOGGETTO = 0.97          # sopra il 97% lo sfondo non è stato tolto
RIQUADRO_PIENO = 0.83        # il soggetto riempie il suo rettangolo come un quadro...
RIQUADRO_BORDO = 0.65        # ...e ne occupa anche il contorno: è un riquadro, non una figura


def bordo_uniforme(img: Image.Image) -> bool:
    """Foto già scontornata (bordo tutto bianco, grigio o trasparente): la forma lunga è solo la tela."""
    a = np.asarray(img.convert("RGBA")).astype(np.float32)
    if a.shape[0] < 8 or a.shape[1] < 8:
        return False
    ring = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    if (ring[:, 3] < 16).mean() > 0.95:
        return True
    rgb = ring[:, :3]
    return float((np.abs(rgb - np.median(rgb, axis=0)).max(axis=1) < 12).mean()) > 0.95


def verifica_foto(img: Image.Image):
    """None se va bene, altrimenti il motivo in parole."""
    w, h = img.size
    r = max(w, h) / max(1, min(w, h))
    if r >= RAPPORTO_SCREENSHOT and not bordo_uniforme(img):
        return (f"La foto è {w}×{h} (rapporto {r:.2f}:1): sembra uno screenshot del telefono, non una foto. "
                "Il motore ricostruirebbe lo schermo e verrebbe una lastra. Manda l'immagine vera "
                "(dalla galleria dell'app o ritagliata sul soggetto).")
    return None


def misure_ritaglio(alpha: np.ndarray):
    a = alpha > 127
    cop = float(a.mean())
    if not a.any():
        return cop, 0.0, 0.0
    ys, xs = np.where(a)
    b = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = b.shape
    iy, ix = max(1, int(h * 0.04)), max(1, int(w * 0.04))
    if h <= 2 * iy + 1 or w <= 2 * ix + 1:
        return cop, float(b.mean()), 0.0
    ring = np.concatenate([b[iy, ix:w - ix], b[h - 1 - iy, ix:w - ix], b[iy:h - iy, ix], b[iy:h - iy, w - 1 - ix]])
    return cop, float(b.mean()), float(ring.mean())


def verifica_ritaglio(rgba: Image.Image):
    """None se il soggetto è staccato bene dallo sfondo, altrimenti il motivo."""
    cop, pieno, bordo = misure_ritaglio(np.asarray(rgba.convert("RGBA"))[..., 3])
    if cop < MIN_SOGGETTO:
        return "Lo scontornatore non ha trovato nessun soggetto nella foto (troppo scura, sfocata o vuota)."
    if cop > MAX_SOGGETTO:
        return (f"Lo sfondo non si è staccato (soggetto = {cop:.0%} dell'immagine): il motore ricostruirebbe "
                "il rettangolo della foto. Usa una foto con il soggetto su uno sfondo diverso e uniforme.")
    if pieno >= RIQUADRO_PIENO and bordo >= RIQUADRO_BORDO:
        return (f"Dalla foto è uscito un riquadro, non una figura (riempie il {pieno:.0%} del suo rettangolo): "
                "di solito è uno screenshot o una foto di una foto. Il motore farebbe una lastra. "
                "Manda l'immagine originale. Se l'oggetto è davvero un pannello o una scatola vista di fronte, "
                "metti \"controllo_foto\": false in config.json.")
    return None


if __name__ == "__main__":
    import sys
    f = Image.open(sys.argv[1])
    print("foto:", verifica_foto(f) or "ok")
    if len(sys.argv) > 2:
        rg = Image.open(sys.argv[2])
        print("misure (copertura, pieno, bordo):", misure_ritaglio(np.asarray(rg.convert("RGBA"))[..., 3]))
        print("ritaglio:", verifica_ritaglio(rg) or "ok")
