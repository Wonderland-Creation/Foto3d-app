"""Naso, bocca, occhi, orecchie, capelli e barba dentro al modello da stampare (STL e 3MF), fusi in un pezzo solo e chiuso, sul viso riportato alle proporzioni della foto.

occhi.py, naso.py e bocca.py li appoggiano sul modello a colori come fogli a parte: belli da vedere, ma una stampante non può farli. Qui la pelle del motore si
taglia e la nuova si cuce al suo posto: narici cave ma poco profonde, bocca aperta coi denti attaccati al fondo, occhi in rilievo con l'iride incisa; niente ciglia,
cornee e lenti. Le orecchie si cuciono di fianco; capelli, barba e baffi diventano ciocche in rilievo, mai più sottili di un ugello. Il lavoro lo fa il codice dell'app
(PrintFace.kt e Relief.kt, dentro pc/rifinitura.jar), visi e capelli li trova MediaPipe di qui. Quello che non si riesce a cucire
resta com'era, e se il risultato non è chiuso come il modello di prima si tiene il modello di prima."""
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parent


def manca(cfg):
    import officina
    import teste
    return officina.manca(cfg) or teste.manca() or next((f"manca {x}" for x in ("naso.bin", "bocca.bin", "viso.bin", "orecchio.bin") if not (ROOT / x).exists()), None)


def colori_su(m: trimesh.Trimesh, pelle, T):
    """I colori del modello a colori [pelle] (nel posto del modello grezzo) sui vertici di [m]. Servono a trovare i visi: senza, si cercano sulla forma illuminata."""
    if pelle is None:
        return None
    import occhi
    from scipy.spatial import cKDTree
    g = occhi.Modello(occhi.Glb(Path(pelle).read_bytes()))
    c = g.colori_vertici()
    return c[cKDTree(trimesh.transform_points(g.v, T)).query(m.vertices, workers=-1)[1]] if np.ptp(c) > .02 else None


def _lati_male(f):
    """Quanti lati non hanno due triangoli: 0 = chiusa."""
    e = np.sort(np.asarray(f, np.int64)[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
    return int((np.unique(e[:, 0] << 32 | e[:, 1], return_counts=True)[1] != 2).sum())


def fondi(cfg, m: trimesh.Trimesh, foto, d: Path, colori=None, dillo=lambda t, p: None, occhi=True, bocca=True, naso=True, forma=True, orecchie=False, peli=False, det=None,
          rete=None):
    """[m] = il modello finito (mm, Z in alto, davanti −Y); [foto] = la foto principale; [d] = una cartella di lavoro. Torna (modello nuovo o None, cosa ha fatto
    o perché no, rapporto)."""
    import officina
    import teste
    from PIL import Image, ImageOps
    d.mkdir(parents=True, exist_ok=True)
    for x in ("dopo.bin", "foto_0.argb"):
        (d / x).unlink(missing_ok=True)
    officina.scrivi_bin(d / "prima.bin", m.vertices, m.faces, colori)
    if foto is not None:
        im = ImageOps.exif_transpose(Image.open(foto)).convert("RGBA")
        im.thumbnail((2048, 2048))
        s = Image.new("RGBA", im.size, "white")
        s.alpha_composite(im)
        officina.scrivi_argb(d / "foto_0.argb", s)
    aperto = det or teste.Visi()
    mia = None
    if rete is None and (orecchie or peli) and colori is not None:          # serve anche alle orecchie: dove ci sono capelli davanti non si fanno
        try:
            import peli as chioma
            rete = mia = chioma.Rete()
        except Exception as x:
            print(f"Capelli nella stampa: la rete non si apre ({x})", flush=True)
    try:
        r = officina.esegui(cfg, d, "viso", dillo, visi=lambda im: aperto(np.asarray(im.convert("RGB"))), capelli=(lambda im: rete(np.asarray(im.convert("RGB")))) if rete else None, occhi=int(occhi),
                            bocca=ROOT / "bocca.bin" if bocca else None, naso=ROOT / "naso.bin" if naso else None, forma=ROOT / "viso.bin" if forma else None,
                            testa=ROOT / "viso.bin" if orecchie or peli else None, orecchie=ROOT / "orecchio.bin" if orecchie else None, peli=int(peli), rete=int(rete is not None))
        if not r["nota"]:
            return None, r["perche"], r["rapporto"]
        v, f, _ = officina.leggi_bin(d / "dopo.bin")
        if _lati_male(f) > (era := _lati_male(m.faces)) + era // 100:
            return None, "il risultato non era chiuso", r["rapporto"]
        return trimesh.Trimesh(np.asarray(v, np.float64), np.asarray(f, np.int64), process=False), r["nota"], r["rapporto"]
    finally:
        if det is None:
            aperto.det.close()
        if mia:
            mia.chiudi()
        for x in ("prima.bin", "dopo.bin", "foto_0.argb", "visi.argb", "visi.f32", "capelli.f32"):
            (d / x).unlink(missing_ok=True)
