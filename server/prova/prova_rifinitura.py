"""La rifinitura completa (pc/rifinisci.py + rifinitura.jar) senza reti né scheda video: python prova/prova_rifinitura.py (serve Java).
Il «motore» è un busto finto fatto di una buccia sottile, il difetto tipico di TripoSG: deve uscire pieno, chiuso e uguale alla sagoma."""
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pc"))
os.environ["FOTO3D_JAVA"] = shutil.which("java") or ""
import rifinisci as R  # noqa: E402

assert R.manca() is None, R.manca()


def distanza(p):   # testa + spalle, assi di TripoSG (Y in alto, davanti +Z)
    testa = np.linalg.norm((p - [0, .45, 0]) / [.36, .45, .4], axis=1) - 1
    spalle = np.linalg.norm((p - [0, -.55, 0]) / [.8, .45, .4], axis=1) - 1
    return np.minimum(testa * .38, spalle * .42)


def buccia(p):     # spessa 0,012, più sottile di una cella della griglia grossa; valori che si fermano a ±12 come quelli di TripoSG
    return np.clip((.006 - np.abs(distanza(p) + .006)) * 150, -12, 12).astype(np.float32)


d = Path(tempfile.mkdtemp())
u = (np.arange(600) + .5) / 600 * 2.4 - 1.2
P = np.stack(np.meshgrid(u, -u, np.linspace(-.5, .5, 41), indexing="xy"), -1).reshape(-1, 3)
sagoma = (distanza(P) < 0).reshape(600, 600, 41).any(-1)
foto = Image.fromarray(np.dstack([np.full((600, 600, 3), 150, np.uint8), sagoma.astype(np.uint8) * 255]))
f = R.Foto(foto, d)
for modo, n in (("voto", 97), ("finale", 193)):
    dette = []
    v, t, voto, iou = R.rifinisci(f, buccia, modo, n, 1.005, 40000, lambda *_: None, dette.append)
    m = trimesh.Trimesh(v, t, process=True)
    pieno = 4 / 3 * np.pi * (.36 * .45 * .4 + .8 * .45 * .4)
    print(modo, len(t), "facce, chiusa", m.is_watertight, f"volume {m.volume:.3f} (pieni {pieno:.3f}), sagoma {iou:.3f}, voto {voto:.3f}", dette)
    assert m.is_watertight and abs(m.volume / pieno - 1) < .05, "la buccia non si è riempita"
    assert iou > .95 and voto > .9, "non combacia con la foto"
    assert abs(m.bounds[1][1] - .9) < .03, "assi scambiati"
    assert len(t) <= 40000
assert R.creta(v, t).size == (480, 480)
print("TUTTO OK")
