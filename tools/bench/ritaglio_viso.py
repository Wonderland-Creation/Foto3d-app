"""Ritaglio della testa come lo farebbe l'app: dal contorno del viso trovato da MediaPipe, non dalla mesh vera.

Quadrato centrato sul viso: sopra 0.9 larghezze di viso (capelli), sotto 0.6 (mento e collo), largo quanto alto.
Sostituisce rese/testa-k/foto.png (vero.npz resta: serve solo a misurare).
Uso: python ritaglio_viso.py <rese> <testa-k>
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import volti  # noqa: E402

SOPRA = float(os.environ.get("FOTO3D_SOPRA", "0.9"))
SOTTO = float(os.environ.get("FOTO3D_SOTTO", "0.6"))
LARGO = float(os.environ.get("FOTO3D_LARGO", "0"))  # larghezza in larghezze di viso (0 = quadrato)


def head_box(oval, W, H):
    w = float(np.ptp(oval[:, 0]))
    cx = float(oval[:, 0].mean())
    y0 = float(oval[:, 1].min()) - SOPRA * w
    y1 = float(oval[:, 1].max()) + SOTTO * w
    s = y1 - y0
    wd = LARGO * w if LARGO > 0 else s
    x0 = cx - wd / 2
    return [int(max(0, round(x0))), int(max(0, round(y0))), int(min(W, round(x0 + wd))), int(min(H, round(y1)))]


def main(rese: Path, name: str):
    gt = np.load(rese / name / "vero.npz"); box = gt["box"]
    im = Image.open(rese / "gruppo" / "foto.png").convert("RGBA")
    rgba = np.asarray(im); al = rgba[..., 3]
    rgb = (rgba[..., :3] * (al[..., None] / 255.0) + 255 * (1 - al[..., None] / 255.0)).astype(np.uint8)
    det = volti.landmarker(os.environ.get("FOTO3D_FACE_TASK", "face_landmarker.task"))
    faces = [f for f in volti.find_faces(det, rgb) if box[0] < f[0] < box[2] and box[1] < f[1] < box[3]]
    L = volti.face_points(det, rgb, faces[0])
    b = head_box(L[volti.OVAL, :2], im.width, im.height)
    im.crop(tuple(b)).save(rese / name / "foto.png")
    (rese / name / "ritaglio.json").write_text(json.dumps({"viso": b, "vero": [int(x) for x in box]}))
    print(name, "ritaglio dal viso", b, "ritaglio dalla mesh vera", list(box))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
