"""impronta.py foto.png uscita.f32 [--pesi cartella]: di cosa parla la foto, in 1024 numeri (il lettore d'immagine di TripoSG, DINOv2: lo stesso che
ha descritto i modelli della Libreria). La foto arriva già 256×256 su bianco. Gira nell'ambiente di TripoSG, dalla sua cartella."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def pronta(im):
    """Come TripoSgEngine.pixels: il centro 224×224, normalizzato."""
    x = np.asarray(im.convert("RGB"), np.float32)[16:240, 16:240] / 255
    return ((x - np.float32([.485, .456, .406])) / np.float32([.229, .224, .225])).transpose(2, 0, 1)[None]


def main():
    import torch
    from transformers import Dinov2Model
    ap = argparse.ArgumentParser()
    ap.add_argument("foto")
    ap.add_argument("esce")
    ap.add_argument("--pesi", default="pretrained_weights/TripoSG")
    a = ap.parse_args()
    rete = Dinov2Model.from_pretrained(Path(a.pesi).resolve(), subfolder="image_encoder_dinov2").eval()
    with torch.no_grad():
        e = rete(torch.from_numpy(pronta(Image.open(a.foto)))).last_hidden_state[0, 0].double().numpy()
    (e / max(1e-6, np.linalg.norm(e))).astype("<f4").tofile(a.esce)


if __name__ == "__main__":
    main()
