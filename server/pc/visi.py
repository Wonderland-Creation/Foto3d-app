"""visi.py <face_landmarker.task>: tenuto aperto dal motore, gira con il Python del server (dove c'è MediaPipe).
Ogni riga di stdin è «[immagine, soglia]» in JSON; risponde con i visi trovati: [[x, y, z, …] per 478 punti, …] in pixel."""
import json
import sys

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision
from PIL import Image


def main():
    pesi, reti = open(sys.argv[1], "rb").read(), {}
    for riga in sys.stdin:
        foto, soglia = json.loads(riga)
        try:
            if soglia not in reti:
                reti[soglia] = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                    base_options=mpp.BaseOptions(model_asset_buffer=pesi), num_faces=6, min_face_detection_confidence=soglia, min_face_presence_confidence=soglia))
            im = np.array(Image.open(foto).convert("RGB"))
            h, w = im.shape[:2]
            r = reti[soglia].detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=im)).face_landmarks
            esce = [[round(float(v), 3) for p in f for v in (p.x * w, p.y * h, p.z * w)] for f in r]
        except Exception as e:
            print(repr(e), file=sys.stderr, flush=True)
            esce = []
        print("@VISI " + json.dumps(esce), flush=True)


if __name__ == "__main__":
    main()
