#!/usr/bin/env python3
"""rileva.py <face_landmarker.task>: ogni riga di stdin è «<immagine> <soglia>»; scrive <immagine>.f32 con i 478 punti del viso (x, y, z in pixel), risponde si/no."""
import sys

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision


def detector(task, conf=0.5):
    o = vision.FaceLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_buffer=open(task, "rb").read()), num_faces=2,
                                    min_face_detection_confidence=conf, min_face_presence_confidence=conf)
    return vision.FaceLandmarker.create_from_options(o)


def points(det, rgb):
    h, w = rgb.shape[:2]
    r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    return [np.array([[p.x * w, p.y * h, p.z * w] for p in f], np.float32) for f in r.face_landmarks], r


if __name__ == "__main__":
    dets = {}
    for l in sys.stdin:
        p, c = l.split()
        dets[c] = dets.get(c) or detector(sys.argv[1], float(c))
        f, _ = points(dets[c], cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB))
        if f:
            f[0].astype("<f4").tofile(p + ".f32")
        print("si" if f else "no", flush=True)
