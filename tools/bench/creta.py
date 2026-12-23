#!/usr/bin/env python3
"""creta.py <immagine> <uscita.f32> <aiuti>: i 478 punti del viso ritrovati da MediaPipe sulla testa resa in creta (BancoSR, comando innesto)."""
import sys
from pathlib import Path

import cv2

from bench_tripoSR import landmarks

f = landmarks(cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB), Path(sys.argv[3]), "face", 1)
o = Path(sys.argv[2]); o.unlink(missing_ok=True)
if f: f[0].tofile(o)
print("viso trovato sulla creta" if f else "nessun viso sulla creta")
