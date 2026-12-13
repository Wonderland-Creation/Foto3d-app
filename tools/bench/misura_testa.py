"""Banco dei volti — una testa generata da sola (ritaglio della foto di gruppo), misurata sul suo viso.

Stessa misura di bench_volti.py (dentro il contorno del viso, parte vista dalla camera), ma la forma è quella che
TripoSG fa vedendo solo quella persona: dice quanto viso si guadagnerebbe generando ogni persona a parte.

Uso: python misura_testa.py <rese> <testa-k> <forma .ply> <uscita>
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_triposg as B  # noqa: E402
import bench_volti as BV  # noqa: E402
import volti  # noqa: E402


def main(rese: Path, name: str, ply: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    grp = np.load(rese / "gruppo" / "vero.npz"); P = grp["P"]
    gt = np.load(rese / name / "vero.npz"); box = gt["box"]
    rgba = np.asarray(Image.open(rese / "gruppo" / "foto.png").convert("RGBA")); al = rgba[..., 3]
    rgb = (rgba[..., :3] * (al[..., None] / 255.0) + 255 * (1 - al[..., None] / 255.0)).astype(np.uint8)
    det = volti.landmarker(os.environ.get("FOTO3D_FACE_TASK", "face_landmarker.task"))
    faces = [f for f in volti.find_faces(det, rgb) if box[0] < f[0] < box[2] and box[1] < f[1] < box[3]]
    L = volti.face_points(det, rgb, faces[0])
    oval = L[volti.OVAL, :2]
    v, f = BV.read_ply(ply)
    G, Gn = B.sample_surface(gt["v"], gt["f"], 400_000, 2)
    Pp, Pn = B.sample_surface(v, f, 400_000, 1)
    s0 = float(np.ptp(G, 0).max() / np.ptp(Pp, 0).max())
    t0 = (G.min(0) + G.max(0)) / 2 - s0 * (Pp.min(0) + Pp.max(0)) / 2
    _, (R, t, s) = B.icp_sim(s0 * Pp + t0, G, iters=50)
    R, t, s = R, s * R @ t0 + t, s * s0
    m = BV.face_metrics(s * Pp @ R.T + t, Pn @ R.T, G, Gn, P, rgba.shape[1], [oval])[0]
    B.log(f"{name}: {m}")
    c = oval.mean(0); w = float(np.ptp(oval[:, 0])) * 0.75
    bx = (c[0] - w, c[1] - w, c[0] + w, c[1] + w)
    Image.fromarray(np.concatenate([BV.shade(gt["v"], gt["f"], P, bx), BV.shade(s * v @ R.T + t, f, P, bx)], 1)).save(out / f"{name}.png")
    (out / f"{name}.json").write_text(json.dumps(m))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]))
