"""nuca_finta.py <cartella> <mesh> <forza> <uscita>: stampa sulla nuca di una forma buona il rilievo del suo stesso davanti (occhi, occhiali, naso), come
fa a volte TripoSG. La nuca di partenza è la verità: si misura quanto Nape.clean ci torna."""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_rilievo as R  # noqa: E402
import bench_viso as V  # noqa: E402

S = 700


def depth(v, f, back):
    """altezza della superficie vista da davanti o da dietro (non specchiata), griglia S×S su [-0.55, 0.55]"""
    _, P = V.raster(v, f, 180 if back else 0, S, 1 / 1.1, 0.0, 0.0)
    P = P[..., 2]
    return -P[:, ::-1] if back else P


def main(d, name, k, out):
    v, f = R.read_bin(d / f"mesh_{name}.bin")
    a = np.array([float(x) for x in (d / "vista.txt").read_text().split()]); pts = np.fromfile(d / "viso.f32", "<f4").reshape(-1, 3)[:468]
    c, sc = (v.min(0) + v.max(0)) / 2, np.ptp(v, axis=0).max(); q = (v - c) / sc
    unit = 1 / abs(a[4]) / a[12]; w = np.ptp(pts[:, 0]) * unit / sc
    # centro del viso nel modello (y, z dell'app = x, y di TripoSG), camera quasi dritta
    dy, hx, hy = a[1], a[2], a[3]; h = ((pts[:, 0].mean() - a[10]) / a[12] - a[5]) / a[4]; z = ((pts[:, 1].mean() - a[11]) / a[12] - a[7]) / a[6]
    F, B = depth(q, f, False), depth(q, f, True); ny = hy * h + dy * 0.0; cx, cy = (ny - c[0]) / sc, (z - c[1]) / sc
    n = lambda x: (x / 1.1 + 0.5) * S  # noqa: E731
    yy, xx = np.mgrid[0:S, 0:S]; X, Y = ((xx + .5) / S - .5) * 1.1, (.5 - (yy + .5) / S) * 1.1
    r = np.hypot((X - cx) / (0.62 * w), (Y - cy) / (0.75 * w)); m = np.isfinite(F).astype(float); s = 0.3 * w / 1.1 * S
    hp = np.where(m > 0, F, 0); low = gaussian_filter(hp, s) / np.maximum(gaussian_filter(m, s), 1e-3); rel = np.where(m > 0, F - low, 0) * np.clip((1.25 - r) / 0.25, 0, 1)
    P = np.stack([(0.5 - q[:, 1] / 1.1) * S - .5, n(q[:, 0]) - .5]); bz = map_coordinates(np.nan_to_num(B, nan=9.), P, order=1, mode="nearest")
    on = np.abs(-q[:, 2] - bz) < 0.02; add = map_coordinates(rel, P, order=1, mode="nearest") * on * k
    o = v.copy(); o[:, 2] -= add * sc
    R.write_bin(d / f"mesh_{out}.bin", o.astype(np.float32), f); print(f"{out}: rilievo finto fino a {np.abs(add).max() / w:.3f} larghezze di viso, {int((np.abs(add) > .002 * w).sum())} vertici")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], float(sys.argv[3]), sys.argv[4])
