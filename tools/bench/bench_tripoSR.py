"""Banco di TripoSR: la stessa strada dell'app (scontorno, TripoSR, punti del viso e delle mani, profondità) da una foto vera.

Prepara la cartella che «banco sr» (tools/bench/cli/BancoSR.kt, col codice VERO dell'app) legge:
  campo.f32 (n³, densità) · maschera.f32 · foto.txt · visi.f32 / mani.f32 (nell'immagine preparata) · prof.f32 e zona_*.f32 (Depth Anything)

Uso: python bench_tripoSR.py <foto> <cartella TripoSR> <cartella aiuti> <uscita> [griglia]
La cartella TripoSR ha encoder.onnx, decoder.onnx e meta.json (release modello-v1); aiuti è la release aiuti-v1.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

SIZE, RATIO = 512, 0.85


def session(p):
    o = ort.SessionOptions(); o.enable_cpu_mem_arena = False
    return ort.InferenceSession(str(p), o, providers=["CPUExecutionProvider"])


def alpha(rgb, model):
    """OfflineSegmenter: ISNet a 1024, uscita portata a 0..1."""
    x = cv2.resize(rgb, (1024, 1024), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    x = x / max(1, x.max()) - 0.5
    s = session(model)
    o = s.run([s.get_outputs()[0].name], {s.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0].reshape(1024, 1024)
    o = (o - o.min()) / max(1e-6, o.max() - o.min())
    return cv2.resize(o, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)


def clean(a):
    """Segmenter.cleanMask: la zona più grande e quelle vicine non trascurabili."""
    k, lab, st, _ = cv2.connectedComponentsWithStats((a >= 0.5).astype(np.uint8), connectivity=8)
    m = 1 + int(np.argmax(st[1:, 4])); b = st[m]
    gx, gy = b[2] * 0.15, b[3] * 0.15
    keep = [i for i in range(1, k) if i == m or (st[i, 4] >= b[4] * 0.02 and st[i, 0] + st[i, 2] >= b[0] - gx and st[i, 0] <= b[0] + b[2] + gx
                                                and st[i, 1] + st[i, 3] >= b[1] - gy and st[i, 1] <= b[1] + b[3] + gy)]
    H, W = a.shape
    x0 = min(st[i, 0] for i in keep) - 2; y0 = min(st[i, 1] for i in keep) - 2
    x1 = max(st[i, 0] + st[i, 2] for i in keep) + 1; y1 = max(st[i, 1] + st[i, 3] for i in keep) + 1
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W - 1, x1), min(H - 1, y1)
    a = np.where((lab > 0) & ~np.isin(lab, keep), 0, a)
    o = np.zeros_like(a); o[y0:y1 + 1, x0:x1 + 1] = a[y0:y1 + 1, x0:x1 + 1]
    return o, (x0, y0, x1 - x0 + 1, y1 - y0 + 1)


def prepare(rgb, a):
    a, (x0, y0, cw, ch) = clean(a)
    side = int(np.ceil(max(cw, ch) / RATIO))
    ox, oy = (side - cw) // 2, (side - ch) // 2
    sq = np.zeros((side, side), np.float32); im = np.full((side, side, 3), 128 / 255, np.float32)
    c = a[y0:y0 + ch, x0:x0 + cw]; sq[oy:oy + ch, ox:ox + cw] = c
    im[oy:oy + ch, ox:ox + cw] = rgb[y0:y0 + ch, x0:x0 + cw] / 255 * c[..., None] + 128 / 255 * (1 - c[..., None])
    it = cv2.INTER_AREA if side > SIZE else cv2.INTER_LINEAR
    return cv2.resize(im, (SIZE, SIZE), interpolation=it), cv2.resize(sq, (SIZE, SIZE), interpolation=it), (x0, y0, cw, ch, side)


def landmarks(rgb, d, kind, k):
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    H, W = rgb.shape[:2]
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    b = mpp.BaseOptions(model_asset_buffer=Path(d / f"{kind}_landmarker.task").read_bytes())
    if kind == "face":
        with vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=b, num_faces=k)) as det:
            r = det.detect(img).face_landmarks
    else:
        with vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(base_options=b, num_hands=k)) as det:
            r = det.detect(img).hand_landmarks
    return [np.array([[p.x * W, p.y * H, p.z * W] for p in f], np.float32) for f in r]


def find_faces(rgb, d, most=8):
    """HeadGraft.find + points: visi sulla foto intera e a riquadri (1/2 e 1/3 del lato), poi i punti dal ritaglio ingrandito."""
    H, W = rgb.shape[:2]; tiles = [(0, 0, W, H)]
    for div in (2, 3):
        t = max(W, H) // div; st = max(1, t // 2)
        tiles += [(x, y, min(t, W - x), min(t, H - y)) for y in range(0, max(0, H - t) + 1, st) for x in range(0, max(0, W - t) + 1, st)]
    out = []
    for x, y, w, h in tiles:
        for p in landmarks(rgb[y:y + h, x:x + w], d, "face", 6):
            lo, hi = p[:, :2].min(0), p[:, :2].max(0); c = (lo + hi) / 2 + (x, y); s = float((hi - lo).max())
            if all(np.hypot(*(c - o[0])) > 0.5 * max(s, o[1]) for o in out): out.append((c, s))
    res = []
    for c, s in out[:most]:
        side = max(16, round(2 * s)); x0, y0 = round(c[0] - side / 2), round(c[1] - 0.05 * s - side / 2)
        crop = cv2.warpAffine(rgb, np.float32([[512 / side, 0, -x0 * 512 / side], [0, 512 / side, -y0 * 512 / side]]), (512, 512), borderValue=(255, 255, 255))
        f = landmarks(crop, d, "face", 6)
        if f:
            q = min(f, key=lambda p: np.hypot(*(p[:, :2].mean(0) - 256))) * side / 512; q[:, 0] += x0; q[:, 1] += y0; res.append(q)
    return res


def refine(rgb, d, kind, p, grow, out):
    """GuideRunner.refinePoints: i punti rifatti su un ritaglio ingrandito."""
    lo, hi = p[:, :2].min(0), p[:, :2].max(0); c = (lo + hi) / 2; side = float((hi - lo).max() * grow)
    if side >= out or side < 8: return p
    M = np.float32([[out / side, 0, -(c[0] - side / 2) * out / side], [0, out / side, -(c[1] - side / 2) * out / side]])
    crop = cv2.warpAffine(rgb, M, (out, out), flags=cv2.INTER_LINEAR, borderValue=(128, 128, 128))
    f = landmarks(crop, d, kind, 1)
    if not f or f[0].shape != p.shape: return p
    q = f[0] * side / out; q[:, 0] += c[0] - side / 2; q[:, 1] += c[1] - side / 2
    l2, h2 = q[:, :2].min(0), q[:, :2].max(0); os, ns = (hi - lo).max(), (h2 - l2).max()
    return q if 0.7 <= ns / os <= 1.4 and np.hypot(*((l2 + h2) / 2 - c)) < os * 0.25 else p


def main():
    photo, sr, aid, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    n = int(sys.argv[5]) if len(sys.argv) > 5 else 257
    nf = int(sys.argv[6]) if len(sys.argv) > 6 else 0   # griglia fine: fa da «domanda al motore» per rifinitura e scalpello
    out.mkdir(parents=True, exist_ok=True)
    im = cv2.imread(photo, cv2.IMREAD_UNCHANGED); rgb = cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2RGB); H, W = rgb.shape[:2]
    a = im[..., 3].astype(np.float32) / 255 if im.shape[2] == 4 else alpha(rgb, aid / "isnet_general_use.onnx")
    x, m, (x0, y0, cw, ch, side) = prepare(rgb, a)
    cv2.imwrite(str(out / "preparata.png"), (x[..., ::-1] * 255).astype(np.uint8))
    (rgb.astype("<f4") / 255).tofile(out / "rgb.f32")
    (out / "foto.txt").write_text(f"{SIZE} {x0} {y0} {cw} {ch} {side} {W} {H}")
    m.astype("<f4").tofile(out / "maschera.f32")
    # profondità: la foto intera e i ritagli di visi e mani
    to = lambda p: np.stack([(p[:, 0] - x0 + (side - cw) / 2) * SIZE / side, (p[:, 1] - y0 + (side - ch) / 2) * SIZE / side, p[:, 2] * SIZE / side], 1).astype("<f4")
    F = [refine(rgb, aid, "face", p, 1.7, 768) for p in find_faces(rgb, aid, 4)]
    M = [refine(rgb, aid, "hand", p, 1.9, 512) for p in landmarks(rgb, aid, "hand", 2)]
    for f in out.glob("*_[0-9].f32"): f.unlink()
    dep = session(aid / "depth_anything_v2_small.onnx"); inp = dep.get_inputs()[0].name
    def depth(img):
        y = cv2.resize(img, (518, 518), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        y = (y - np.float32([.485, .456, .406])) / np.float32([.229, .224, .225])
        return dep.run(None, {inp: y.transpose(2, 0, 1)[None]})[0].reshape(518, 518).astype("<f4")
    depth(x).tofile(out / "prof.f32")
    for kind, L, g in (("viso", F, 1.35), ("mano", M, 1.5)):
        for k, p in enumerate(L):
            to(p).tofile(out / f"{kind}_{k}.f32")
            lo, hi = p[:, :2].min(0), p[:, :2].max(0); c = (lo + hi) / 2; s = max(float((hi - lo).max() * g), 16.0)
            A = np.float32([[518 / s, 0, -(c[0] - s / 2) * 518 / s], [0, 518 / s, -(c[1] - s / 2) * 518 / s]])
            crop = cv2.warpAffine(rgb, A, (518, 518), flags=cv2.INTER_LINEAR, borderValue=(128, 128, 128)).astype(np.float32) / 255
            np.concatenate([np.float32([c[0] - s / 2, c[1] - s / 2, s]), depth(crop).ravel()]).astype("<f4").tofile(out / f"zona_{kind}_{k}.f32")
    print(f"visi {len(F)}, mani {len(M)}, riquadro {cw}×{ch} da ({x0},{y0}) su {W}×{H}", flush=True)
    # TripoSR
    enc = session(sr / "encoder.onnx")
    codes = enc.run(None, {"image": x.astype(np.float32)[None]})[0]; del enc
    dec = session(sr / "decoder.onnx"); r = 0.87
    def field(n):
        t = np.linspace(-r, r, n, dtype=np.float32); g = np.empty(n ** 3, "<f4")
        yy, xx = np.meshgrid(t, t, indexing="ij"); pl = np.stack([xx.ravel(), yy.ravel(), np.zeros(n * n, np.float32)], 1)
        for k in range(n):
            pl[:, 2] = t[k]; g[k * n * n:(k + 1) * n * n] = dec.run(None, {"scene_codes": codes, "positions": pl})[0].ravel()
        return g
    g = field(n); g.tofile(out / "campo.f32"); (out / "campo.txt").write_text(f"{n} {n} {r} 25.0")
    if nf:
        # la griglia fine serve solo vicino alla superficie: altrove basta quella normale ingrandita
        from scipy.ndimage import binary_dilation, zoom
        on = (g > 25).reshape(n, n, n); band = binary_dilation(on, iterations=4) & binary_dilation(~on, iterations=4)
        z = np.clip(np.round(np.arange(nf) * (n - 1) / (nf - 1)).astype(int), 0, n - 1); band = band[np.ix_(z, z, z)]
        F = zoom(np.minimum(g, 1000).reshape(n, n, n), nf / n, order=1, grid_mode=False)[:nf, :nf, :nf].astype("<f4").copy()
        t = np.linspace(-r, r, nf, dtype=np.float32); K, J, I = np.nonzero(band)
        for q in range(0, len(K), 262144):
            c = slice(q, q + 262144); F[K[c], J[c], I[c]] = np.minimum(dec.run(None, {"scene_codes": codes, "positions": np.stack([t[I[c]], t[J[c]], t[K[c]]], 1)})[0].ravel(), 1000)
        F.tofile(out / "fine.f32"); print(f"griglia fine: {band.mean():.1%} delle celle", flush=True)
    print("campo", g.min(), g.max(), "pieno", (g > 25).mean(), flush=True)


if __name__ == "__main__":
    main()
