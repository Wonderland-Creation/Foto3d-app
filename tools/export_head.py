"""
testa.bin versione 2: la testa deformabile di MakeHuman (CC0) con le corrispondenze verso i punti del viso di
MediaPipe trovate da MediaPipe stesso, non più solo con regole geometriche.

  python export_head.py DATA OUT FACE_TASK

  DATA      = cartella makehuman/data (come export_parts.py)
  OUT       = cartella dove scrivere testa.bin, testa.json e le immagini di controllo
  FACE_TASK = face_landmarker.task di MediaPipe (Apache 2.0)

Come funziona
  1. La testa si rende (z-buffer in numpy, pelle color carne, luce da davanti-sopra) in più varianti (base, donna,
     uomo, anziano, tonda, ovale) e da più angoli (dritta, ±20° di lato, ±10° in alto/basso).
  2. MediaPipe trova i 478 punti del viso su ogni immagine. Ogni punto cade su un triangolo della testa: il punto
     corrispondente si riporta sulla testa base (stessi vertici in tutte le varianti) con le coordinate baricentriche.
  3. Per ogni punto di MediaPipe si fa la mediana fra tutte le immagini: se le immagini concordano (dispersione
     sotto il 3% dell'altezza della testa e almeno 3 immagini), il punto entra con il vertice più vicino.
  4. I 21 punti delle regole geometriche (export_parts.head_landmarks) restano com'erano: sono controllati a mano.
     Servono anche da verifica: se MediaPipe li mette lontano dalle regole, qualcosa non va (verso destra/sinistra
     invertito, testa non riconosciuta) e lo script si ferma senza scrivere niente.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_parts as ep  # noqa: E402

SIZE = 640


def rot(yaw_deg, pitch_deg):
    """Rotazione: yaw attorno a Z (su), poi pitch attorno a X. Coordinate app: Z su, davanti −Y."""
    a = np.radians(yaw_deg); b = np.radians(pitch_deg)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return Rx @ Rz


def render(P, F, R, centre, scale):
    """
    Vista ortografica da davanti (la camera sta a −Y e guarda verso +Y; destra dell'immagine = +X, su = +Z).
    Ritorna immagine RGB uint8, id del triangolo per pixel (−1 = sfondo) e la mappa pixel → coordinate (x, z) usata.
    """
    Q = (P - centre) @ R.T
    sx = Q[:, 0] * scale + SIZE / 2
    sy = -Q[:, 2] * scale + SIZE / 2
    depth = Q[:, 1]  # più piccolo = più vicino alla camera
    zbuf = np.full((SIZE, SIZE), np.inf)
    tid = np.full((SIZE, SIZE), -1, np.int64)
    for f, (a, b, c) in enumerate(F):
        xs = (sx[a], sx[b], sx[c]); ys = (sy[a], sy[b], sy[c])
        x0 = max(int(np.floor(min(xs))), 0); x1 = min(int(np.ceil(max(xs))), SIZE - 1)
        y0 = max(int(np.floor(min(ys))), 0); y1 = min(int(np.ceil(max(ys))), SIZE - 1)
        if x1 < x0 or y1 < y0:
            continue
        d = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
        if abs(d) < 1e-12:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        l1 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / d
        l2 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / d
        l3 = 1 - l1 - l2
        inside = (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
        if not inside.any():
            continue
        z = l1 * depth[a] + l2 * depth[b] + l3 * depth[c]
        sub = zbuf[y0:y1 + 1, x0:x1 + 1]
        win = inside & (z < sub)
        sub[win] = z[win]
        tid[y0:y1 + 1, x0:x1 + 1][win] = f
    # luce: normale del triangolo, luce da davanti un po' sopra e a sinistra; retro dei triangoli più scuro (cavità)
    A = Q[F[:, 0]]; B = Q[F[:, 1]]; C = Q[F[:, 2]]
    N = np.cross(B - A, C - A); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    # normali verso l'esterno (il verso dei triangoli non è noto): la testa è quasi convessa, si guarda il centro
    out_dir = (A + B + C) / 3 - Q.mean(0)
    N *= np.where((N * out_dir).sum(1) < 0, -1.0, 1.0)[:, None]
    L = np.array([-0.35, -0.8, 0.5]); L /= np.linalg.norm(L)   # luce davanti (−Y), un po' sopra e a sinistra
    lam = N @ L
    face_cam = N[:, 1] < 0  # normale verso la camera
    shade = np.where(face_cam, 0.3 + 0.7 * np.clip(lam, 0, 1), 0.12)
    skin = np.array([224, 172, 150], np.float64)
    img = np.full((SIZE, SIZE, 3), 118, np.float64)
    m = tid >= 0
    img[m] = skin[None, :] * shade[tid[m]][:, None]
    return np.clip(img, 0, 255).astype(np.uint8), tid, (sx, sy)


def bary(tid_f, F, sx, sy, px, py):
    a, b, c = F[tid_f]
    xs = (sx[a], sx[b], sx[c]); ys = (sy[a], sy[b], sy[c])
    d = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
    l1 = ((ys[1] - ys[2]) * (px - xs[2]) + (xs[2] - xs[1]) * (py - ys[2])) / d
    l2 = ((ys[2] - ys[0]) * (px - xs[2]) + (xs[0] - xs[2]) * (py - ys[2])) / d
    w = np.clip(np.array([l1, l2, 1 - l1 - l2]), 0, 1)
    return w / max(w.sum(), 1e-9)


def main(data, out, task):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode

    base = ep.Base(data)
    F_all = base.faces()
    V = base.V
    ny = base.joint(V, "neck")[1] + 0.05
    hm = V[:, 1] > ny
    keep = hm[F_all].all(1)
    hv = np.unique(F_all[keep])
    remap = -np.ones(len(V), np.int64); remap[hv] = np.arange(len(hv))
    Fh = remap[F_all[keep]]
    rules = ep.head_landmarks(base, V, hv)               # 21 punti, indici nella mesh intera
    rules_h = {k: int(remap[v]) for k, v in rules.items()}
    P0 = ep.to_app(V[hv]).astype(np.float64)

    def delta(t):
        if t in ep.COMPOSITE:
            return sum(w * base.target(n) for n, w in ep.COMPOSITE[t].items())
        return base.target(t)
    D = np.stack([ep.to_app(delta(t)[hv]) for t in ep.HEAD_TARGETS])  # K × n × 3, mm
    names = [t.split("/")[-1].replace(".target", "") for t in ep.HEAD_TARGETS]

    def variant(ws):
        P = P0.copy()
        for n, w in ws.items():
            P += w * D[names.index(n)]
        return P

    variants = {"base": {}, "donna": {"donna": 1.0}, "uomo": {"uomo": 1.0}, "anziano": {"uomo": 0.8, "anziano": 0.8},
                "tonda": {"head-round": 0.8}, "ovale": {"head-oval": 0.8, "donna": 0.5}}
    views = [(0, 0), (-20, 0), (20, 0), (0, -10), (0, 10), (-12, 6), (12, -6)]

    opts = FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(task)), running_mode=RunningMode.IMAGE,
                                 num_faces=1, min_face_detection_confidence=0.2, min_face_presence_confidence=0.2)
    hits = {}          # punto MediaPipe → lista di punti sulla testa base (mm)
    detected = 0; tried = 0
    from PIL import Image, ImageDraw
    with FaceLandmarker.create_from_options(opts) as fl:
        for vname, ws in variants.items():
            P = variant(ws)
            # viso centrato: centro fra gli occhi e il mento, scala per riempire ~70% dell'immagine
            eye_c = (P[rules_h[33]] + P[rules_h[263]]) / 2
            chin = P[rules_h[152]]; top = P[:, 2].max()
            centre = np.array([eye_c[0], eye_c[1], (top + chin[2]) / 2])
            scale = SIZE * 0.72 / (top - P[:, 2].min())
            for (yaw, pitch) in views:
                tried += 1
                R = rot(yaw, pitch)
                img, tid, (sx, sy) = render(P, Fh, R, centre, scale)
                for flip in (False, True):
                    im = img[:, ::-1].copy() if flip else img
                    res = fl.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=im))
                    if not res.face_landmarks:
                        continue
                    pts = res.face_landmarks[0]
                    # verso giusto? l'angolo esterno dell'occhio destro (33) deve cadere sul lato del vertice delle regole
                    def where(i):
                        x = pts[i].x * SIZE; x = SIZE - 1 - x if flip else x
                        return x
                    want = sx[rules_h[33]] < sx[rules_h[263]]
                    if (where(33) < where(263)) != want:
                        continue
                    detected += 1
                    for i, p in enumerate(pts[:468]):
                        x = p.x * SIZE; y = p.y * SIZE
                        if flip:
                            x = SIZE - x
                        xi = int(x); yi = int(y)
                        if not (0 <= xi < SIZE and 0 <= yi < SIZE) or tid[yi, xi] < 0:
                            continue
                        f = tid[yi, xi]
                        w = bary(f, Fh, sx, sy, x, y)
                        hits.setdefault(i, []).append((w[:, None] * P0[Fh[f]]).sum(0))
                    if vname == "base" or (yaw, pitch) == (0, 0):
                        pil = Image.fromarray(im); dr = ImageDraw.Draw(pil)
                        for p in pts:
                            dr.ellipse([p.x * SIZE - 1.5, p.y * SIZE - 1.5, p.x * SIZE + 1.5, p.y * SIZE + 1.5], fill=(0, 255, 0))
                        pil.save(out / f"controllo_{vname}_{yaw}_{pitch}{'_spec' if flip else ''}.png")
                    break
    print(f"immagini: {tried}, viso trovato: {detected}")
    if detected < 6:
        raise SystemExit(f"MediaPipe ha trovato il viso solo in {detected} immagini su {tried}: testa.bin non aggiornata")

    height = P0[:, 2].max() - P0[:, 2].min()
    corr = {}
    spread = {}
    for i, lst in hits.items():
        A = np.array(lst)
        if len(A) < 3:
            continue
        med = np.median(A, 0)
        s = float(np.median(np.linalg.norm(A - med, axis=1)))
        if s > 0.03 * height:
            continue
        v = int(np.argmin(np.linalg.norm(P0 - med, axis=1)))
        if np.linalg.norm(P0[v] - med) > 0.02 * height:
            continue
        corr[i] = v; spread[i] = s / height

    # verifica sui 21 punti delle regole
    diffs = {k: float(np.linalg.norm(P0[corr[k]] - P0[v]) / height) for k, v in rules_h.items() if k in corr}
    print("verifica regole ↔ MediaPipe (frazione dell'altezza):", {k: round(d, 3) for k, d in sorted(diffs.items())})
    if len(diffs) < 12 or np.median(list(diffs.values())) > 0.04:
        raise SystemExit("i punti di MediaPipe non tornano con quelli delle regole: testa.bin non aggiornata")

    final = dict(corr)
    final.update(rules_h)   # le regole vincono sui loro 21 punti
    lmk = sorted(final)
    print(f"corrispondenze: {len(lmk)} (21 dalle regole, {len(lmk) - len(rules_h)} da MediaPipe)")

    Dq = np.round(D * 100).clip(-32767, 32767).astype("<i2")
    head = {"version": 2, "n": int(len(hv)), "t": int(len(Fh)), "k": len(ep.HEAD_TARGETS), "targets": ep.HEAD_TARGETS,
            "landmarks": [[int(k), int(final[k])] for k in lmk],
            "names": {str(k): ep.LM[k] for k in sorted(rules_h)},
            "from_rules": sorted(int(k) for k in rules_h),
            "check": {"images": tried, "detected": detected, "median_rule_diff": float(np.median(list(diffs.values())))},
            "license": "CC0 (MakeHuman); corrispondenze trovate con MediaPipe Face Landmarker (Apache 2.0)",
            "units": "mm, Z su, davanti -Y"}
    js = json.dumps(head, ensure_ascii=False).encode("utf-8")
    with open(out / "testa.bin", "wb") as f:
        f.write(struct.pack("<4sI", b"FD3H", len(js))); f.write(js)
        f.write(P0.astype("<f4").tobytes()); f.write(Fh.astype("<i4").tobytes()); f.write(Dq.tobytes())
    (out / "testa.json").write_text(json.dumps({"version": 2, "landmarks": len(lmk), "size": (out / "testa.bin").stat().st_size}))
    print("scritto", out / "testa.bin", (out / "testa.bin").stat().st_size, "byte")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
