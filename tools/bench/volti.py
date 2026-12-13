"""Banco dei volti — strada 2: il rilievo del viso dai 478 punti di MediaPipe, sul ritaglio ingrandito.

TripoSG legge la foto a 224 pixel: in una foto di gruppo ogni viso è largo ~30 pixel e la forma del viso esce
impastata. Qui, per ogni viso:
  1. lo si trova anche quando è piccolo (MediaPipe sulla foto intera perde i visi piccoli: si cerca anche a riquadri);
  2. si ritaglia dalla foto a piena risoluzione e si ingrandisce, così MediaPipe dà 478 punti 3D precisi;
  3. i punti si portano nello spazio della forma (scala dalla sagoma, profondità agganciata al davanti della forma);
  4. il davanti del viso della forma si sposta lungo la profondità fino al rilievo dei punti, con un peso morbido che
     va a zero sul contorno del viso e dietro la superficie: niente cuciture, il resto della forma non si tocca.

Sistema di TripoSG: x destra, y su, z verso chi guarda. Foto: u destra, v giù (pixel).
"""
import json
from pathlib import Path

import numpy as np

# contorno del viso di MediaPipe (FACE_OVAL), in ordine
OVAL = np.array([10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
                 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109])


# ------------------------------------------------------------------ visi
def landmarker(task, n=6):
    import mediapipe as mp  # noqa: F401
    from mediapipe.tasks.python import BaseOptions, vision
    o = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(task)), num_faces=n)
    return vision.FaceLandmarker.create_from_options(o)


def _detect(det, rgb):
    import mediapipe as mp
    h, w = rgb.shape[:2]
    r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    return [np.array([[p.x * w, p.y * h, p.z * w] for p in f], np.float64) for f in r.face_landmarks]


def find_faces(det, rgb):
    """Riquadri dei visi (cx, cy, lato) nella foto intera: foto intera più riquadri sovrapposti di 1/2 e 1/3."""
    H, W = rgb.shape[:2]
    out = []
    tiles = [(0, 0, W, H)]
    for div in (2, 3):
        T = int(max(W, H) / div)
        for y in range(0, max(1, H - T + 1), max(1, T // 2)):
            for x in range(0, max(1, W - T + 1), max(1, T // 2)):
                tiles.append((x, y, min(T, W - x), min(T, H - y)))
    for (x, y, w, h) in tiles:
        for f in _detect(det, rgb[y:y + h, x:x + w]):
            lo, hi = f[:, :2].min(0) + [x, y], f[:, :2].max(0) + [x, y]
            c = (lo + hi) / 2; s = float((hi - lo).max())
            if all(np.hypot(*(c - o[:2])) > 0.5 * max(s, o[2]) for o in out):
                out.append((float(c[0]), float(c[1]), s))
    return out


def face_points(det, rgb, face, side_px=512):
    """478 punti del viso dal ritaglio ingrandito, riportati in pixel della foto intera (z nella stessa scala)."""
    from PIL import Image
    cx, cy, s = face
    side = int(round(2.0 * s))
    x0 = int(round(cx - side / 2)); y0 = int(round(cy - 0.05 * s - side / 2))
    im = Image.fromarray(rgb).crop((x0, y0, x0 + side, y0 + side)).resize((side_px, side_px), Image.LANCZOS)
    found = _detect(det, np.asarray(im))
    if not found:
        return None
    # il viso più vicino al centro del ritaglio
    f = min(found, key=lambda p: np.hypot(*(p[:, :2].mean(0) - side_px / 2)))
    k = side / side_px
    return np.stack([x0 + f[:, 0] * k, y0 + f[:, 1] * k, f[:, 2] * k], 1)


# ------------------------------------------------------------------ dalla foto alla forma
def frame(v, alpha):
    """Pixel → (x, y) della forma: si allinea il riquadro della sagoma della forma (vista da davanti) a quello della
    foto. Ritorna (a, bu, bv) con x = a·u + bu, y = −a·v + bv."""
    ys, xs = np.nonzero(alpha > 8)
    u0, u1, v0, v1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    X0, X1 = v[:, 0].min(), v[:, 0].max(); Y0, Y1 = v[:, 1].min(), v[:, 1].max()
    a = 0.5 * ((X1 - X0) / (u1 - u0) + (Y1 - Y0) / (v1 - v0))
    bu = (X0 + X1) / 2 - a * (u0 + u1) / 2
    bv = (Y0 + Y1) / 2 + a * (v0 + v1) / 2
    return a, bu, bv


def front_depth(v, f, x0, y0, step, nx, ny, n=3_000_000, seed=0):
    """Profondità del davanti (z più grande) su una griglia regolare, da punti fitti sulla superficie."""
    rng = np.random.default_rng(seed)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    fi = rng.choice(len(f), n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n); s = np.sqrt(r1)
    p = (1 - s)[:, None] * a[fi] + (s * (1 - r2))[:, None] * b[fi] + (s * r2)[:, None] * c[fi]
    i = np.floor((p[:, 0] - x0) / step).astype(int); j = np.floor((p[:, 1] - y0) / step).astype(int)
    ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
    D = np.full(nx * ny, -np.inf)
    np.maximum.at(D, j[ok] * nx + i[ok], p[ok, 2])
    return D.reshape(ny, nx)


TRI = np.array(json.loads((Path(__file__).resolve().parent / "viso_triangoli.json").read_text())["triangoli"], np.int64)


def raster(X, Y, Z, lo, step, nx, ny):
    """Z interpolato sulla griglia (centri delle celle) dentro i triangoli del viso; NaN fuori."""
    out = np.full((ny, nx), np.nan)
    for a, b, c in TRI:
        xs = np.array([X[a], X[b], X[c]]); ys = np.array([Y[a], Y[b], Y[c]])
        i0 = max(int(np.floor((xs.min() - lo[0]) / step - 0.5)), 0); i1 = min(int(np.ceil((xs.max() - lo[0]) / step - 0.5)), nx - 1)
        j0 = max(int(np.floor((ys.min() - lo[1]) / step - 0.5)), 0); j1 = min(int(np.ceil((ys.max() - lo[1]) / step - 0.5)), ny - 1)
        if i1 < i0 or j1 < j0:
            continue
        gx, gy = np.meshgrid(lo[0] + (np.arange(i0, i1 + 1) + 0.5) * step, lo[1] + (np.arange(j0, j1 + 1) + 0.5) * step)
        d = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
        if abs(d) < 1e-15:
            continue
        w0 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / d
        w1 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / d
        w2 = 1 - w0 - w1
        m = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        sub = out[j0:j1 + 1, i0:i1 + 1]
        sub[m] = (w0 * Z[a] + w1 * Z[b] + w2 * Z[c])[m]
    return out


def poly_dist(px, py, poly):
    """Distanza dal contorno del poligono (dai suoi lati)."""
    d = np.full(px.shape, np.inf)
    n = len(poly)
    for k in range(n):
        xa, ya = poly[k]; xb, yb = poly[(k + 1) % n]
        ex, ey = xb - xa, yb - ya
        t = np.clip(((px - xa) * ex + (py - ya) * ey) / max(ex * ex + ey * ey, 1e-18), 0, 1)
        d = np.minimum(d, np.hypot(px - xa - t * ex, py - ya - t * ey))
    return d


def _in_poly(px, py, poly):
    """Punti dentro un poligono (pari/dispari)."""
    inside = np.zeros(px.shape, bool)
    n = len(poly)
    for k in range(n):
        xa, ya = poly[k]; xb, yb = poly[(k + 1) % n]
        cond = ((ya > py) != (yb > py)) & (px < (xb - xa) * (py - ya) / np.where(yb == ya, 1e-12, yb - ya) + xa)
        inside ^= cond
    return inside


def relief(v, f, lms, alpha, inner=0.55, back=0.35):
    """
    Sposta il davanti dei visi della forma (v, f) sul rilievo dei punti di MediaPipe. lms = lista di (478, 3) in
    pixel della foto intera. inner = frazione del viso (dal centro) dove il rilievo pesa pieno; back = profondità,
    in frazioni della larghezza del viso, oltre la quale la forma non si tocca più. Ritorna i nuovi vertici e note.
    """
    from scipy import ndimage
    a, bu, bv = frame(v, alpha)
    V = v.copy()
    notes = []
    for li, L in enumerate(lms):
        X = a * L[:, 0] + bu; Y = -a * L[:, 1] + bv; Zr = -a * L[:, 2]  # z di MediaPipe: negativo = vicino
        oval = np.stack([X[OVAL], Y[OVAL]], 1)
        width = float(np.ptp(oval[:, 0]))
        # griglia locale attorno al viso
        lo = oval.min(0) - 0.15 * width; hi = oval.max(0) + 0.15 * width
        step = width / 120
        nx = int(np.ceil((hi[0] - lo[0]) / step)) + 1; ny = int(np.ceil((hi[1] - lo[1]) / step)) + 1
        gx = lo[0] + (np.arange(nx) + 0.5) * step; gy = lo[1] + (np.arange(ny) + 0.5) * step
        GX, GY = np.meshgrid(gx, gy)
        D0 = front_depth(v, f, lo[0], lo[1], step, nx, ny)
        D0 = np.where(np.isfinite(D0), D0, np.nan)
        # buchi piccoli della mappa di profondità
        if np.isnan(D0).any():
            idx = ndimage.distance_transform_edt(np.isnan(D0), return_distances=False, return_indices=True)
            D0 = D0[tuple(idx)]
        inside = _in_poly(GX, GY, oval)
        # rilievo dei punti sulla griglia (interpolazione lineare sui 898 triangoli del viso di MediaPipe)
        Zf = raster(X, Y, Zr, lo, step, nx, ny)
        ok = inside & np.isfinite(Zf)
        if ok.sum() < 200:
            notes.append(f"viso {li}: punti insufficienti, lasciato com'era"); continue
        # profondità: si aggancia il rilievo alla forma sulla parte centrale del viso (mediana degli scarti)
        dist = ndimage.distance_transform_edt(inside) * step  # distanza dal contorno, nello spazio della forma
        core = ok & (dist > 0.25 * width)
        off = float(np.median(D0[core] - Zf[core]))
        Zf = Zf + off
        # peso: 0 sul contorno, 1 da «inner» metà larghezza verso il centro, morbido (smoothstep)
        t = np.clip(dist / (inner * 0.5 * width), 0, 1)
        w = np.where(ok, t * t * (3 - 2 * t), 0.0)
        # la mappa del davanti è a gradini (punti contati per cella): si liscia prima di farne la differenza
        D0s = ndimage.gaussian_filter(D0, 1.5)
        delta = np.where(ok, (Zf - D0s) * w, 0.0)
        delta = ndimage.gaussian_filter(delta, 1.0)
        # spostamento dei vertici del davanti (lettura bilineare): pieno sulla superficie, a zero a «back» dietro
        ci = (V[:, 0] - lo[0]) / step - 0.5; cj = (V[:, 1] - lo[1]) / step - 0.5
        m = (ci >= 0) & (ci <= nx - 1) & (cj >= 0) & (cj <= ny - 1)
        d0 = np.where(m, ndimage.map_coordinates(D0s, [cj, ci], order=1, mode="nearest"), -np.inf)
        dz = np.where(m, ndimage.map_coordinates(delta, [cj, ci], order=1, mode="nearest"), 0.0)
        below = np.clip((d0 - V[:, 2]) / (back * width), 0, 1)
        fall = 1 - below * below * (3 - 2 * below)
        V[:, 2] += (dz * fall).astype(V.dtype)
        notes.append(f"viso {li}: larghezza {width:.3f}, spostamento medio {1000 * np.abs(delta[ok]).mean() / width:.1f}‰ "
                     f"della larghezza, massimo {1000 * np.abs(delta[ok]).max() / width:.1f}‰")
    return V, notes


# ------------------------------------------------------------------ come nell'app: sulla griglia del campo
def front_from_grid(F, b, inside_neg=True):
    """Profondità del davanti (z più grande dentro) per ogni colonna (x, y) della griglia; −inf dove non c'è forma."""
    n = F.shape[0]
    ins = F < 0 if inside_neg else F > 0
    st = 2 * b / (n - 1)
    any_in = ins.any(2)
    # ultimo indice dentro lungo z
    k = n - 1 - np.argmax(ins[:, :, ::-1], axis=2)
    D = np.full((n, n), -np.inf)
    ii, jj = np.nonzero(any_in)
    kk = k[ii, jj]
    z = -b + kk * st
    # mezzo passo più in là: dove il campo passa per zero fra kk e kk+1
    nxt = np.minimum(kk + 1, n - 1)
    f0 = F[ii, jj, kk]; f1 = F[ii, jj, nxt]
    t = np.where((nxt > kk) & (f1 != f0), np.clip(f0 / (f0 - f1), 0, 1), 0)
    D[ii, jj] = z + t * st
    return D  # indice [i (x), j (y)]


def align_face(X, Y, Zr, Ds, b, st, width):
    """
    Allineamento del singolo viso: spostamento (dx, dy) e scala s attorno al centro del viso che fanno combaciare il
    rilievo dei punti col davanti della forma (scarto mediano assoluto sui punti interni, profondità agganciata).
    """
    from scipy import ndimage
    cx, cy = X[OVAL].mean(), Y[OVAL].mean()
    oval = np.stack([X[OVAL], Y[OVAL]], 1)
    inner_pts = np.nonzero(poly_dist(X[:468], Y[:468], oval) > 0.12 * width)[0]

    def cost(dx, dy, sc):
        x = cx + sc * (X[inner_pts] - cx) + dx; y = cy + sc * (Y[inner_pts] - cy) + dy; z = sc * Zr[inner_pts]
        d0 = ndimage.map_coordinates(Ds, [(x + b) / st, (y + b) / st], order=1, mode="nearest")
        r = d0 - z
        return float(np.median(np.abs(r - np.median(r))))

    best = (cost(0, 0, 1), 0.0, 0.0, 1.0)
    for step in (0.04, 0.015, 0.005):
        c0 = best
        for sc in (c0[3] * (1 - step), c0[3], c0[3] * (1 + step)):
            for dx in np.arange(-3, 4) * step * width + c0[1]:
                for dy in np.arange(-3, 4) * step * width + c0[2]:
                    if abs(dx) > 0.15 * width or abs(dy) > 0.15 * width or not 0.85 < sc < 1.15:
                        continue
                    c = cost(dx, dy, sc)
                    if c < best[0]:
                        best = (c, float(dx), float(dy), float(sc))
    _, dx, dy, sc = best
    return cx + sc * (X - cx) + dx, cy + sc * (Y - cy) + dy, sc * Zr, best


def relief_grid(F, b, lms, alpha, inside_neg=True, inner=0.55, back=0.35, align=False, hp=None, strength=1.0):
    """
    Come relief(), ma sul campo campionato F (n³, indice [x, y, z] sul cubo [−b, b]³): il campo si sposta lungo z,
    F'(x, y, z) = F(x, y, z − d(x, y, z)), poi la superficie si estrae come sempre. È quello che fa l'app.
    """
    from scipy import ndimage
    n = F.shape[0]
    st = 2 * b / (n - 1)
    D = front_from_grid(F, b, inside_neg)
    cols = np.isfinite(D)
    gi, gj = np.nonzero(cols)
    # riquadro della sagoma (x, y) ↔ riquadro della foto
    ys, xs = np.nonzero(alpha > 8)
    u0, u1, v0, v1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    X0, X1 = -b + gi.min() * st, -b + gi.max() * st
    Y0, Y1 = -b + gj.min() * st, -b + gj.max() * st
    a = 0.5 * ((X1 - X0) / (u1 - u0) + (Y1 - Y0) / (v1 - v0))
    bu = (X0 + X1) / 2 - a * (u0 + u1) / 2
    bv = (Y0 + Y1) / 2 + a * (v0 + v1) / 2
    Dfill = D.copy()
    if (~cols).any():
        idx = ndimage.distance_transform_edt(~cols, return_distances=False, return_indices=True)
        Dfill = D[tuple(idx)]
    Ds = ndimage.gaussian_filter(Dfill, 0.7)
    delta = np.zeros((n, n)); wsum = np.zeros((n, n)); front = np.full((n, n), -np.inf)
    gx = -b + np.arange(n) * st
    GX, GY = np.meshgrid(gx, gx, indexing="ij")  # [i, j]
    notes = []
    for li, L in enumerate(lms):
        X = a * L[:, 0] + bu; Y = -a * L[:, 1] + bv; Zr = -a * L[:, 2]
        width = float(np.ptp(X[OVAL]))
        if align:
            X, Y, Zr, best = align_face(X, Y, Zr, Ds, b, st, width)
            notes.append(f"viso {li}: allineato dx {100 * best[1] / width:+.1f}% dy {100 * best[2] / width:+.1f}% "
                         f"scala {best[3]:.3f}, scarto {100 * best[0] / width:.2f}%")
        oval = np.stack([X[OVAL], Y[OVAL]], 1)
        width = float(np.ptp(oval[:, 0]))
        # griglia fine locale per il rilievo (le celle del campo sono larghe: ~width/50)
        fs = width / 160
        lo = oval.min(0) - 0.1 * width
        nx = int(np.ceil((np.ptp(oval[:, 0]) + 0.2 * width) / fs)) + 1; ny = int(np.ceil((np.ptp(oval[:, 1]) + 0.2 * width) / fs)) + 1
        Zf = raster(X, Y, Zr, lo, fs, nx, ny)
        fx = lo[0] + (np.arange(nx) + 0.5) * fs; fy = lo[1] + (np.arange(ny) + 0.5) * fs
        FX, FY = np.meshgrid(fx, fy)
        inside = _in_poly(FX, FY, oval)
        ok = inside & np.isfinite(Zf)
        if ok.sum() < 200:
            notes.append(f"viso {li}: punti insufficienti"); continue
        D0 = ndimage.map_coordinates(Ds, [(FX - (-b)) / st, (FY - (-b)) / st], order=1, mode="nearest")
        dist = np.where(inside, poly_dist(FX, FY, oval), 0.0)
        core = ok & (dist > 0.25 * width)
        off = float(np.median(D0[core] - Zf[core]))
        Zf = Zf + off
        if hp:
            # solo il dettaglio fine dei punti: la forma d'insieme resta quella del motore
            sig = hp * width / fs
            Zfill = np.where(ok, Zf, D0)
            Zf = ndimage.gaussian_filter(D0, sig) + (Zfill - ndimage.gaussian_filter(Zfill, sig))
        t = np.clip(dist / (inner * 0.5 * width), 0, 1)
        w = np.where(ok, t * t * (3 - 2 * t), 0.0)
        dl = np.where(ok, (Zf - D0) * strength, 0.0)
        # sulla griglia del campo: media pesata del rilievo fine nelle celle (lettura con area)
        ci = np.clip(np.round((FX - (-b)) / st).astype(int), 0, n - 1); cj = np.clip(np.round((FY - (-b)) / st).astype(int), 0, n - 1)
        np.add.at(delta, (ci[ok], cj[ok]), (dl * w)[ok]); np.add.at(wsum, (ci[ok], cj[ok]), np.ones(ok.sum()))
        notes.append(f"viso {li}: larghezza {width:.3f} ({width / st:.0f} celle), rilievo agganciato con scarto mediano, "
                     f"spostamento medio {1000 * np.abs(dl[ok] * w[ok]).mean() / width:.1f}‰ della larghezza")
        front = np.maximum(front, np.where(wsum > 0, Ds, -np.inf))
    d = np.where(wsum > 0, delta / np.maximum(wsum, 1), 0.0)
    d = ndimage.gaussian_filter(d, 0.6)
    if not np.any(d):
        return F, notes
    # F'(x, y, z) = F(x, y, z − d·caduta), caduta = 1 sul davanti, 0 a «back» larghezze dietro
    width_max = max(float(np.ptp((a * L[OVAL, 0]))) for L in lms)
    zz = -b + np.arange(n) * st
    F2 = F.copy()
    ii, jj = np.nonzero(np.abs(d) > 1e-6)
    for i, j in zip(ii, jj):
        below = np.clip((Ds[i, j] - zz) / (back * width_max), 0, 1)
        fall = 1 - below * below * (3 - 2 * below)
        zsrc = zz - d[i, j] * fall
        F2[i, j] = np.interp(zsrc, zz, F[i, j])
    return F2, notes
