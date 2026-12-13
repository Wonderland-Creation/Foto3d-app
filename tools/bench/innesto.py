"""Innesto delle teste generate da sole nella forma di gruppo (prova sul banco, prima dell'app).

Idea: TripoSG vede ogni persona dal suo ritaglio e ne fa un viso molto più fedele; quella testa va rimessa nel campo
di gruppo al posto giusto.
  1. posa iniziale dalla foto: il ritaglio (in pixel della foto di gruppo) lega la forma della testa a quella del
     gruppo, entrambe legate ai pixel dal riquadro della sagoma; la profondità dal fronte delle due forme;
  2. rifinitura con un ICP con scala, ristretto alla testa, che scarta le coppie lontane;
  3. fusione dei campi: dentro la testa vale il campo della testa (portato nella griglia di gruppo), ai bordi del
     ritaglio si sfuma verso il campo di gruppo (collo, spalle, vicini).
Convenzione dei campi del banco: F[x, y, z] con x a destra, y in alto, z verso chi guarda, negativo dentro.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


def grid_coords(n, b):
    return np.linspace(-b, b, n, dtype=np.float32)


def silhouette_box(F, b):
    """riquadro (x0, x1, y0, y1) della sagoma vista da davanti (proiezione lungo z)"""
    occ = (F < 0).any(axis=2)
    xs, ys = np.nonzero(occ)
    g = grid_coords(F.shape[0], b)
    return g[xs.min()], g[xs.max()], g[ys.min()], g[ys.max()]


def alpha_box(alpha, thr=8):
    ys, xs = np.nonzero(alpha > thr)
    return xs.min(), xs.max() + 1, ys.min(), ys.max() + 1


def pixel_map(F, b, abox):
    """pixel (u, v) -> (x, y) della forma, dal riquadro della sagoma: scala unica (media dei due lati)"""
    x0, x1, y0, y1 = silhouette_box(F, b)
    u0, u1, v0, v1 = abox
    s = 0.5 * ((x1 - x0) / (u1 - u0) + (y1 - y0) / (v1 - v0))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    cu, cv = (u0 + u1) / 2, (v0 + v1) / 2
    return s, cx, cy, cu, cv  # x = cx + (u - cu) s ; y = cy - (v - cv) s


def front_depth(F, b):
    """profondità del fronte (z massimo dentro) per ogni colonna (x, y); nan dove vuoto"""
    n = F.shape[0]
    g = grid_coords(n, b)
    inside = F < 0
    has = inside.any(2)
    kmax = n - 1 - np.argmax(inside[:, :, ::-1], axis=2)
    z = g[kmax].astype(np.float32)
    z[~has] = np.nan
    return z


def mesh(F, b):
    from skimage import measure
    v, f, _, _ = measure.marching_cubes(F, 0.0)
    v = (v / (F.shape[0] - 1) * 2 * b - b).astype(np.float32)
    return v, f[:, ::-1].astype(np.int32)


def trimmed_icp(src, dst, R, t, s, iters=30, keep=0.8, rotate=True):
    """ICP con scala (Umeyama) da src a dst, partendo da (R, t, s); usa solo le coppie più vicine (keep)"""
    tree = cKDTree(dst)
    for _ in range(iters):
        p = s * src @ R.T + t
        d, j = tree.query(p)
        m = d <= np.quantile(d, keep)
        A, Bp = src[m], dst[j[m]]
        ma, mb = A.mean(0), Bp.mean(0)
        A0, B0 = A - ma, Bp - mb
        if rotate:
            U, S, Vt = np.linalg.svd(B0.T @ A0 / len(A))
            D = np.eye(3)
            D[2, 2] = np.sign(np.linalg.det(U @ Vt))
            R = U @ D @ Vt
            s = float(np.trace(np.diag(S) @ D) / (A0 ** 2).sum(1).mean())
        else:  # solo scala e spostamento (stessa vista: la testa non ruota)
            s = float((A0 * B0).sum() / (A0 ** 2).sum())
        t = mb - s * R @ ma
    return R, t, s, float(np.median(d))


def smooth01(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def sheet_core(F):
    """profondità tipica del velo: mediana del minimo per colonna dove il velo è sottile"""
    m = F.min(2)
    m = m[(m > -3) & (m < 0.5)]
    return float(-np.median(m)) if len(m) else 1.0


def graft(Fg, Fs, b, alpha_g, crop, alpha_s, fade=0.12, icp=True, core=None, log=print, rotate=True, query=None, band=4.0, veil="offset"):
    """Fg: campo di gruppo; Fs: campo della testa; crop = (x0, y0, x1, y1) del ritaglio in pixel della foto di gruppo;
    alpha_g / alpha_s: alfa della foto di gruppo e del ritaglio. Restituisce il campo innestato e la posa."""
    n = Fg.shape[0]
    g = grid_coords(n, b)
    if core is None:
        core = sheet_core(Fg)
    sg, gx, gy, gu, gv = pixel_map(Fg, b, alpha_box(alpha_g))
    a0, a1, b0, b1 = alpha_box(alpha_s)
    ss, sx, sy, su, sv = pixel_map(Fs, b, (a0 + crop[0], a1 + crop[0], b0 + crop[1], b1 + crop[1]))
    k = sg / ss  # unità di gruppo per unità della testa
    # x_g = gx + (u - gu) sg, u = su + (x_s - sx)/ss  ->  x_g = gx + (su - gu) sg + k (x_s - sx)
    tx = gx + (su - gu) * sg - k * sx
    ty = gy - (sv - gv) * sg - k * sy
    # profondità: fronte della testa contro fronte del gruppo, nella parte centrale del ritaglio
    zs = front_depth(Fs, b)
    zg = front_depth(Fg, b)
    cu = np.linspace(crop[0], crop[2], 40)[8:32]
    cv = np.linspace(crop[1], crop[3], 40)[6:28]
    U, V = np.meshgrid(cu, cv, indexing="ij")
    Xg, Yg = gx + (U - gu) * sg, gy - (V - gv) * sg
    Xs, Ys = (Xg - tx) / k, (Yg - ty) / k

    def at(z, X, Y):
        m = z.shape[0]
        i = np.clip(np.round((X + b) / (2 * b) * (m - 1)).astype(int), 0, m - 1)
        j = np.clip(np.round((Y + b) / (2 * b) * (m - 1)).astype(int), 0, m - 1)
        return z[i, j]

    dz = at(zg, Xg, Yg) - k * at(zs, Xs, Ys)
    tz = float(np.nanmedian(dz))
    R = np.eye(3)
    t = np.array([tx, ty, tz])
    log(f"  posa dalla foto: scala {k:.4f}, spostamento {np.round(t, 4).tolist()}")
    # rifinitura: la testa contro il gruppo, solo dentro il ritaglio
    if icp:
        vs, _ = mesh(Fs, b)
        vg, _ = mesh(Fg, b)
        x0g, x1g = gx + (crop[0] - gu) * sg, gx + (crop[2] - gu) * sg
        y1g, y0g = gy - (crop[1] - gv) * sg, gy - (crop[3] - gv) * sg
        mg = (vg[:, 0] > x0g) & (vg[:, 0] < x1g) & (vg[:, 1] > y0g) & (vg[:, 1] < y1g)
        p = k * vs + t
        ms = (p[:, 0] > x0g) & (p[:, 0] < x1g) & (p[:, 1] > y0g + 0.15 * (y1g - y0g)) & (p[:, 1] < y1g)
        rng = np.random.default_rng(0)
        A = vs[ms][rng.choice(ms.sum(), min(30000, ms.sum()), replace=False)]
        Bq = vg[mg][rng.choice(mg.sum(), min(60000, mg.sum()), replace=False)]
        R2, t2, k2, med = trimmed_icp(A, Bq, R, t, k, rotate=rotate)
        log(f"  ICP: scala {k:.4f} -> {k2:.4f}, spostamento {np.round(t2 - t, 4).tolist()}, scarto mediano {med:.4f}")
        R, t, k = R2, t2, k2
    # peso nel piano della foto: 1 dentro il ritaglio, sfuma ai lati e in basso (sopra no: lì c'è solo la testa)
    side = crop[2] - crop[0]
    m = fade * side
    gi = np.arange(n)
    Ug = gu + (g - gx) / sg                      # u di ogni colonna x
    Vg = gv - (g - gy) / sg                      # v di ogni riga y
    wu = smooth01((Ug - crop[0]) / m) * smooth01((crop[2] - Ug) / m)
    wv = smooth01((crop[3] - Vg) / m) * (Vg > crop[1] - m)
    W2 = np.outer(wu, wv)                        # [x, y]
    ii, jj = np.nonzero(W2 > 0)
    Fo = Fg.copy()
    if len(ii) == 0:
        return Fo, (R, t, k)
    kz = np.arange(n)
    # punti della griglia di gruppo nella zona, portati nella testa: p_s = R^T (p_g - t) / k
    P = np.stack(np.broadcast_arrays(g[ii][:, None], g[jj][:, None], g[None, :]), -1).reshape(-1, 3)
    Ps = (P - t) @ R / k
    idx = (Ps + b) / (2 * b) * (Fs.shape[0] - 1)
    if veil == "min":
        # il velo della testa, rimpicciolito di k, diventerebbe più sottile della griglia di gruppo: lo si allarga con
        # un minimo sui 3×3×3 vicini (solo le superfici vere, con il loro velo negativo, si allargano; le valli
        # deboli del campo restano fuori), poi pendenza in unità di gruppo (× k), nessuno spostamento di livello
        Fs = ndimage.minimum_filter(Fs, size=3)
    vals = ndimage.map_coordinates(Fs, idx.T, order=1, mode="constant", cval=np.nan).reshape(len(ii), n)
    if query is not None:
        # come nell'app: vicino alla superficie della testa il decoder si interroga nel punto esatto (la griglia
        # della testa, interpolata, perderebbe il velo sottile)
        flat = vals.reshape(-1)
        near = np.nonzero(np.abs(flat) < band)[0]
        log(f"  punti interrogati esatti: {len(near)}")
        flat[near] = query(Ps[near].astype(np.float32))
        vals = flat.reshape(len(ii), n)
    # il campo è «a buccia»: ≈ g·distanza − c, negativo solo in un velo sottile attorno alla superficie. Rimpicciolita
    # di k, la testa avrebbe un velo k volte più sottile (e la griglia di gruppo non lo vedrebbe più): si riporta la
    # pendenza in unità di gruppo (× k) e si rimette la profondità c del velo che TripoSG dà alla scala del gruppo
    vals = vals * k - (core * (1 - k) if veil == "offset" else 0.0)
    w = np.repeat(W2[ii, jj][:, None], n, 1)
    out = np.isnan(vals)
    w[out] = 0
    vals[out] = 0
    Fo[ii[:, None], jj[:, None], kz[None, :]] = (1 - w) * Fg[ii[:, None], jj[:, None], kz[None, :]] + w * vals
    del gi
    return Fo, (R, t, k)


def solidify(F, tau=2.0, steps=8):
    """Il campo di TripoSG qui è una «buccia»: positivo lontano dalla superficie, anche DENTRO la testa, con una valle
    sottile (≈0) sulla superficie. Per fondere due campi serve un campo pieno: fuori = componente di {F > tau} che
    tocca il bordo del cubo; dentro = le altre componenti; le celle della valle vanno al lato più vicino (crescita
    alternata da fuori e da dentro). Risultato: F fuori, -F dentro: lo zero cade al centro della valle."""
    out = F > tau
    lab, _ = ndimage.label(out)
    edge = np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(),
                                     lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
    E = np.isin(lab, edge[edge > 0])
    I = out & ~E
    del lab
    U = ~out
    st = ndimage.generate_binary_structure(3, 1)
    for _ in range(steps):
        if not U.any():
            break
        nE = ndimage.binary_dilation(E, st) & U
        nI = ndimage.binary_dilation(I, st) & U & ~nE
        if not nE.any() and not nI.any():
            break
        E |= nE
        I |= nI
        U &= ~(nE | nI)
    I |= U  # valle senza lato vicino entro steps celle: dentro
    G = np.where(I, -np.abs(F), np.abs(F)).astype(np.float32)
    return G
