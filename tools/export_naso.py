#!/usr/bin/env python3
"""Il naso dei modelli a colori (server/naso.bin), ricavato da ICT-FaceKit: dorso, punta, ali, columella e narici cave medie di scansioni vere, con le forme che
può prendere. ICT-FaceKit, © 2020 USC Institute for Creative Technologies, licenza MIT.

  python tools/export_naso.py CARTELLA      dove CARTELLA/ contiene i .obj di https://github.com/ICT-VGL/ICT-FaceKit (FaceXModel)

Stesso formato di bocca.bin: «FD3B», lunghezza dell'intestazione (int32), intestazione JSON, poi un blocco zlib con le tabelle una dietro l'altra. Misure in
centimetri; x verso la sinistra del viso, y in alto, z in avanti.
"""
import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
from export_bocca import leggi

POSE = [f"{p}_{l}" for p in ("noseSneer", "mouthSmile") for l in "LR"]
FORME, PERSONE = 20, 100                     # quante forme di naso, ricavate da quante forme di viso
FONDO = 4697                                 # il punto in fondo alla narice destra
GIRI = 11                                    # quanti giri di maglia dal fondo all'orlo
# dove MediaPipe mette i suoi punti su questo viso: (destro, sinistro, x, y, z) in cm. Misurato il 29/12/2026 su 14 teste disegnate con persone diverse: fra una e
# l'altra si spostano di mezzo millimetro. Mancano quelli che cadono dentro l'apertura della narice
PUNTI = [(1, 1, 0, -.32, 12.93), (2, 2, 0, -1.05, 11.68), (4, 4, 0, .32, 13.07), (5, 5, 0, 1.10, 12.71), (6, 6, 0, 3.08, 11.17), (19, 19, 0, -.67, 12.52),
         (94, 94, 0, -.86, 12.09), (164, 164, 0, -1.65, 11.52), (195, 195, 0, 1.74, 12.20), (197, 197, 0, 2.38, 11.71), (3, 248, -.50, 1.64, 12.04),
         (20, 250, -.51, -.72, 11.55), (36, 266, -3.02, -.03, 9.99), (44, 274, -.47, -.32, 12.77), (45, 275, -.55, .29, 12.92), (47, 277, -1.76, 1.63, 10.13),
         (48, 278, -1.75, -.34, 11.34), (49, 279, -1.78, .03, 10.99), (51, 281, -.52, 1.02, 12.58), (59, 289, -1.30, -.66, 11.16), (60, 290, -.86, -.82, 11.23),
         (64, 294, -1.79, -.59, 10.64), (75, 305, -1.15, -.79, 11.07), (97, 326, -.73, -1.06, 11.34), (98, 327, -1.53, -1.03, 10.64), (99, 328, -.79, -.95, 11.28),
         (100, 329, -2.45, 1.24, 9.85), (101, 330, -3.47, .79, 9.65), (102, 331, -1.88, -.30, 10.38), (114, 343, -1.33, 2.07, 10.37), (115, 344, -1.45, -.02, 11.89),
         (120, 349, -2.49, 1.80, 9.62), (121, 350, -1.83, 2.09, 9.79), (122, 351, -.57, 2.91, 10.95), (125, 354, -.27, -.66, 12.46), (126, 355, -1.67, .98, 10.48),
         (128, 357, -1.33, 2.44, 10.05), (129, 358, -1.95, -.38, 10.30), (131, 360, -1.46, .36, 11.61), (134, 363, -1.03, .79, 12.11), (141, 370, -.21, -.84, 12.02),
         (142, 371, -2.24, .49, 10.14), (165, 391, -1.85, -1.97, 10.89), (166, 392, -1.32, -.52, 11.30), (167, 393, -.77, -1.69, 11.45), (174, 399, -.95, 1.91, 11.13),
         (188, 412, -.95, 2.53, 10.62), (196, 419, -.54, 2.24, 11.52), (198, 420, -1.32, .88, 11.13), (203, 423, -2.50, -.90, 10.17), (206, 426, -3.12, -1.57, 10.06),
         (209, 429, -1.64, .48, 10.69), (217, 437, -1.30, 1.47, 10.81), (218, 438, -1.26, -.25, 11.98), (219, 439, -1.57, -.50, 11.44), (220, 440, -1.04, .20, 12.48),
         (235, 455, -1.53, -.71, 11.16), (236, 456, -.94, 1.36, 11.65), (237, 457, -.89, -.22, 12.45), (240, 460, -1.36, -.91, 10.90), (241, 461, -.43, -.63, 11.84),
         (242, 462, -.37, -.81, 11.71)]
OCCHI = (1507, 3732)                         # angoli esterni degli occhi
# il contorno del naso visto di fronte (metà destra, dalla radice alla base): fuori comincia il raccordo con la pelle che c'era
SAGOMA = [(0, 1.60), (.95, 1.55), (1.35, 1.35), (1.62, .95), (1.90, .45), (2.08, 0), (2.10, -.45), (1.95, -.90), (1.55, -1.20), (.80, -1.22), (0, -1.26)]
SU, GIU, LATO = 1.45, .80, .85               # quanto è largo il raccordo sopra, sotto e di fianco


def sotto_ai_punti(X, V, T):
    """Per ogni punto di [X], il triangolo della superficie più vicino e i pesi."""
    out = []
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    e0, e1 = b - a, c - a
    d00, d01, d11 = (e0 * e0).sum(1), (e0 * e1).sum(1), (e1 * e1).sum(1)
    for x in X:
        d = x - a
        d20, d21 = (d * e0).sum(1), (d * e1).sum(1)
        den = np.maximum(d00 * d11 - d01 * d01, 1e-12)
        v, w = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
        p = np.stack([1 - v - w, v, w], 1).clip(0)
        p /= p.sum(1, keepdims=True)
        k = int(np.argmin(np.linalg.norm(np.einsum("nk,nkc->nc", p, V[T]) - x, axis=1)))
        out.append((T[k], p[k]))
    return np.array([t for t, _ in out]), np.array([p for _, p in out])


def main(cartella, esce):
    from scipy import sparse
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree
    D = Path(cartella)
    v, vt, f, ft = leggi(D / "generic_neutral_mesh.obj")
    F, T = f[:9230], ft[:9230]
    v = v[:9409]
    di = {}
    for k, q in enumerate(F):
        for x in q[q >= 0]:
            di.setdefault(int(x), []).append(k)

    def giri(a):
        """I giri di maglia attorno al fondo di una narice: gli ultimi sono l'orlo."""
        visti, out = {a}, [[a]]
        for _ in range(GIRI):
            n = {int(y) for x in out[-1] for k in di[x] for y in F[k] if y >= 0} - visti
            visti |= n
            out.append(sorted(n))
        return out
    specchio = cKDTree(v).query(v * [-1, 1, 1])[1]
    fondi = [FONDO, int(specchio[FONDO])]
    G = [giri(a) for a in fondi]
    tri = np.r_[F[:, [0, 1, 2]], F[F[:, 3] >= 0][:, [0, 2, 3]]]
    n = np.zeros_like(v)
    np.add.at(n, tri.ravel(), np.repeat(np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]]), 3, 0))
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    # ---- quanto si è dentro la narice: oltre 0 dentro, sotto 0 fuori, in centimetri lungo la pelle
    lati = np.concatenate([np.c_[F[:, k], np.where(F[:, (k + 1) % 4] >= 0, F[:, (k + 1) % 4], F[:, 0])] for k in range(4)])
    lati, quante = np.unique(np.sort(lati[(lati >= 0).all(1) & (lati[:, 0] != lati[:, 1])], 1), axis=0, return_counts=True)
    diag = np.r_[F[F[:, 3] >= 0][:, [0, 2]], F[F[:, 3] >= 0][:, [1, 3]]]
    e = np.r_[lati, diag]
    W = sparse.csr_matrix((np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1), (e[:, 0], e[:, 1])), (len(v), len(v)))
    orlo = [np.array(g[GIRI]) for g in G]
    dist = dijkstra(W, directed=False, indices=np.concatenate(orlo), min_only=True)
    sacca = np.concatenate([np.concatenate(g[:GIRI]) for g in G])
    cavo = -dist
    cavo[sacca] = dist[sacca]
    # ---- il raccordo: 0 sul naso, 1 dove torna la pelle del modello
    m = np.array(SAGOMA)
    giro = np.r_[m * [-1, 1], m[-2:0:-1]]
    xy = v[:, :2]
    passo = np.linspace(0, 1, 60, endpoint=False)[None, :, None]
    fitto = (giro[:, None] * (1 - passo) + np.roll(giro, -1, 0)[:, None] * passo).reshape(-1, 2)
    d, i = cKDTree(fitto).query(xy)
    u = (xy - fitto[i]) / np.maximum(d, 1e-9)[:, None]
    dentro = np.zeros(len(v), bool)
    for (x0, y0), (x1, y1) in zip(giro, np.roll(giro, -1, 0)):
        q = (y0 > xy[:, 1]) != (y1 > xy[:, 1])
        dentro ^= q & (xy[:, 0] < (x1 - x0) * (xy[:, 1] - y0) / (y1 - y0 if y1 != y0 else 1) + x0)
    r = 1 / np.sqrt((u[:, 0] / LATO) ** 2 + (u[:, 1] / np.where(u[:, 1] > 0, SU, GIU)) ** 2 + 1e-12)
    racc = np.where(dentro, 0, d / r)
    # ---- che parte del viso serve: fin oltre il raccordo, senza il rosso delle labbra e le palpebre
    orli = np.unique(lati[quante == 1])                                # occhi aperti e contorno del viso
    palpebre = cKDTree(v[orli]).query(v)[0] < .55
    vicini = (racc < 2.1) & (v[:, 2] > 7.5) & (v[:, 1] > -2.75) & (v[:, 1] < 4.6) & ~palpebre
    vicini[sacca] = True
    fv = np.array([all(vicini[x] for x in q if x >= 0) for q in F])
    # un pezzo solo, attaccato alla punta
    from scipy.sparse.csgraph import connected_components
    q = F[fv]
    k = np.r_[np.c_[q[:, 0], q[:, 1]], np.c_[q[:, 1], q[:, 2]], np.c_[q[:, 0], np.where(q[:, 3] >= 0, q[:, 3], q[:, 0])]]
    c = connected_components(sparse.coo_matrix((np.ones(len(k)), (k[:, 0], k[:, 1])), (len(v), len(v))), False)[1]
    punta = int(np.argmin(np.linalg.norm(v - [0, .32, 13.07], axis=1)))
    fv &= c[F[:, 0]] == c[punta]
    usati = np.unique(F[fv][F[fv] >= 0])
    num = np.full(len(v), -1)
    num[usati] = np.arange(len(usati))
    F2 = np.where(F[fv] >= 0, num[np.maximum(F[fv], 0)], -1)
    P = v[usati]
    uv = np.zeros((len(v), 2))
    uv[F[F >= 0]] = vt[T[F >= 0]]
    assert (F2 >= 0).all(), "qui sono tutti quadrilateri"
    # ---- le pieghe (attorno alle ali) e dove la pelle è grassa (punta e ali)
    A = sparse.csr_matrix((np.ones(len(lati)), (lati[:, 0], lati[:, 1])), (len(v), len(v)))
    A = A + A.T
    media = sparse.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    lungo = np.asarray((W + W.T).sum(1)).ravel() / np.maximum(np.asarray(((W + W.T) > 0).sum(1)).ravel(), 1)
    curva = ((media @ v - v) * n).sum(1) / np.maximum(lungo, 1e-6) ** 2          # positiva dove la pelle rientra
    ala = np.exp(-((np.abs(v[:, 0]) - 1.95) / .55) ** 2 - ((v[:, 1] + .15) / 1.0) ** 2)
    solco = np.clip((curva - .10) / .55, 0, 1) * np.clip(ala * 2, 0, 1) * (cavo < -.12)
    solco = .5 * solco + .5 * (media @ solco)
    grasso = np.clip(np.exp(-(np.linalg.norm(v - [0, .15, 13.0], axis=1) / 1.35) ** 2) + np.exp(-(np.linalg.norm(v * [1, 1, 1] - np.where(v[:, :1] > 0, 1, -1) * [1.6, 0, 0] - [0, -.10, 11.2], axis=1) / .85) ** 2), 0, 1)
    # ---- la narice segue la pelle che ha fuori: per ogni punto dentro, 4 punti dell'orlo e delle pareti
    S = num[sacca]
    fuori = np.flatnonzero((cavo[usati] <= 0) & (racc[usati] < .3))
    dd, kk = cKDTree(P[fuori]).query(P[S], 4)
    pw = 1 / (dd + .15) ** 2
    # ---- le forme: quelle del naso, non del viso. Da 100 forme di viso si toglie come il naso si sposta e s'ingrandisce, e si tengono le direzioni che contano
    peso = np.where(racc[usati] < .15, 1., .25)
    M = np.stack([leggi(D / f"identity{i:03d}.obj")[0][usati] - P for i in range(PERSONE)])
    X = P - np.average(P, axis=0, weights=peso)
    base = np.stack([np.tile(np.eye(3)[k], (len(P), 1)) for k in range(3)] + [X]).reshape(4, -1)
    w3 = np.repeat(peso, 3)
    M = M.reshape(PERSONE, -1)
    M = M - np.linalg.solve((base * w3) @ base.T, (base * w3) @ M.T).T @ base
    U, s, Vt = np.linalg.svd(M * np.sqrt(w3), full_matrices=False)
    print("quanto si perde tenendo", FORME, "forme:", round(float((s[FORME:] ** 2).sum() / (s ** 2).sum()) * 100, 2), "%")
    forme = (U[:, :FORME].T @ M).reshape(FORME, -1, 3)                 # ognuna con la sua grandezza: fra -1 e 1 ci sta la maggior parte delle persone
    pose = np.stack([leggi(D / f"{x}.obj")[0][usati] - P for x in POSE])
    Z = np.concatenate([pose, forme])
    scala = float(np.abs(Z).max() / 32000)
    Z = np.where(np.abs(Z) < .0008, 0, Z)
    # ---- i punti di MediaPipe
    lm, dove = [], []
    for a, b, x, y, z in PUNTI:
        lm.append(a), dove.append((x, y, z))
        if b != a:
            lm.append(b), dove.append((-x, y, z))
    pelle = np.r_[F2[:, [0, 1, 2]], F2[:, [0, 2, 3]]]
    pelle = pelle[(cavo[usati][pelle] <= .02).all(1)]
    lt, lw = sotto_ai_punti(np.array(dove, float), P, pelle)
    err = np.linalg.norm(np.einsum("nk,nkc->nc", lw, P[lt]) - np.array(dove), axis=1)
    print("vertici", len(P), "facce", len(F2), "punti del viso", len(lm), "lontani al massimo", round(float(err.max()), 2), "cm")
    tab = [("P", P.astype("<f4")), ("F", F2.astype("<i2")), ("uv", uv[usati].astype("<f4")), ("forme", np.round(Z / scala).astype("<i2")), ("cavo", cavo[usati].astype("<f4")),
           ("racc", np.minimum(racc[usati], 3).astype("<f4")), ("solco", (solco[usati] * 255).round().astype("u1")), ("grasso", (grasso[usati] * 255).round().astype("u1")),
           ("sacca", S.astype("<i2")), ("sacca_i", fuori[kk].astype("<i2")), ("sacca_w", (pw / pw.sum(1, keepdims=True)).astype("<f4")),
           ("lm", np.array(lm, "<i2")), ("lm_i", lt.astype("<i2")), ("lm_w", lw.astype("<f4")), ("orlo", np.concatenate([num[o] for o in orlo]).astype("<i2"))]
    corpo = b"".join((np.diff(t, axis=1, prepend=0).astype("<i2") if x == "forme" else t).tobytes() for x, t in tab)
    testa = dict(tabelle=[[x, t.dtype.str, list(t.shape)] for x, t in tab], pose=POSE, forme=[f"naso{i:02d}" for i in range(FORME)], scala=scala,
                 occhi=[v[x].round(5).tolist() for x in OCCHI], larga=float(np.linalg.norm(np.subtract(*(dove[lm.index(k)] for k in (129, 358))))),
                 fonte="ICT-FaceKit, © 2020 USC Institute for Creative Technologies, licenza MIT")
    j = json.dumps(testa, ensure_ascii=False, separators=(",", ":")).encode()
    Path(esce).write_bytes(b"FD3B" + struct.pack("<i", len(j)) + j + zlib.compress(corpo, 9))
    print(esce, Path(esce).stat().st_size, "byte")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else Path(__file__).resolve().parent.parent / "server/naso.bin")
