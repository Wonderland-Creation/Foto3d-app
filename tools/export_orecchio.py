#!/usr/bin/env python3
"""L'orecchio dei modelli a colori (server/orecchio.bin), ricavato da ICT-FaceKit: il padiglione medio di scansioni vere (elice, antelice, conca, trago, antitrago,
lobo e il dietro) con attorno la pelle che lo raccorda alla testa. ICT-FaceKit, © 2020 USC Institute for Creative Technologies, licenza MIT.

  python tools/export_orecchio.py CARTELLA      dove CARTELLA/ contiene i .obj di https://github.com/ICT-VGL/ICT-FaceKit (FaceXModel)

Stesso formato di naso.bin. Vale per tutti e due gli orecchi: x = verso la nuca, y = in alto, z = quanto sporge dalla testa, in centimetri (il destro si specchia).
"""
import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
from export_bocca import leggi

CEN = (.55, 1.55)                             # il centro dell'orecchio (nuca, alto)
SEMI, GIRO = (2.35, 3.75), -12.               # un ovale che lo contiene, e quanto è inclinato (gradi)
RACC = 1.1                                    # quanto è largo il raccordo con la pelle, in cm


def main(cartella, esce):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
    from bocca import suddividi, triangoli
    from occhi import normali
    from scipy.interpolate import RBFInterpolator
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    v, _, f, _ = leggi(Path(cartella) / "generic_neutral_mesh.obj")
    F = f[(f < 11248).all(1)]
    v = v[:11248]
    _, primo, dove = np.unique(np.round(v, 4), axis=0, return_index=True, return_inverse=True)      # viso e nuca si toccano
    v, F = v[primo], np.where(F >= 0, dove.ravel()[np.maximum(F, 0)], -1)
    X = np.c_[-v[:, 2], v[:, 1], v[:, 0]]                     # guardando l'orecchio sinistro da fuori
    a = np.radians(GIRO)
    q = (X[:, :2] - CEN) @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    r = np.linalg.norm(q / SEMI, axis=1)                      # 1 sull'ovale
    di_qua = X[:, 2] > 4.5
    # ---- la testa senza l'orecchio: la superficie che passa per la pelle attorno
    anello = di_qua & (r > 1.05) & (r < 1.9)
    testa = RBFInterpolator(X[anello][::2, :2], X[anello][::2, 2], smoothing=.3, kernel="thin_plate_spline")
    vicino = di_qua & (r < 1.9)
    base = np.zeros(len(X))
    base[vicino] = testa(X[vicino, :2])
    fuori = (X[:, 2] - base > .22) & (r < 1.05)
    # ---- quanto si è lontani dall'orecchio, visto di fianco: 0 sopra, 1 dove torna la pelle del modello
    import cv2
    giro = cv2.convexHull(X[fuori & di_qua, :2].astype(np.float32))       # l'orecchio intero, trago compreso
    lontano = lambda P: np.array([max(-cv2.pointPolygonTest(giro, (float(x), float(y)), True), 0) for x, y in P[:, :2]]) / RACC
    e = np.full(len(X), 9.)
    e[vicino] = lontano(X[vicino])
    fv = np.array([(di_qua & (e < 8))[q[q >= 0]].all() and e[q[q >= 0]].min() < 1.1 for q in F])
    Q = F[fv]
    k = np.r_[Q[:, :2], Q[:, 1:3], np.c_[Q[:, 0], np.where(Q[:, 3] >= 0, Q[:, 3], Q[:, 2])]]
    c = connected_components(coo_matrix((np.ones(len(k)), (k[:, 0], k[:, 1])), (len(X), len(X))), False)[1]
    punta = int(np.argmax(np.where(fuori & di_qua, X[:, 2], -99)))
    Q = Q[c[Q[:, 0]] == c[punta]]
    usati = np.unique(Q[Q >= 0])
    num = np.full(len(X), -1)
    num[usati] = np.arange(len(usati))
    Q = np.where(Q >= 0, num[np.maximum(Q, 0)], -1)
    H = np.c_[X[usati, :2], X[usati, 2] - base[usati]]        # l'altezza sulla testa, non da un piano
    S, Q2 = suddividi(Q, len(H))
    P, e2 = S @ H, lontano(S @ H)
    T = triangoli(Q2)
    if (np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])[:, 2]).sum() < 0:
        T = T[:, ::-1]
    # ---- quanto cielo vede ogni punto: la conca e le pieghe sono in ombra
    N = normali(P, T)
    G = np.random.default_rng(0)
    D = G.normal(size=(220, 3))
    D = D / np.linalg.norm(D, axis=1, keepdims=True)
    D[:, 2] = np.abs(D[:, 2])
    vede, peso = np.zeros(len(P)), np.zeros(len(P))
    for u in D:
        x = np.cross([0, 1, 0.01], u)
        x /= np.linalg.norm(x)
        y = np.cross(u, x)
        p, z = np.stack([P @ x, P @ y], 1), P @ u
        lo, passo = p.min(0), .045
        n = np.ceil((p.max(0) - lo) / passo).astype(int) + 2
        zb = np.full(n, -99.)
        for w in np.random.default_rng(1).dirichlet([1, 1, 1], 40):
            m, zz = ((np.einsum("k,tkc->tc", w, p[T]) - lo) / passo).astype(int), z[T] @ w
            np.maximum.at(zb, (m[:, 0], m[:, 1]), zz)
        m = ((p - lo) / passo).astype(int)
        cos = np.clip(N @ u, 0, 1)
        vede += cos * (z > zb[m[:, 0], m[:, 1]] - .12)
        peso += cos
    ao = vede / np.maximum(peso, 1e-9)
    print("vertici", len(P), "triangoli", len(T), "sporge", P[:, 2].max().round(2), "cm; alto", np.ptp(P[P[:, 2] > .3, 1]).round(2), "largo", np.ptp(P[P[:, 2] > .3, 0]).round(2))
    tab = [("P", np.round(P * 2000).astype("<i2")), ("T", T.astype("<i2")), ("e", (np.clip(e2, 0, 1.25) * 200).round().astype("u1")), ("ao", (np.clip(ao, 0, 1) * 255).round().astype("u1"))]
    intesta = dict(tabelle=[[x, t.dtype.str, list(t.shape)] for x, t in tab], scala=1 / 2000, racc=RACC, giro=np.round(giro[:, 0], 3).astype(float).round(3).tolist(), dietro=CEN[0], alto=CEN[1],
                 fuori=float(testa(np.array([CEN]))[0]), fonte="ICT-FaceKit, © 2020 USC Institute for Creative Technologies, licenza MIT")
    j = json.dumps(intesta, ensure_ascii=False, separators=(",", ":")).encode()
    Path(esce).write_bytes(b"FD3E" + struct.pack("<i", len(j)) + j + zlib.compress(b"".join(t.tobytes() for _, t in tab), 9))
    print(esce, Path(esce).stat().st_size, "byte")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else Path(__file__).resolve().parent.parent / "server/orecchio.bin")
