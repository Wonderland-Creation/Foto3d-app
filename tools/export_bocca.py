#!/usr/bin/env python3
"""La bocca dei modelli a colori (server/bocca.bin), ricavata da ICT-FaceKit: labbra, interno, denti, gengive e lingua medi di scansioni vere, con le pose e
le forme che possono prendere. ICT-FaceKit, © 2020 USC Institute for Creative Technologies, licenza MIT.

  python tools/export_bocca.py CARTELLA      dove CARTELLA/ contiene i .obj di https://github.com/ICT-VGL/ICT-FaceKit (FaceXModel)

Formato: «FD3B», lunghezza dell'intestazione (int32), intestazione JSON, poi un blocco zlib con le tabelle una dietro l'altra. Misure in centimetri; x verso la
sinistra del viso, y in alto, z in avanti.
"""
import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

POSE = ["jawOpen", "jawForward", "jawLeft", "jawRight", "mouthClose", "mouthFunnel", "mouthPucker", "mouthRollLower", "mouthRollUpper", "mouthShrugLower",
        "mouthShrugUpper"] + [f"{p}_{l}" for p in ("mouthSmile", "mouthUpperUp", "mouthLowerDown", "mouthFrown", "mouthStretch", "mouthPress", "mouthDimple") for l in "LR"]
FORME = 24                                   # quante forme di persone diverse (le prime sono le più importanti)
GRUPPI = {"viso": (0, 9230), "gengive": (14034, 17006), "denti": (17006, 21496)}      # facce, dal README di ICT-FaceKit
GIUDIZIO = [(17006, 17204), (19052, 19250), (19250, 19434), (21312, 21496)]                                   # i denti del giudizio non si vedono mai
RIMA_SU, RIMA_GIU = 5533, 5517               # punti di mezzo della rima
ANELLI = [5535, 5530, 5529, 5513, 5534, 5531, 5532, 5533, 5526, 5527, 5522, 5523, 5524, 5525]      # un punto per giro sulla mezzeria, da dentro il labbro alla pelle
RIMA, BORDO = {1: 7, -1: 6}, {1: 12, -1: 11}  # quale giro è la rima e quale il bordo del rosso, sopra e sotto
OCCHI, NASO, MENTO = (1507, 3732), 1147, 966


def leggi(p):
    v, vt, f, ft = [], [], [], []
    for r in open(p):
        a = r.split()
        if not a:
            continue
        if a[0] == "v":
            v.append(a[1:4])
        elif a[0] == "vt":
            vt.append(a[1:3])
        elif a[0] == "f":
            q = [x.split("/") for x in a[1:]]
            f.append([int(x[0]) - 1 for x in q] + [-1] * (4 - len(q)))
            ft.append([int(x[1]) - 1 for x in q] + [-1] * (4 - len(q)))
    return np.array(v, float), np.array(vt, float), np.array(f), np.array(ft)


def isole(F, n):
    """Per ogni faccia, il numero del pezzo staccato a cui appartiene."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    a = np.concatenate([F[:, 0], F[:, 1], F[:, 0]])
    b = np.concatenate([F[:, 1], F[:, 2], np.where(F[:, 3] >= 0, F[:, 3], F[:, 0])])
    return connected_components(coo_matrix((np.ones(len(a)), (a, b)), (n, n)), False)[1][F[:, 0]]


def main(cartella, esce):
    D = Path(cartella)
    v, vt, f, ft = leggi(D / "generic_neutral_mesh.obj")
    lati, facce_di = {}, {}
    for k, q in enumerate(f[:9230]):
        q = [int(x) for x in q if x >= 0]
        for a, b in zip(q, q[1:] + q[:1]):
            lati.setdefault((min(a, b), max(a, b)), set()).add(k)
            facce_di.setdefault(a, set()).add(b), facce_di.setdefault(b, set()).add(a)

    def giro(a):
        """L'anello di lati che passa per [a] in orizzontale, dalla mezzeria verso x crescenti."""
        b = [y for y in facce_di[a] if v[y, 0] > 1e-3][0]
        o = [a, b]
        while True:
            x, y = o[-2:]
            fa = lati[min(x, y), max(x, y)]
            c = [z for z in facce_di[y] if z != x and not (lati[min(y, z), max(y, z)] & fa)][0]
            if c == a:
                return o
            o.append(c)
    G = np.array([giro(a) for a in ANELLI])                          # 14 × 74: prima metà sopra (verso la sinistra del viso), poi sotto, poi di nuovo sopra
    n = G.shape[1]
    # dove finisce il labbro di sopra: l'angolo è il punto più in fuori del giro del bordo
    angoli = [int(np.argmax(v[G[BORDO[1]], 0])), int(np.argmin(v[G[BORDO[1]], 0]))]
    k = np.arange(n)
    sotto = (k > angoli[0]) & (k < angoli[1])
    # agli angoli il bordo passa da un giro all'altro in tre passi
    d = np.minimum(np.abs(k - angoli[0]), np.abs(k - angoli[1]))
    giu = np.where(sotto, np.clip(d / 4, 0, 1), 0)
    rb, ri = BORDO[1] - giu * (BORDO[1] - BORDO[-1]), RIMA[1] - giu * (RIMA[1] - RIMA[-1])

    def linea(r):
        a = np.floor(r).astype(int)
        return a, r - a
    curva = lambda V, r: (lambda a, w: V[G[a, k]] * (1 - w[:, None]) + V[G[np.minimum(a + 1, 13), k]] * w[:, None])(*linea(r))
    B, R = curva(v, rb), curva(v, ri)
    W = float(np.ptp(B[:, 0]))
    # quanta parte del labbro si è percorsa, 0 = angolo destro del viso, 1 = sinistro, metà = mezzeria
    def frazione(C):
        out = np.zeros(n)
        for metà, idx in ((1, np.r_[np.arange(angoli[1], n), np.arange(0, angoli[0] + 1)]), (-1, np.arange(angoli[1], angoli[0] - 1, -1))):
            t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C[idx], axis=0), axis=1))]
            m = int(np.argmin(np.abs(C[idx, 0])))
            u = np.where(np.arange(len(t)) <= m, .5 * t / t[m], .5 + .5 * (t - t[m]) / (t[-1] - t[m]))
            q = np.ones(len(idx), bool)
            if metà < 0:
                q[[0, -1]] = False
            out[idx[q]] = u[q]
        return out
    fb, fr = frazione(B), frazione(R)
    # ---- che parte del viso: attorno alla bocca, sotto al naso
    from scipy.spatial import cKDTree
    dist = cKDTree(B).query(v[:9409])[0] / W
    vicini = (dist < .60) & (v[:9409, 1] < v[NASO, 1] + .02) & (v[:9409, 2] > 5)
    vicini[G.ravel()] = True
    fv = np.array([all(vicini[x] for x in q if x >= 0) for q in f[:9230]])
    # niente facce staccate
    adj = {}
    for a, b in ((int(x), int(y)) for q in f[:9230][fv] for x, y in zip(q, np.roll(q[q >= 0], -1))):
        adj.setdefault(a, set()).add(b), adj.setdefault(b, set()).add(a)
    dentro, coda = {RIMA_SU}, [RIMA_SU]
    while coda:
        for y in adj[coda.pop()]:
            if y not in dentro:
                dentro.add(y), coda.append(y)
    fv &= np.array([q[0] in dentro for q in f[:9230]])
    # la lingua è attaccata alle gengive, ma ha il suo pezzo di texture: è quello stretto e più in alto fra quelli in fondo alla bocca
    a, b = GRUPPI["gengive"]
    isola = isole(ft[a:b], len(vt))
    punti = {i: v[np.unique(f[a:b][isola == i])[(np.unique(f[a:b][isola == i]) >= 0)]] for i in np.unique(isola)}
    stretti = [i for i, x in punti.items() if np.abs(x[:, 0]).max() < 2.1 and x[:, 2].max() > 9]
    lingua = a + np.flatnonzero(isola == max(stretti, key=lambda i: punti[i][:, 1].mean()))
    FF, FT, gr = [], [], {}
    for nome, (a, b) in dict(GRUPPI, lingua=(0, 0)).items():
        q = np.setdiff1d(np.arange(a, b), lingua) if nome != "lingua" else lingua
        if nome == "viso":
            q = q[fv]
        if nome == "denti":
            q = q[~np.any([(q >= x) & (q < y) for x, y in GIUDIZIO], axis=0)]
        gr[nome] = [sum(map(len, FF)), sum(map(len, FF)) + len(q)]
        FF.append(f[q]), FT.append(ft[q])
    F, T = np.concatenate(FF), np.concatenate(FT)
    usati = np.unique(F[F >= 0])
    num = np.full(len(v), -1)
    num[usati] = np.arange(len(usati))
    F2 = np.where(F >= 0, num[np.maximum(F, 0)], -1)
    Lv = v[usati]
    print("vertici", len(usati), {k: b - a for k, (a, b) in gr.items()}, "larghezza bocca", round(W, 3), "cm")
    # ---- i denti, uno per uno: di sopra o di sotto, e quanto si è vicini al taglio (0 radice, 1 taglio)
    parte = np.zeros(len(usati), np.uint8)
    lab = np.zeros(len(usati), np.float32)
    q = F2[slice(*gr["denti"])]
    quale = isole(q, len(usati))
    # numero del dente: da 1 a 14 quelli di sopra, da 15 a 28 quelli di sotto, nell'ordine del README
    for nd, i in enumerate(sorted(np.unique(quale), key=lambda i: q[quale == i].max())):
        u = np.unique(q[quale == i])
        u = u[u >= 0]
        su = usati[u].max() < 19247                                  # dal README: prima quelli di sopra
        y = Lv[u, 1]
        assert su == (nd < 14)
        parte[u], lab[u] = nd + 1, (y.max() - y) / np.ptp(y) if su else (y - y.min()) / np.ptp(y)
    # ---- dove sta ogni punto del labbro. labbro: 0 bordo, 1 rima, oltre 1 dentro; fuori dal rosso, meno la distanza in larghezze di bocca
    nv = len(np.unique(F2[:gr["viso"][1]][F2[:gr["viso"][1]] >= 0]))
    viso = np.unique(F2[:gr["viso"][1]][F2[:gr["viso"][1]] >= 0])
    lab[viso] = -cKDTree(B).query(Lv[viso])[0] / W
    alto, giri = np.zeros(len(usati), np.float32), np.zeros(len(usati), np.float32)
    i = cKDTree(B).query(Lv[viso])[1]
    segno = np.where(sotto, -np.clip(d / 4, 0, 1), np.clip(d / 4, 0, 1))
    alto[viso], giri[viso] = segno[i], fb[i]
    for r in range(14):
        x = (rb - r) / (rb - ri)
        q = x >= 0
        lab[num[G[r, q]]] = x[q]
        alto[num[G[r]]], giri[num[G[r]]] = segno, fb
    # ---- come il bordo e la rima trascinano tutto il resto: 148 maniglie (prima il bordo, poi la rima), 6 per punto
    man_i, man_w = np.zeros((len(usati), 6), np.uint8), np.zeros((len(usati), 6), np.float32)
    di, ki = cKDTree(B).query(Lv[viso], k=6)
    pw = np.exp(-(di / (di[:, :1] * .7 + .06 * W)) ** 2)
    man_i[viso], man_w[viso] = ki, pw / pw.sum(1, keepdims=True) * np.clip(1 - di[:, :1] / (.50 * W), 0, 1) ** 1.5
    for r in range(14):
        x = np.clip((rb - r) / (rb - ri), 0, 1)
        q = (rb - r) >= 0
        a = num[G[r, q]]
        man_i[a], man_w[a] = 0, 0
        man_i[a, 0], man_w[a, 0] = k[q], 1 - x[q]
        man_i[a, 1], man_w[a, 1] = k[q] + n, x[q]
    # ---- forme
    nomi = [f"identity{i:03d}" for i in range(FORME)]
    X = np.stack([leggi(D / f"{x}.obj")[0][usati] - Lv for x in POSE + nomi])
    scala = float(np.abs(X).max() / 32000)
    X = np.where(np.abs(X) < .0015, 0, X)
    ui = np.unique(T[T >= 0])
    nt = np.full(len(vt), -1)
    nt[ui] = np.arange(len(ui))
    T2 = np.where(T >= 0, nt[np.maximum(T, 0)], -1)
    tab = [("P", Lv.astype("<f4")), ("F", F2.astype("<i2")), ("T", T2.astype("<i2")), ("uv", vt[ui].astype("<f4")), ("forme", np.round(X / scala).astype("<i2")),
           ("parte", parte), ("labbro", lab.astype("<f4")), ("alto", alto.astype("<f4")), ("giro", giri.astype("<f4")), ("man_i", man_i), ("man_w", (man_w * 65535).round().astype("<u2")),
           ("bordo_f", fb.astype("<f4")), ("rima_f", fr.astype("<f4")), ("alto_c", segno.astype("<f4")),
           ("anelli", num[G].astype("<i2")), ("bordo_r", rb.astype("<f4")), ("rima_r", ri.astype("<f4"))]
    corpo = b"".join((np.diff(t, axis=1, prepend=0).astype("<i2") if x == "forme" else t).tobytes() for x, t in tab)
    testa = dict(tabelle=[[x, t.dtype.str, list(t.shape)] for x, t in tab], gruppi=gr, pose=POSE, forme=nomi, scala=scala, larga=W,
                 occhi=[v[x].round(5).tolist() for x in OCCHI], naso=int(num[NASO]), mento=v[MENTO].round(5).tolist(), viso=int(nv),
                 fonte="ICT-FaceKit, © 2020 USC Institute for Creative Technologies, licenza MIT")
    j = json.dumps(testa, ensure_ascii=False, separators=(",", ":")).encode()
    Path(esce).write_bytes(b"FD3B" + struct.pack("<i", len(j)) + j + zlib.compress(corpo, 9))
    print(esce, Path(esce).stat().st_size, "byte")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else Path(__file__).resolve().parent.parent / "server/bocca.bin")
