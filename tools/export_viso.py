#!/usr/bin/env python3
"""La forma del viso dai punti di MediaPipe (server/viso.bin), imparata su ICT-FaceKit. ICT-FaceKit, © 2020 USC Institute for Creative Technologies, licenza MIT.

  python tools/export_viso.py CARTELLA face_landmarker.task [quante teste, di serie 5200]

dove CARTELLA/ contiene i .obj di https://github.com/ICT-VGL/ICT-FaceKit (FaceXModel). Servono mediapipe, opencv, scipy. Un quarto d'ora su due processori.

Si disegnano migliaia di teste di persone diverse (le 100 forme di viso delle scansioni, mescolate a caso), con espressioni, pelle, luce, barba, inquadratura e
distanza diverse; MediaPipe ci legge i suoi 468 punti; una regressione impara la strada inversa: dai punti alla forma vera, profondità compresa. MediaPipe tira ogni
viso verso quello medio (legge meno di metà delle differenze) e della profondità sa poco: la regola impara anche questo.

Stesso formato di bocca.bin e naso.bin: «FD3B», lunghezza dell'intestazione (int32), intestazione JSON, poi un blocco zlib con le tabelle una dietro l'altra. Misure in
centimetri; x verso la sinistra del viso, y in alto, z in avanti.
"""
import atexit
import json
import struct
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from export_bocca import leggi
from scipy import ndimage as nd
from scipy import sparse
from scipy.spatial import cKDTree

VISO, PELLE = 9409, 11248                    # vertici del viso, e di viso, testa e collo (dal README di ICT-FaceKit)
BOCCA, GENGIVE, DENTI = (11248, 13294), (14062, 17039), (17039, 21451)
OCCHI = ((21451, 23021), (23021, 24591))
FACCE = 24692                                # fin qui: viso, testa, bocca, denti e occhi (senza lacrime e ciglia)
PERSONE, MODI, PASSO = 100, 48, .55          # quante forme di viso; quanti modi di cambiare si tengono; quanto sono lontani i punti sulla pelle (cm)
FRENO = 100                                  # quanto la regola diffida dei punti: nelle foto vere ballano più che nei disegni
ESPRESSIONI = ["jawOpen", "jawLeft", "jawRight", "jawForward", "mouthPucker", "mouthFunnel", "browInnerUp_L", "browInnerUp_R"] + [
    f"{a}_{l}" for a in ("mouthSmile", "mouthFrown", "mouthUpperUp", "mouthStretch", "browDown", "browOuterUp", "eyeBlink", "eyeSquint", "eyeWide", "cheekSquint", "noseSneer") for l in "LR"]
# i 68 punti di riferimento di ICT-FaceKit che servono (vertex_indices.json)
OVALE = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]


def liscio(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


schermo = lambda c: np.where(c <= .0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - .055)
lineare = lambda c: np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


class Teste:
    """Le teste di ICT-FaceKit, pronte da mescolare e disegnare."""

    def __init__(self, D):
        self.V, _, f, _ = leggi(D / "generic_neutral_mesh.obj")
        self.F = np.r_[f[:FACCE][:, [0, 1, 2]], f[:FACCE][f[:FACCE, 3] >= 0][:, [0, 2, 3]]]
        cache = D / "viso_forme.npz"
        if not cache.exists():
            np.savez(cache, I=np.stack([leggi(D / f"identity{i:03d}.obj")[0] - self.V for i in range(PERSONE)]).astype("f4"),
                     E=np.stack([leggi(D / f"{x}.obj")[0] - self.V for x in ESPRESSIONI]).astype("f4"))
        d = np.load(cache)
        self.I, self.E = d["I"], d["E"]
        self.lm = self.V[np.array(json.loads((D / "vertex_indices.json").read_text())["idx_to_landmark_verts"])]
        V, F, g = self.V, self.F, np.random.default_rng(5)
        t = V[F]
        a = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) * np.where(t[:, :, 2].mean(1) > 2, 1.6, .5)
        i = np.searchsorted(np.cumsum(a) / a.sum(), g.random(1_300_000)).clip(0, len(F) - 1)
        r1, r2 = np.sqrt(g.random(len(i))), g.random(len(i))
        self.tri, self.pesi = F[i], np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1).astype("f4")
        self.punti = sparse.csr_matrix((self.pesi.ravel(), (np.repeat(np.arange(len(i)), 3), self.tri.ravel())), (len(i), len(V)), dtype="f4")
        # le zone da colorare
        n, lm = np.arange(len(V)), self.lm
        self.labbra = dentro(lm[48:60, :2], V[:, :2]) & (n < VISO) & (V[:, 2] > lm[48, 2] - .8)
        self.cigli = {}
        for alto in (.7, 1., 1.3):
            c = np.zeros(len(V))
            for a in (lm[17:22], lm[22:27]):
                u = np.linspace(0, 4, 60)
                l = np.stack([np.interp(u, range(5), a[:, k]) for k in range(3)], 1) - [0, .12, 0]
                c = np.maximum(c, np.clip((.5 * alto - cKDTree(l).query(V)[0]) / .25, 0, 1))
            self.cigli[alto] = c * (n < VISO)
        self.iride, self.pupilla = [], []
        for a, b in OCCHI:
            o = V[a:b]
            r = np.linalg.norm(o[:, :2] - o[o[:, 2] > o[:, 2].max() - .02].mean(0)[:2], axis=1)
            av = o[:, 2] > np.median(o[:, 2])
            self.iride.append(a + np.flatnonzero(av & (r < .60)))
            self.pupilla.append(a + np.flatnonzero(av & (r < .24)))
        self.barba = liscio((lm[33, 1] - .2 - V[:, 1]) / 1.5) * liscio((V[:, 2] - 1) / 2) * (n < VISO) * ~self.labbra
        self.macchie = [sum(np.exp(-((V - g.normal(0, 6, 3) - [0, 0, 5]) ** 2).sum(1) / (2 * s * s)) * g.normal() for s in g.uniform(1, 4, 14)) for _ in range(12)]

    def persona(self, g, forza=None, espressioni=True):
        w, e, k = g.normal(0, 1, PERSONE) * (g.uniform(.6, 1.35) if forza is None else forza), np.zeros(len(ESPRESSIONI)), ESPRESSIONI.index
        if espressioni and g.random() > .35:
            if g.random() < .45:
                s = g.uniform(.1, .9)
                for l in "LR":
                    e[k("mouthSmile_" + l)], e[k("cheekSquint_" + l)] = s * g.uniform(.8, 1.1), s * .5
                e[[k("mouthUpperUp_L"), k("mouthUpperUp_R")]] = s * g.uniform(0, .5)
            if g.random() < .35:
                e[k("jawOpen")] = g.uniform(0, .5) ** 1.3
            for n in ("browDown", "browOuterUp", "eyeSquint", "eyeWide", "mouthFrown", "mouthStretch", "noseSneer", "eyeBlink"):
                if g.random() < .22:
                    s = g.uniform(0, .6)
                    e[k(n + "_L")], e[k(n + "_R")] = s * g.uniform(.8, 1.2), s * g.uniform(.8, 1.2)
            for n in ("browInnerUp_L", "browInnerUp_R", "mouthPucker", "jawLeft", "jawRight", "jawForward", "mouthFunnel"):
                if g.random() < .10:
                    e[k(n)] = g.uniform(0, .5)
        return w, e

    def forma(self, w, e):
        return self.V + np.tensordot(w, self.I, 1) + np.tensordot(e, self.E, 1)

    def colori(self, g):
        V, lm, n = self.V, self.lm, len(self.V)
        pelle = np.array([[.86, .68, .58], [.80, .60, .50], [.72, .52, .42], [.58, .40, .30], [.42, .28, .21], [.92, .76, .68]])[g.integers(6)] * g.uniform(.9, 1.06, 3)
        pelo = np.array([[.10, .07, .05], [.20, .14, .10], [.38, .26, .16], [.62, .50, .34], [.55, .53, .50], [.30, .14, .08]])[g.integers(6)]
        c = np.tile(pelle, (n, 1)) * (1 + .07 * np.clip(self.macchie[g.integers(12)], -1.5, 1.5))[:, None]
        c[:, 1:] *= (1 + .05 * np.clip(self.macchie[g.integers(12)], -1.5, 1.5))[:, None]
        c[self.labbra] = pelle * g.uniform(.72, 1.) * [1.02, g.uniform(.55, .85), g.uniform(.6, .9)]

        def sopra(k, x):
            return c * (1 - k[:, None]) + np.asarray(x) * k[:, None]
        c = sopra(self.cigli[(.7, 1., 1.3)[g.integers(3)]] * g.uniform(.25, .95), pelo)
        if g.random() < .3:
            c = sopra(self.barba * g.uniform(.1, .8) * np.clip(.8 + .4 * self.macchie[g.integers(12)], 0, 1), pelo)
        if g.random() < .85:                     # i capelli: dall'attaccatura in su, e ai lati
            k = liscio((V[:, 1] - (lm[27, 1] + g.uniform(4.5, 8.5)) + g.normal(0, .1) * V[:, 0]) / .8)
            k = np.maximum(k, liscio((g.uniform(-1, 3) - V[:, 2]) / .8) * (V[:, 1] > lm[27, 1] + g.uniform(-6, 2)))
            c = sopra(k * (np.arange(n) < PELLE), pelo)
        c[slice(*BOCCA)], c[slice(*GENGIVE)], c[slice(*DENTI)] = [.16, .04, .04], [.5, .2, .2], np.array([.86, .83, .76]) * g.uniform(.7, 1)
        c[OCCHI[0][0]:OCCHI[1][1]] = np.array([.90, .88, .85]) * g.uniform(.75, 1)
        occhio = np.array([[.30, .22, .14], [.35, .42, .48], [.30, .36, .26], [.14, .09, .06]])[g.integers(4)]
        for a, b in zip(self.iride, self.pupilla):
            c[a], c[b] = occhio, .02
        return np.clip(c, 0, 1)

    def normali(self, V):
        F = self.F
        k = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        N = np.stack([np.bincount(F.ravel(), np.repeat(k[:, c], 3), len(V)) for c in range(3)], 1)
        return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)

    def disegna(self, V, col, R, lontana, g, S=512, lato=27.):
        """La foto di una testa, e i punti della superficie come cadono nella foto (x, y, z) con la loro normale."""
        w = (V - self.centro(V)) @ R.T
        N = self.normali(w)
        k = lontana / (lontana - w[:, 2])
        P = self.punti @ np.c_[w[:, :2] * k[:, None], w[:, 2]].astype("f4")
        n = self.punti @ N.astype("f4")
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        tutto = P, n
        a, b = ((P[:, 0] + lato / 2) * S / lato).astype(int), ((lato / 2 - P[:, 1]) * S / lato).astype(int)
        q = (n[:, 2] > .02) & (a >= 0) & (a < S) & (b >= 0) & (b < S)
        a, b, z, n = a[q], b[q], P[q, 2], n[q]
        L = np.array([g.normal(0, .6), g.normal(.35, .4), 1.])
        L /= np.linalg.norm(L)
        ombra = g.uniform(.25, .7)
        lucido = np.clip(2 * (n @ L) * n[:, 2] - L[2], 0, 1) ** g.uniform(8, 30) * g.uniform(0, .15)
        C = (self.punti[q] @ lineare(col).astype("f4")) * (ombra + (1.05 - ombra) * np.clip(n @ L, 0, 1) + .05 * n[:, 1])[:, None] * g.uniform(.8, 1.15) + lucido[:, None]
        s = np.argsort(z)
        zz = np.full((S, S), -1e9, "f4")
        zz[b[s], a[s]] = z[s]
        s = s[z[s] > cv2.dilate(zz, np.ones((5, 5), "u1"))[b[s], a[s]] - .9]           # solo la superficie davanti
        zz[:] = -1e9
        zz[b[s], a[s]] = z[s]
        im = np.tile(lineare(g.uniform(.1, .95, 3)).astype("f4"), (S, S, 1))
        im[b[s], a[s]] = C[s]
        pieno = zz > -1e8
        m = cv2.morphologyEx(pieno.astype("u1"), cv2.MORPH_CLOSE, np.ones((7, 7), "u1")) > 0
        buco = m & ~pieno
        j = nd.distance_transform_edt(~pieno, return_distances=False, return_indices=True)
        im[buco] = im[j[0][buco], j[1][buco]]
        im[nd.binary_fill_holes(m) & ~m] = [.02, .008, .006]                             # il buio della bocca aperta
        im = cv2.medianBlur((schermo(np.clip(im, 0, 1)) * 255).astype("u1"), 3)
        return cv2.GaussianBlur(im, (0, 0), g.uniform(.4, 1.6)) if g.random() < .5 else im, tutto

    def centro(self, V):
        return V[self.base] + [0, 1.5, -6]

    @property
    def base(self):
        return int(np.argmin(np.linalg.norm(self.V - self.lm[33], axis=1)))


def dentro(poli, P):
    from matplotlib.path import Path as Giro
    return Giro(poli).contains_points(P)


def gira(yaw, pitch, roll=0):
    a, b, c = np.radians([yaw, pitch, roll])
    return (np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
            @ np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]))


def occhio_di(task):
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_buffer=Path(task).read_bytes()), num_faces=1))
    atexit.register(det.close)

    def vedi(im):
        r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(im))).face_landmarks
        h, w = im.shape[:2]
        return np.array([[p.x * w, p.y * h, p.z * w] for p in r[0]][:468]) if r else None
    return vedi


def lette(D, task, quante, seme):
    """[quante] teste a caso: forma, espressione e i punti che ci legge MediaPipe."""
    T, g, vedi, W, E, X = Teste(D), np.random.default_rng(seme), occhio_di(task), [], [], []
    for i in range(quante):
        w, e = T.persona(g)
        im, _ = T.disegna(T.forma(w, e), T.colori(g), gira(g.normal(0, 16), g.normal(0, 8), g.normal(0, 5)), 1 / g.uniform(1 / 220, 1 / 35), g)
        p = vedi(im)
        if p is not None:
            W.append(w), E.append(e), X.append(p)
        if i % 200 == 0:
            print(f"  {seme}: {i} di {quante}", flush=True)
    return np.array(W), np.array(E), np.array(X)


def dove_cadono(T, task, quante=260):
    """Su che punto della pelle MediaPipe mette ognuno dei suoi, e quanto ci scivola quando la testa gira."""
    g, vedi = np.random.default_rng(77), occhio_di(task)
    N0, pelle, dove, yaw = T.punti @ T.V.astype("f4"), (T.tri < PELLE).all(1), [], []
    for _ in range(quante):
        y = g.uniform(-32, 32)
        V = T.forma(*T.persona(g, .8, False))
        im, (P, n) = T.disegna(V, T.colori(g), gira(y, g.uniform(-14, 14)), 60, g, S=640)
        f = vedi(im)
        if f is None:
            continue
        q = np.flatnonzero((n[:, 2] > 0) & pelle)
        d, j = cKDTree(P[q, :2]).query(np.c_[f[:, 0] * 27 / 640 - 13.5, 13.5 - f[:, 1] * 27 / 640], 12)
        z = P[q][j, 2]
        j = j[np.arange(468), np.where(z > z.max(1, keepdims=True) - .8, d, 9).argmin(1)]
        dove.append(N0[q[j]]), yaw.append(y)
    dove, yaw = np.array(dove), np.array(yaw)
    media = np.median(dove[np.abs(yaw) < 12], 0)
    curva = [np.polyfit(yaw, dove[:, k], 2) for k in range(468)]
    scivola = np.array([max(np.linalg.norm(np.polyval(c, a) - np.polyval(c, 0)) for a in (-22, 22)) for c in curva])
    q = np.flatnonzero((T.tri < VISO).all(1))
    j = q[cKDTree(N0[q]).query(media)[1]]
    return T.tri[j], T.pesi[j].astype(float), media, scivola


def sulla_pelle(T, media):
    """Punti sparsi sulla pelle che si vede da davanti, alla stessa distanza uno dall'altro, lontani da palpebre e rima delle labbra."""
    v, N, lm = T.V, T.normali(T.V), T.lm
    ov = media[OVALE][:, :2]
    ok = (np.arange(len(v)) < VISO) & (N[:, 2] > .05) & (v[:, 2] > 3) & (v[:, 1] > -9.2) & dentro(ov.mean(0) + (ov - ov.mean(0)) * 1.04, v[:, :2])
    ok &= cKDTree(np.r_[lm[36:48], lm[60:68]]).query(v)[0] > .35
    P = T.punti @ v.astype("f4")                 # dietro a qualcos'altro (narici, interno delle labbra)
    ij = ((P[:, :2] + 14) / .07).astype(int).clip(0, 399)
    z = np.full((400, 400), -1e9)
    np.maximum.at(z, (ij[:, 1], ij[:, 0]), P[:, 2])
    ij = ((v[:, :2] + 14) / .07).astype(int).clip(0, 399)
    ok &= v[:, 2] > z[ij[:, 1], ij[:, 0]] - .12
    c = np.flatnonzero(ok)
    scelti = [c[np.argmin(np.linalg.norm(v[c] - media[4], axis=1))]]
    d = np.linalg.norm(v[c] - v[scelti[0]], axis=1)
    while d.max() > PASSO:
        scelti.append(c[d.argmax()])
        d = np.minimum(d, np.linalg.norm(v[c] - v[scelti[-1]], axis=1))
    return np.array(scelti), N[scelti]


def sovrapponi(a, b):
    ma, mb = a.mean(0), b.mean(0)
    A, B = a - ma, b - mb
    U, s, Vt = np.linalg.svd(B.T @ A)
    S = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ S @ Vt
    k = (s * np.diag(S)).sum() / (A ** 2).sum()
    return k, R, mb - k * R @ ma


def porta(a, b):
    k, R, t = sovrapponi(a, b)
    return k * a @ R.T + t


def tratti(x, rif):
    """Lo stesso conto di fisionomia.forma e di FaceShape.kt."""
    k, R, t = sovrapponi(x, rif)
    a, b = R[0, 2], R[1, 2]
    return np.r_[(k * x @ R.T + t - rif).ravel(), 5 * a, 5 * b, 10 * a * a, 10 * b * b, 10 * a * b]


def main(cartella, task, quante, esce):
    D = Path(cartella)
    T = Teste(D)
    lt, lw, media, scivola = dove_cadono(T, task)
    pelle, nor = sulla_pelle(T, media)
    fermi = np.setdiff1d(np.flatnonzero(scivola < .5), [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 191, 80, 81, 82, 13, 312, 311, 310, 415])
    print("punti sulla pelle", len(pelle), "punti di MediaPipe che non scivolano", len(fermi), flush=True)
    with ProcessPoolExecutor(2) as pp:
        W, E, X = (np.concatenate(a) for a in zip(*pp.map(lette, [D] * 2, [task] * 2, [quante // 2] * 2, [1, 2])))
    X, n = X * [1, -1, -1], len(X)
    su = lambda A: np.concatenate([np.einsum("lk,...lkc->...lc", lw, A[..., lt, :]), A[..., pelle, :]], -2)
    G = su(T.V) + np.tensordot(W, su(T.I), 1) + np.tensordot(E, su(T.E), 1)
    # ---- le forme una sull'altra, e i loro modi di cambiare
    casa = media_ = su(T.V)
    for _ in range(3):
        H = np.array([porta(g, media_) for g in G])
        media_ = porta(H.mean(0), casa)
    H = np.array([porta(g, media_) for g in G])
    U, sv, Vt = np.linalg.svd((H - media_).reshape(n, -1), full_matrices=False)
    modi = Vt[:MODI] * (sv[:MODI, None] / np.sqrt(n))
    C = U[:, :MODI] * np.sqrt(n)
    print(f"quanto si perde tenendo {MODI} modi: {100 * (1 - (sv[:MODI] ** 2).sum() / (sv ** 2).sum()):.2f} %", flush=True)
    # ---- la regola
    rif = media_[:468]
    for _ in range(4):
        rif = porta(np.mean([porta(x, rif) for x in X[:800]], 0), media_[:468])
    Z = np.array([tratti(x, rif) for x in X])
    centro = Z.mean(0)
    Z = Z - centro
    prova = np.arange(n) % 8 == 0
    impara = lambda q: np.linalg.solve(Z[q].T @ Z[q] + FRENO * q.mean() * np.eye(Z.shape[1]), Z[q].T @ C[q])
    L = impara(~prova)
    err = lambda F: np.array([porta(a[468:], b[468:]) - b[468:] for a, b in zip(F, H[prova])]) * 10
    a, b = err(media_ + (Z[prova] @ L @ modi).reshape(-1, *media_.shape)), err(np.repeat(media_[None], prova.sum(), 0))
    print("teste mai viste, scarto medio in mm: %.2f (in profondità %.2f); col viso medio %.2f (%.2f)" %
          (np.linalg.norm(a, axis=2).mean(), np.abs(a[..., 2]).mean(), np.linalg.norm(b, axis=2).mean(), np.abs(b[..., 2]).mean()))
    L = impara(np.ones(n, bool))
    # ---- quanto ogni punto sta dentro al viso: 0 sul contorno, 1 due centimetri più in dentro
    P, ov = media_[468:, :2], media_[OVALE][:, :2]
    t = np.linspace(0, 1, 20)[:, None, None]
    d = cKDTree((ov * (1 - t) + np.roll(ov, -1, 0) * t).reshape(-1, 2)).query(P)[0] * np.where(dentro(ov, P), 1, -1)
    interno = liscio((d + .3) / 2.)
    # ---- dove il colore non è quello della pelle anche se è viso: occhi, sopracciglia e labbra
    lm = T.lm
    scuri = np.zeros(len(P))
    for a, r in ((lm[36:42], 1.), (lm[42:48], 1.), (lm[17:22], .7), (lm[22:27], .7), (lm[48:60], .6), (lm[31:36], .7)):
        u = np.linspace(0, len(a) - 1, 80)
        l = np.stack([np.interp(u, range(len(a)), a[:, k]) for k in range(2)], 1)
        scuri = np.maximum(scuri, liscio((r + .4 - cKDTree(l).query(T.V[pelle, :2])[0]) / .4))
    modi = modi.reshape(MODI, -1, 3)
    sm, sr = float(np.abs(modi).max() / 32000), np.abs(L).max(0) / 32000
    tab = [("media", media_.astype("<f4")), ("riferimento", rif.astype("<f4")), ("centro_regola", centro.astype("<f4")), ("modi", np.round(modi / sm).astype("<i2")),
           ("regola", np.round(L / sr).astype("<i2")), ("scala_regola", sr.astype("<f4")), ("fermi", fermi.astype("<i2")), ("normali", nor.astype("<f4")),
           ("interno", (interno * 255).round().astype("u1")), ("scuri", (scuri * 255).round().astype("u1"))]
    j = json.dumps(dict(tabelle=[[x, t.dtype.str, list(t.shape)] for x, t in tab], scala_modi=sm, teste=n, fonte="ICT-FaceKit, © 2020 USC Institute for Creative Technologies, licenza MIT"),
                   ensure_ascii=False, separators=(",", ":")).encode()
    Path(esce).write_bytes(b"FD3B" + struct.pack("<i", len(j)) + j + zlib.compress(b"".join(t.tobytes() for _, t in tab), 9))
    print(esce, Path(esce).stat().st_size, "byte")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 5200, Path(__file__).resolve().parent.parent / "server/viso.bin")
