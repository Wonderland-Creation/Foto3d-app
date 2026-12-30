"""Capelli, barba e baffi a ciocche sul modello a colori (GLB): i motori ne fanno una massa liscia dipinta, qui ci crescono sopra peli veri, che seguono il verso
che si vede e danno volume al bordo.

  1. la testa si guarda da sette lati; dove ci sono capelli lo dice una rete (hair_segmenter di MediaPipe), e i lati si mettono d'accordo fra loro;
  2. barba e baffi: nella parte bassa del viso, dove il colore non è quello della pelle (più scuro, o grigio e bianco). Baffi, barba e capelli sono pezzi separati;
  3. il verso si legge nelle righe del colore e del rilievo; dove non se ne vedono vale quello di natura: i capelli scendono dal vortice, i baffi si aprono dal
     centro, la barba va in giù;
  4. ogni ciocca nasce sulla superficie, la segue e se ne stacca appena, col colore che c'è lì sotto. Le labbra restano libere.

La massa del motore resta sotto: il taglio e il volume sono i suoi. La lunghezza dei peli della barba non si misura da una foto: è una stima. Sul telefono lo stesso
lavoro lo fa Strands.kt: chi cambia una misura qui la cambia anche là. Misure in larghezze di viso [W], da zygion a zygion (13,5 cm).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from bocca import sfuma
from occhi import lineare, liscio

RETE = Path(__file__).resolve().parent / "pc" / "capelli.tflite"      # hair_segmenter di MediaPipe (Apache 2.0)
GIRI = [(0, 0), (60, 0), (120, 0), (180, 0), (-120, 0), (-60, 0), (180, 70)]      # da dove si guarda: (di lato, dall'alto)
LATO, S = 3.2, 720                       # quanto è largo il riquadro, in pixel e in [W]
LABBRA = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
RASATO = 2.0                             # quanto mento e baffi sono più ruvidi delle guance: sotto, nella foto non c'è barba
GUANCE = [50, 280, 101, 330, 118, 347, 151, 9, 108, 337]                          # pelle di sicuro
MASCELLA = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454]


class Rete:
    """Quanto ogni pixel è capelli, 0-1."""

    def __init__(self):
        from mediapipe.tasks.python import BaseOptions, vision
        self.r = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_buffer=RETE.read_bytes()), output_confidence_masks=True, output_category_mask=False))

    def __call__(self, im):
        import mediapipe as mp
        return self.r.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(im))).confidence_masks[-1].numpy_view().squeeze().astype(np.float64)

    def chiudi(self):
        self.r.close()


def gira(lato, alto):
    a, b = np.radians(lato), np.radians(alto)
    A = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    return np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]]) @ A


def direzioni(im, z, pieno, W):
    """Il verso delle righe in ogni pixel (senza punta: ±) e quanto si vede: (x, y verso l'alto, chiarezza)."""
    from scipy import ndimage as nd
    l = np.log(lineare(im / 255.).mean(2) + .02)
    l = np.where(pieno, l, np.median(l[pieno]) if pieno.any() else 0)
    r = np.where(pieno, z - sfuma(z, 7), 0) / W * 60
    xx = xy = yy = 0
    dentro = nd.binary_erosion(pieno, iterations=5)
    for a in (l, np.clip(r, -1, 1)):
        a = sfuma(a, 1.1)
        gx, gy = np.gradient(a, axis=1) * dentro, -np.gradient(a, axis=0) * dentro
        xx, xy, yy = xx + sfuma(gx * gx, 5), xy + sfuma(gx * gy, 5), yy + sfuma(gy * gy, 5)
    d = np.sqrt((xx - yy) ** 2 + 4 * xy * xy)
    ang = .5 * np.arctan2(2 * xy, xx - yy) + np.pi / 2
    return np.cos(ang), np.sin(ang), d / (xx + yy + 2e-5)


class Testa:
    """La testa vista dai lati, con i capelli riconosciuti. [w] = i vertici nella testa raddrizzata di [R]; [p] = i punti del viso lì."""

    def __init__(self, M, w, p, rete, foto=None, rgb=None):
        from fisionomia import interi
        self.p = p = interi(p)
        self.W = W = float(np.linalg.norm(p[454] - p[234]))
        self.c = np.nanmean(p[[234, 454]], 0) + np.array([0, -.10, -.30]) * W
        import copy
        m = copy.copy(M)
        m.v = w
        self.viste = []
        for g in GIRI:
            Q = gira(*g)
            im, z, o, k = m.vista(Q, (Q @ self.c)[:2], LATO * W, S, 1_300_000)
            pieno = np.isfinite(z)
            from occhi import membrana
            from scipy import ndimage as nd
            i = nd.distance_transform_edt(~pieno, return_distances=False, return_indices=True)
            z = nd.median_filter(z[tuple(i)], 5) if pieno.any() else np.zeros((S, S))
            m1 = sfuma(pieno.astype(float), 1.6)
            z = np.where(pieno, sfuma(np.where(pieno, z, 0), 1.6) / np.maximum(m1, 1e-3), z)
            gx, gy = np.gradient(sfuma(z, 1.5), axis=1) * k, -np.gradient(sfuma(z, 1.5), axis=0) * k
            n = np.stack([-gx, -gy, np.ones_like(gx)], -1)
            n /= np.linalg.norm(n, axis=2, keepdims=True)
            v = dict(Q=Q, im=im, z=z, o=o, k=k, pieno=pieno, n=n, h=rete(im) * pieno)
            self.viste.append(v)
        assi = np.stack([v["Q"][2] for v in self.viste])
        for i, v in enumerate(self.viste):       # ogni pezzo di testa lo pettina il lato che lo vede meglio
            v["mio"] = v["pieno"] & (v["n"][..., 2] > .3)
            j, x = np.nonzero(v["mio"])
            P, q = self.punti(v, x, j), (v["n"][j, x] @ v["Q"]) @ assi.T
            suo = np.ones(len(P), bool)
            for t, u in enumerate(self.viste):   # ma solo se lo vede davvero: davanti può esserci una mano, un tablet
                if t != i:
                    r = P @ u["Q"].T
                    a, b = ((r[:, 0] - u["o"][0]) * u["k"]).astype(int).clip(0, S - 1), ((u["o"][1] - r[:, 1]) * u["k"]).astype(int).clip(0, S - 1)
                    suo &= ~((q[:, t] > q[:, i] + (1e-9 if t > i else -1e-9)) & u["pieno"][b, a] & (u["n"][b, a, 2] > .3) & (np.abs(u["z"][b, a] - r[:, 2]) < .05 * W))
            v["mio"][j, x] = suo
            v["liscio"] = sfuma(v["im"] / 255., 1.0)
        f = self.viste[0]
        g = p[GUANCE][np.isfinite(p[GUANCE]).all(1)] @ f["Q"].T
        i, j = ((g[:, 0] - f["o"][0]) * f["k"]).astype(int).clip(3, S - 4), ((f["o"][1] - g[:, 1]) * f["k"]).astype(int).clip(3, S - 4)
        self.pelle = np.median(lineare(np.concatenate([f["im"][b - 3:b + 4, a - 3:a + 4].reshape(-1, 3) for a, b in zip(i, j)]) / 255.), 0)
        self.nella_foto = None if foto is None or rgb is None else barba_nella_foto(foto[1], rgb)
        cima = np.nanmean(p[[234, 454]], 0) + np.array([0, .30, -.35]) * W      # il centro del cranio
        for v in self.viste:
            H = np.zeros((S, S))
            j, i = np.nonzero(v["pieno"])
            P = self.punti(v, i, j)
            r = np.linalg.norm((P - cima) / [.80, .95, 1.0], axis=1) / W
            H[j, i] = self.capello(P) * naturale(lineare(v["liscio"][j, i].clip(0, 1)))
            v["testa"] = np.zeros((S, S), bool)
            v["testa"][j, i] = r < .92
            # quello che non parte dalla testa (un trono, una sciarpa) non sono capelli
            q, quanti = nd.label(H > .3)
            n, su = np.bincount(q.ravel(), minlength=quanti + 1), np.bincount(q[v["testa"]], minlength=quanti + 1)
            via = su < .25 * n
            via[0] = False
            v["H"] = np.where(via[q], 0, H)
        # la rete perde pezzi, da dietro e dall'alto: chi ha lo stesso colore dei capelli certi, e un po' di sospetto, è capelli
        sicuri = np.concatenate([lineare(v["im"][v["H"] > .8] / 255.) for v in self.viste])
        if len(sicuri) > 4000:
            l = np.log(sicuri + .02)
            m, s = np.median(l, 0), np.maximum(np.median(np.abs(l - np.median(l, 0)), 0) * 1.5, .16)
            for v in self.viste:
                c = lineare(v["liscio"].clip(0, 1))
                lc = np.log(c + .02)
                suo = 1 - liscio(((lc[..., 0] - lc[..., 1]) - (m[0] - m[1]) - .28) / .25)      # molto più rosso dei capelli: è un orecchio
                v["H"] = v["H"] * suo
                d = np.abs((lc - m) / s).max(2)
                uguale = sfuma(suo * liscio((3.4 - d) / 1.2) * liscio((strano(c, self.pelle) - .45) / .3), 2) * v["pieno"] * v["testa"]
                for _ in range(9):               # si allarga a macchia d'olio, finché il colore è quello
                    v["H"] = np.maximum(v["H"], uguale * liscio((sfuma(v["H"], 9) - .12) / .25))

    def sopra(self, V, F):
        """La pelle nuova di naso e bocca ([V] nella testa raddrizzata) sta un filo sopra a quella del motore: i peli nascono da lei."""
        G = np.random.default_rng(1)
        t = V[F]
        ar = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
        i = np.searchsorted(np.cumsum(ar) / ar.sum(), G.random(500_000)).clip(0, len(F) - 1)
        a, b = np.sqrt(G.random(len(i))), G.random(len(i))
        P = np.einsum("nk,nkc->nc", np.stack([1 - a, a * (1 - b), a * b], 1), t[i])
        from scipy import ndimage as nd
        for v in self.viste:
            if v["Q"][2, 2] < .3:
                continue
            q = P @ v["Q"].T
            i, j = ((q[:, 0] - v["o"][0]) * v["k"]).astype(int).clip(0, S - 1), ((v["o"][1] - q[:, 1]) * v["k"]).astype(int).clip(0, S - 1)
            z = np.full((S, S), -np.inf)
            np.maximum.at(z, (j, i), q[:, 2])
            z = nd.grey_closing(np.where(np.isfinite(z), z, -1e6), 3)
            su = v["pieno"] & (z > v["z"]) & (z < v["z"] + .06 * self.W)
            v["z"] = np.where(su, z, v["z"])

    def punti(self, v, i, j):
        """I pixel (i, j) di una vista, in 3D nella testa raddrizzata."""
        return np.stack([v["o"][0] + (i + .5) / v["k"], v["o"][1] - (j + .5) / v["k"], v["z"][j, i]], 1) @ v["Q"]

    def capello(self, P, quale="h"):
        """Quanto sono capelli i punti [P] (nella testa raddrizzata), secondo tutti i lati che li vedono."""
        su, giu = np.zeros(len(P)), np.full(len(P), 1e-6)
        for v in self.viste:
            q = P @ v["Q"].T
            i, j = ((q[:, 0] - v["o"][0]) * v["k"]).astype(int), ((v["o"][1] - q[:, 1]) * v["k"]).astype(int)
            ok = (i >= 0) & (j >= 0) & (i < S) & (j < S)
            i, j = i.clip(0, S - 1), j.clip(0, S - 1)
            ok &= v["pieno"][j, i] & (np.abs(v["z"][j, i] - q[:, 2]) < .05 * self.W)
            peso = ok * np.clip(v["n"][j, i, 2], .05, 1) ** 2
            su += peso * v[quale][j, i]
            giu += peso
        return su / giu

    def viso_basso(self, P):
        """(quanto un punto è nella zona della barba, quanto in quella dei baffi)"""
        from scipy.spatial import cKDTree
        p, W = self.p, self.W
        buoni = np.isfinite(p).all(1)
        d = cKDTree(p[buoni]).query(P)[0] / W
        orecchie = (p[234, 1] + p[454, 1]) / 2 - .02 * W
        # sopra: dalla basetta all'angolo del naso; la guancia alta resta libera
        x = np.abs(P[:, 0] - p[2, 0]) / W
        naso, trago = p[2, 1], orecchie
        linea = np.interp(x, [0, .10, .20, .33, .46, .60], [naso, naso + .01 * W, naso - .03 * W, p[61, 1] * .5 + p[291, 1] * .5 + .05 * W, trago - .02 * W, trago])
        sotto = liscio((linea - P[:, 1]) / (.05 * W))
        # sotto la mascella: fino a metà collo
        masc = p[MASCELLA]
        masc = masc[np.isfinite(masc).all(1)]
        dm, i = cKDTree(masc).query(P)
        collo = liscio((.30 - dm / W) / .10) * (P[:, 1] < masc[i, 1]) * (x < .47) * (P[:, 2] > self.c[2] + .22 * W)
        vicino = np.maximum(liscio((.085 - d) / .03), collo)
        zona = vicino * sotto
        su, giu = np.nanmax(p[[37, 0, 267], 1]), p[2, 1]
        mezzo = np.nanmean(p[[61, 291], 1])
        baffi = zona * liscio((P[:, 1] - np.interp(x, [0, .12, .20, .26], [su - .02 * W, su - .03 * W, mezzo - .03 * W, mezzo - .09 * W])) / (.02 * W)) * liscio((.25 - x) / .03)
        return zona, baffi

    def fuori_labbra(self, P):
        """1 fuori dalle labbra, 0 sopra."""
        import cv2
        a = self.p[LABBRA, :2]
        if not np.isfinite(a).all():
            return np.ones(len(P))
        c = a.mean(0)
        a = ((a - c) / self.W * 1000).astype(np.float32).reshape(-1, 1, 2)
        q = (P[:, :2] - c) / self.W * 1000
        out = np.ones(len(P))
        for i in np.flatnonzero((np.abs(q) < 330).all(1) & (P[:, 2] > self.c[2] + .3 * self.W)):
            out[i] = np.clip((-cv2.pointPolygonTest(a, (float(q[i, 0]), float(q[i, 1])), True) - 4) / 10, 0, 1)
        return out


def naturale(c):
    """0 dove il colore (lineare) non è di capelli: il rosso di un cappello, il verde, il blu. Un rosso naturale ha al massimo quattro volte più rosso che verde."""
    r, g, b = (c[..., k] + .01 for k in range(3))
    return liscio((6.5 - r / g) / 1.5) * liscio((1.45 - g / r) / .25) * liscio((1.6 - b / r) / .25)


NEL_MENTO = [199, 208, 428, 200, 18, 83, 313, 175, 171, 396, 140, 369, 170, 395, 169, 394, 135, 364, 210, 430, 214, 434, 138, 367, 201, 421]
NEI_BAFFI = [164, 167, 393, 165, 391, 92, 322, 186, 410]


def barba_nella_foto(f, rgb):
    """Quanto mento e labbro di sopra sono più ruvidi delle guance nella foto (mento, baffi): 1 = rasati, 1,5 un'ombra di barba, 3 corta, 6 folta. Il colore non basta:
    sotto il mento c'è ombra, e i motori fanno grigio anche un mento rasato."""
    import cv2
    k, c, n = 400 / max(float(np.linalg.norm(f[454, :2] - f[234, :2])), 1.), f[2, :2], 640
    if k > 5:                                    # viso troppo piccolo: i peli nella foto non ci sono
        return None
    im = cv2.warpAffine(rgb, np.float32([[k, 0, n / 2 - c[0] * k], [0, k, n / 2 - c[1] * k]]), (n, n), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    l = np.log(lineare(im / 255.) @ [.3, .55, .15] + .02)
    h = sfuma(l, 1.2) - sfuma(l, 4)
    e = np.sqrt(sfuma(h * h, 7))
    i, j = ((f[:468, :2] - c) * k + n / 2).astype(int).clip(0, n - 1).T
    g = max(float(np.median(e[j[GUANCE], i[GUANCE]])), .02)
    return tuple(float(np.median(e[j[x], i[x]])) / g for x in (NEL_MENTO, NEI_BAFFI))


def strano(c, pelle):
    """Quanto un colore (lineare) è lontano da quello della [pelle]: più scuro, più grigio, più chiaro. Un'ombra è più scura ma della stessa tinta, e conta meno."""
    l, p = np.log(c + .02), np.log(pelle + .02)
    d = l @ [.3, .55, .15] - p @ [.3, .55, .15]
    t = (l[..., 0] - l[..., 2]) - (p[0] - p[2])
    return np.sqrt((t / .42) ** 2 + (np.minimum(d + .30, 0) / .55) ** 2 + (np.maximum(d - .20, 0) / .40) ** 2)


def steso(c, peso, r=7):
    """Il colore [c] dei peli certi ([peso]) steso anche dove si vede la pelle: un pelo al bordo non è color pelle."""
    q = sfuma(peso, r)[..., None]
    b = sfuma(c * peso[..., None], r) / np.maximum(q, 1e-4)
    k = (liscio(peso * 1.3) + (1 - liscio(q[..., 0] / .02)))[..., None].clip(0, 1)
    return c * k + b * (1 - k)


def natura(T, P, che):
    """Il verso dei peli dove non se ne vedono (nella testa raddrizzata)."""
    W, p = T.W, T.p
    if che == "capelli":
        vortice = np.nanmean(p[[234, 454]], 0) + np.array([.03, .92, -.62]) * W
        d = (P - vortice) / W
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        d[:, 1] -= .35 + 1.0 * liscio((p[234, 1] - P[:, 1]) / (.5 * W) + .3)
        return d
    x = (P[:, 0] - p[2, 0]) / W
    if che == "baffi":
        return np.stack([np.clip(x / .035, -1, 1) * .95, -.35 - 1.2 * np.clip(np.abs(x) - .12, 0, .2) / .1, np.full(len(P), .1)], 1)
    lato = np.clip(np.abs(x) - .10, 0, .3) / .3
    return np.stack([-np.sign(x) * .22 * lato, np.full(len(P), -1.), .45 - .35 * lato], 1)


def pettina(T, v, m, che, G):
    """Il verso di ogni pixel della vista [v] dove [m] > 0: (x, y) in pixel, y in giù."""
    j, i = np.nonzero(m > .02)
    X, Y = np.zeros((S, S)), np.zeros((S, S))
    d = natura(T, T.punti(v, i, j), che) @ v["Q"].T
    n = v["n"][j, i]
    d = d - n * (d * n).sum(1, keepdims=True)
    d = d[:, :2] / np.maximum(np.linalg.norm(d[:, :2], axis=1, keepdims=True), 1e-6)
    a, b, chiaro = (x[j, i] for x in v["versi"])
    s = a * d[:, 0] + b * d[:, 1]
    fid = liscio((chiaro - .22) / .30) * liscio((np.abs(s) - .10) / .30) * (1. if che == "capelli" else .55)
    u = np.stack([a, b], 1) * np.sign(s)[:, None]
    d = d * (1 - fid)[:, None] + u * fid[:, None]
    X[j, i], Y[j, i] = d[:, 0], -d[:, 1]
    mm = np.maximum(sfuma((m > .02).astype(float), 4), 1e-3)
    X, Y = sfuma(X, 4) / mm, sfuma(Y, 4) / mm
    q = np.maximum(np.hypot(X, Y), 1e-6)
    return X / q, Y / q


def prendi(a, x, y):
    from scipy import ndimage as nd
    return nd.map_coordinates(a, [y, x], order=1, mode="nearest") if a.ndim == 2 else np.stack([nd.map_coordinates(a[..., k], [y, x], order=1, mode="nearest") for k in range(a.shape[2])], 1)


def ciocche(T, maschere, colori, che, quanti, lunghi, largo, alza, passi, G, lunga=None):
    """Le ciocche di un tipo: (vertici, triangoli, colori, normali) nella testa raddrizzata. [maschere] = quanto sono fitte, vista per vista; [lunghi], [largo] in [W];
    [alza](u) = di quanto si staccano; [lunga](punti) = quanto sono lunghe lì, 0-1."""
    aree = [np.where(v["mio"] & (m > .08), m / np.maximum(v["n"][..., 2], .3), 0) for v, m in zip(T.viste, maschere)]
    tot = sum(a.sum() for a in aree)
    out, base, W = [], 0, T.W
    if tot < 50:
        return None
    u = np.linspace(0, 1, passi)
    for v, m, a, tinta in zip(T.viste, maschere, aree, colori):
        n = int(round(quanti * a.sum() / tot))
        if n < 3:
            continue
        X, Y = pettina(T, v, m, che, G)
        c = np.cumsum(a.ravel())
        q = np.searchsorted(c, (np.arange(n) + G.random(n)) / n * c[-1]).clip(0, S * S - 1)
        x, y = q % S + G.random(n) - .5, q // S + G.random(n) - .5
        # le ciocche vicine vanno insieme: la piega e il tono cambiano a macchie, e poi un po' da pelo a pelo
        macchie = [sfuma(G.normal(size=(S, S)), r) * r * 3.5 for r in (9, 5)]
        piega = prendi(macchie[0], x, y) * .22 + G.normal(0, .10, n)
        tono = np.exp(prendi(macchie[1], x, y) * .16 + G.normal(0, .15, n))
        L = lunghi * W * G.uniform(.55, 1.15, n)
        if lunga is not None:
            L = L * lunga(T.punti(v, q % S, q // S))
        passo = L * v["k"] / (passi - 1)
        P2, vivo, fin = [np.stack([x, y], 1)], np.ones(n, bool), np.zeros(n, int)
        for k in range(1, passi):
            dx, dy = prendi(X, x, y), prendi(Y, x, y)
            t = piega * (.3 + k / passi)
            nx, ny = x + passo * (dx * np.cos(t) - dy * np.sin(t)), y + passo * (dx * np.sin(t) + dy * np.cos(t))
            z0, z1 = prendi(v["z"], x, y), prendi(v["z"], nx, ny)
            vivo &= (nx > 2) & (ny > 2) & (nx < S - 3) & (ny < S - 3) & (np.abs(z1 - z0) < 2.2 * passo / v["k"] + .004 * W)
            vivo &= (prendi(m, nx, ny) > .10) & (prendi(v["n"][..., 2], nx, ny) > .15)
            x, y = np.where(vivo, nx, x), np.where(vivo, ny, y)
            fin += vivo
            P2.append(np.stack([x, y], 1))
        ok = fin >= max(2, passi // 3)
        if not ok.any():
            continue
        # chi si è fermato prima si ridistribuisce sui suoi passi, così la punta è sempre una punta
        P2, fin = np.stack(P2, 1)[ok], fin[ok]
        t = u[None] * fin[:, None]
        k0 = np.floor(t).astype(int).clip(0, passi - 2)
        r = np.arange(len(fin))[:, None]
        P2 = P2[r, k0] * (1 - (t - k0))[..., None] + P2[r, k0 + 1] * (t - k0)[..., None]
        N1 = len(fin)
        px, py = P2[..., 0].ravel(), P2[..., 1].ravel()
        nor = prendi(v["n"], px, py)
        nor /= np.linalg.norm(nor, axis=1, keepdims=True)
        P = np.stack([v["o"][0] + (px + .5) / v["k"], v["o"][1] - (py + .5) / v["k"], prendi(v["z"], px, py)], 1)
        ribelle = np.where(G.random(N1) < .05, G.uniform(1.8, 3.2, N1), G.uniform(.45, 1.25, N1))
        P = (P + nor * (alza(u)[None] * ribelle[:, None] * W * (fin / (passi - 1))[:, None] ** .5).reshape(-1, 1)).reshape(N1, passi, 3)
        nor = nor.reshape(N1, passi, 3)
        D = np.gradient(P, axis=1)
        D /= np.maximum(np.linalg.norm(D, axis=2, keepdims=True), 1e-12)
        fianco = np.cross(D, nor)
        fianco /= np.maximum(np.linalg.norm(fianco, axis=2, keepdims=True), 1e-9)
        giro = G.uniform(-.7, .7, N1)[:, None, None]                                # ogni ciocca prende la luce a modo suo
        su = np.cross(fianco, D)
        f2 = fianco * np.cos(giro) + su * np.sin(giro)
        su = su * np.cos(giro) - fianco * np.sin(giro)
        w = (largo * W * G.uniform(.6, 1.3, N1)[:, None] * (.55 + .45 * np.minimum(u * 5, 1)) * (1 - u ** 2.2 * .93))[..., None]
        V = np.stack([P - f2 * w / 2, P + f2 * w / 2], 2).reshape(-1, 3)
        NN = np.stack([su - f2 * .45, su + f2 * .45], 2).reshape(-1, 3)
        NN /= np.linalg.norm(NN, axis=1, keepdims=True)
        col = prendi(tinta, px, py).clip(0, 1).reshape(N1, passi, 3)
        col = col * (.55 + .45 * col[:, :1].mean(2, keepdims=True) / np.maximum(col.mean(2, keepdims=True), 1e-3)).clip(.6, 1.5)
        col = col * tono[ok][:, None, None] * (.74 + .42 * u)[None, :, None]             # più scure alla radice
        k = (np.arange(N1)[:, None] * passi + np.arange(passi - 1)[None]).ravel() * 2
        F = np.r_[np.c_[k, k + 1, k + 2], np.c_[k + 1, k + 3, k + 2]]
        out.append((V @ v["Q"], F + base, np.repeat(col.reshape(-1, 3), 2, 0).clip(0, 1), NN @ v["Q"]))
        base += len(V)
    return tuple(np.concatenate(x) for x in zip(*out)) if out else None


def metti(g, T, R, nome, orecchie=(), seme=0, quota=1.):
    """Mette capelli, barba e baffi nel GLB [g]. [orecchie] = quanto si è lontani da ognuna (orecchie.metti): lì sopra niente capelli. [quota] = quanti
    peli, 0-1: su una testa piccola in una figura intera non si vedrebbero. Torna il rapporto."""
    G, W, rap = np.random.default_rng(300 + seme), T.W, {}
    cap, bar, baf, mis, dati = [], [], [], [], []
    for v in T.viste:
        v["versi"] = direzioni(v["im"], v["z"], v["pieno"], W)
        j, i = np.nonzero(v["pieno"])
        P = T.punti(v, i, j)
        zona, baffi = T.viso_basso(P)
        d = np.full(len(P), 9.)
        for o in orecchie:
            vic = np.flatnonzero(np.abs(P[:, 1] - T.p[234, 1]) < .5 * W)
            d[vic] = np.minimum(d[vic], o(P[vic]))
        H = v["H"][j, i] * (1 - liscio(zona * 1.6)) * liscio((d - .10) / .25)
        dati.append((v, i, j, P, zona, baffi, d, H, strano(lineare(v["liscio"][j, i].clip(0, 1)), T.pelle)))
    # quanto è forte la barba qui: conta chi le somiglia, non l'ombra sulla guancia
    s = np.concatenate([x[8][(x[4] > .6) & (x[5] < .3) & x[0]["mio"][x[2], x[1]]] for x in dati])
    forte = float(np.percentile(s, 75)) if len(s) > 200 else 0.
    for v, i, j, P, zona, baffi, d, H, s in dati:
        b = baffi * (0 if T.nella_foto is None else liscio((T.nella_foto[1] - 2.5) / 1.5))          # se nella foto ci sono di sicuro, valgono anche dove il motore li ha fatti grigi
        pelo = liscio((s - max(.60, .42 * forte) * (1 - b) - max(.45, .22 * forte) * b) / (max(.50, .30 * forte) * (1 - b) + max(.40, .18 * forte) * b)) * zona * T.fuori_labbra(P) * (d > .25)
        im = lambda a: (lambda o: (o.__setitem__((j, i), a), o)[1])(np.zeros((S, S)))
        cap.append(sfuma(im(liscio((H - .35) / .35)), 1.5))
        bar.append(sfuma(im(pelo * (1 - baffi)), 1.5))
        baf.append(sfuma(im(pelo * baffi), 1.2))
        peso = v["mio"][j, i] / np.maximum(v["n"][j, i, 2], .3) / (v["k"] * W) ** 2
        mis.append([(H > .5) @ peso, ((H > .5) & (P[:, 1] < np.nanmean(T.p[[61, 291], 1]))) @ peso, (pelo * (1 - baffi) > .4) @ peso, (zona * (1 - baffi) > .5) @ peso,
                    (pelo * baffi > .4) @ peso, (baffi > .5) @ peso])
    lin = [lineare(v["liscio"].clip(0, 1)) for v in T.viste]
    ccap, cbar = [steso(c, m) for c, m in zip(lin, cap)], [steso(c, np.maximum(a, b)) for c, a, b in zip(lin, bar, baf)]
    acap, abasso, abar, zbar, abaf, zbaf = np.sum(mis, 0)
    pezzo = lambda che, x, ruvido: g.aggiungi(f"{che}{nome}", x[0] @ R, x[1], g.materiale(che, ruvido=ruvido, doubleSided=True), ombra=x[2], nor=x[3] @ R)
    if acap > .12:
        lunghi = abasso > .07 * acap + .05
        L, largo, passi = (.62, .0075, 13) if lunghi else (.21, .0062, 8)
        n = int(max(.25, quota) * np.clip(3.2 * acap / (L * .72 * largo * .70), 900, 11000))
        x = ciocche(T, cap, ccap, "capelli", n, L, largo, lambda u: -.002 + .0105 * np.sin(np.pi * np.clip(u * .80 + .06, 0, 1)), passi, G)
        if x:
            pezzo("Capelli", x, .52)
            rap["capelli"] = dict(ciocche=len(x[1]) // (2 * (passi - 1)), lunghi=bool(lunghi))
    rap["barba_nella_foto"] = None if T.nella_foto is None else [round(x, 1) for x in T.nella_foto]
    corta = float(np.interp(forte, [.8, 1.3, 2.2], [.30, .75, 1.]))                 # senza foto lo dice il modello: una ricrescita si vede poco
    for che, m, a, z, L, largo, minimo, foto in (("Barba", bar, abar, zbar, .062, .0032, .12, 0), ("Baffi", baf, abaf, zbaf, .070, .0032, .25, 1)):
        copre = a / max(z, 1e-6)
        ruvida = T.nella_foto[foto] if T.nella_foto else None
        if copre < minimo or ruvida is not None and ruvida < RASATO:
            continue
        L = L * (corta if ruvida is None else float(np.interp(ruvida, [RASATO, 3.5, 6], [.30, .50, 1.])))
        n = int(max(.25, quota) * np.clip(3.2 * a / (L * .8 * largo * .7), 200, 8000 if che == "Barba" else 1800))
        x = ciocche(T, m, cbar, che.lower(), n, L, largo, lambda u: -.003 + L * (.30 if che == "Barba" else .20) * u ** 1.25, 6, G)
        if x:
            pezzo(che, x, .6)
            rap[che.lower()] = dict(peli=len(x[1]) // 10, copre=round(float(copre), 2), lunghi_mm=round(L * 135, 1))
    return rap
