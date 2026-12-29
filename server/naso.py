"""Il naso vero sul modello a colori (GLB): il motore fa la punta tonda e dipinge le narici di scuro, qui si rifà con la forma di un naso vero.

  1. la forma è quella media di scansioni vere (naso.bin: dorso, punta, ali, columella e le due narici cave) con le forme che può prendere: si cerca la
     combinazione che mette ali, punta e narici dove sono nella foto e la quota dov'è sul modello, e quel che resta si aggiusta punto per punto;
  2. l'apertura delle narici si legge nella foto, una per una: non sono mai uguali;
  3. si posa sul viso del modello seguendone la pelle, così il bordo della toppa non si vede; la pelle vecchia lì sotto si toglie;
  4. si scolpiscono le forme che nella media si perdono: la piega attorno alle ali, le due cupole della punta, i piani di fianco;
  5. i colori vengono dalla foto, portati alla luce del modello; i pori stanno nelle mappe, più larghi e lucidi su punta e ali; dentro la narice la pelle si
     fa rossa e scura a mano a mano, non è un buco nero.

Gira insieme a occhi e bocca (occhi.py), che gli passa i visi già trovati, e lascia libera la zona degli occhi e delle labbra. Sul telefono lo stesso lavoro lo fa
RealNose.kt: chi cambia una misura qui la cambia anche là. L'STL non cambia. Un naso coperto resta com'era. Misure in larghezze di naso [L], da un'ala
all'altra: un naso vero è largo 3,9 cm; le misure dello stampo sono in centimetri.
"""
from __future__ import annotations

import json
import struct
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np

from bocca import (_lineare, dalla_foto_ai_punti, leggi, pelle_a_confronto, raddrizza_labbro, rumore, sfuma, suddividi, tavola, triangoli)
from occhi import GIU, SU, ZONA, contorno, davanti, dentro_a, liscio, lineare, membrana, normali, schermo, tri_attorno

FILE = Path(__file__).resolve().parent / "naso.bin"
ALI = (129, 358)                              # la larghezza del naso
PUNTA, BASE = 4, 2
SOTTO_NASO = [98, 97, 2, 326, 327]            # la riga dove il naso finisce sul labbro
LABBRO = [185, 40, 39, 37, 0, 267, 269, 270, 409]      # il bordo di sopra del rosso
FIANCHI = [129, 358, 203, 423, 142, 371, 126, 355, 36, 266, 209, 429]      # la pelle di fianco al naso: una mascherina o una mano la portano avanti
OSTACOLO = .26        # quanto può stare più avanti del viso, in larghezze di naso
ALTRO = -.13          # quanto il naso può essere meno rosso del resto della pelle nella foto: sotto, c'è altro
STRANO = .16          # quanto lo stampo può restare lontano dai punti: oltre non è un naso di persona (cartoni, maschere)
LONTANO = -.32        # cm dall'orlo: più vicino, dentro e fuori sono la stessa piega e lo spessore non vuol dire niente
SOPRA = -.45           # e il fondo della narice poggia sul labbro: contano solo punta, ali e dorso (altezza sullo stampo)
FINE = 1.10           # fin dove arriva la toppa: passa sotto la pelle vecchia, che comincia un po' prima
VERSIONE = 1
# quanto contano i punti del viso: narici e ali di più, i dintorni solo per la scala
FORTI = {1: 1.2, 4: 1.2, 2: 1.2, 94: 1., 19: 1., 129: 1.4, 358: 1.4, 98: 1.2, 327: 1.2, 64: 1.2, 294: 1.2, 48: 1.2, 278: 1.2, 97: 1.1, 326: 1.1}
DEBOLI = {36, 266, 101, 330, 100, 329, 120, 349, 121, 350, 206, 426, 203, 423, 142, 371, 165, 391, 167, 393, 164, 47, 277}


# ------------------------------------------------------------------ la forma
@lru_cache(1)
def stampo():
    """naso.bin, e le tabelle per renderlo sedici volte più fitto."""
    from scipy import sparse
    d = FILE.read_bytes()
    n = struct.unpack_from("<i", d, 4)[0]
    s = json.loads(d[8:8 + n])
    corpo, o = zlib.decompress(d[8 + n:]), 0
    s["nomi"] = s["pose"] + s["forme"]
    for nome, tipo, forma in s.pop("tabelle"):
        q = int(np.prod(forma))
        s[nome] = np.frombuffer(corpo, tipo, q, o).reshape(forma)
        o += q * np.dtype(tipo).itemsize
    s["forme_d"] = np.cumsum(s["forme"], axis=1, dtype=np.int16).astype(np.float32) * s["scala"]
    F = s["F"].astype(int)
    s["tri"] = triangoli(F)
    A, uv = sparse.identity(len(s["P"]), format="csr"), s["uv"].astype(float)
    for _ in range(2):
        S, F = suddividi(F, A.shape[0])
        A, uv = S @ A, _lineare(S, uv)
    lo, hi = uv.min(0), uv.max(0)
    s["fitta"], s["F_fitta"], s["uv_fitta"], s["aspetto"] = A.tocsr(), F, (uv - lo) / (hi - lo), float((hi - lo)[1] / (hi - lo)[0])
    f = lambda k, m=1: A @ (s[k].astype(float) / m)
    s["campi"] = dict(cavo=f("cavo"), racc=f("racc"), solco=f("solco", 255), grasso=f("grasso", 255), X=A @ s["P"].astype(float))
    from scipy.spatial import cKDTree
    X, cavo = s["campi"]["X"], s["campi"]["cavo"]
    pel, N = np.flatnonzero((cavo < LONTANO) & (X[:, 1] > SOPRA)), normali(X, triangoli(F))
    s["campi"]["parete"] = np.zeros(len(X))
    s["campi"]["parete"][cavo > 0] = np.minimum(parete(X[cavo > 0], cKDTree(X[pel]), X[pel], N[pel])[0], .5)
    # chi è vicino a chi, sulla maglia grossa
    e = np.concatenate([s["F"][:, [k, (k + 1) % 4]] for k in range(4)]).astype(int)
    e = np.unique(np.sort(e, 1), axis=0)
    s["lati"] = e
    s["N"] = normali(s["P"].astype(float), s["tri"])
    s["dentro"] = np.zeros(len(s["P"]), bool)
    s["dentro"][s["sacca"]] = True
    return s


def griglia(M, w, tri, L, p, qm, lenti=(), labbra=None):
    """Il viso del modello attorno al naso, su una griglia: quota, colore, normale, e dove non si può andare (occhi, occhiali e labbra). [lenti] = gli occhi che
    hanno davanti un occhiale: lì sotto si lascia posto anche alla montatura. [labbra] = il bordo del rosso come lo farà la bocca, se si rifà anche lei."""
    from scipy import ndimage as nd
    from scipy.spatial import cKDTree
    passo = L / 130
    cen = np.array([(qm[ALI[0], 0] + qm[ALI[1], 0]) / 2, qm[BASE, 1] + .42 * L])
    n = int(1.76 * L / passo) + 1
    lo = cen - .88 * L
    X, Y = np.meshgrid(lo[0] + passo * np.arange(n), lo[1] + passo * np.arange(n))
    z, qt, pe = davanti(M, w, tri, lo, passo, n)
    c0 = float(np.nanmedian(p[[x for x in ALI + (BASE, 97, 326)], 2]))
    bene = np.isfinite(z) & (z - c0 < 1.6 * L) & (z - c0 > -1.0 * L)
    if bene.mean() < .70:
        return None
    z = np.where(bene, z, membrana(np.where(bene, z, c0), bene))
    med = nd.median_filter(z, 9)
    punta = np.abs(z - med) > .035 * L
    z = np.where(punta, med, z)
    col, nor, visto = np.zeros((n, n, 3)), np.zeros((n, n, 3)), qt >= 0
    col[visto] = M.colore(qt[visto], pe[visto])
    nor[visto] = np.einsum("nk,nkc->nc", pe[visto], M.n[M.f[qt[visto]]])
    pulito = bene & ~nd.binary_dilation(punta)
    col = membrana(np.where(pulito[..., None], col, 0), pulito)
    # la zona degli occhi e quella delle labbra: lì la pelle resta quella che c'è
    XY = np.c_[X.ravel(), Y.ravel()]
    vieta = np.zeros((n, n))
    for l in SU:
        su, giu = qm[SU[l], :2], qm[GIU[l], :2]
        if np.isfinite(su).all() and np.isfinite(giu).all():
            Lo = float(np.linalg.norm(su[0] - su[-1]))
            C = contorno(su, giu)
            d = cKDTree(C).query(XY)[0].reshape(n, n)
            d = np.where(dentro_a(C, X, Y), 0, d) - (.82 if l in lenti else ZONA + .06) * Lo
            vieta = np.maximum(vieta, 1 - d / (.16 * L))
    lab, sotto = qm[LABBRO, :2], np.zeros((n, n))
    if labbra is not None:                               # il bordo di sopra, da un angolo all'altro
        a, b = labbra[labbra[:, 0].argmin()], labbra[labbra[:, 0].argmax()]
        su = labbra[labbra[:, 1] >= np.interp(labbra[:, 0], [a[0], b[0]], [a[1], b[1]]) - 1e-9]
        lab = su[np.argsort(su[:, 0])]
    if labbra is not None and np.isfinite(lab).all():    # solo se si rifà anche la bocca: da sola la toppa deve combaciare con quello che c'è
        z = raddrizza_labbro(z, X, Y, lo, passo, lab, qm)
    if np.isfinite(lab).all():
        filtro = max(float(qm[BASE, 1] - lab[:, 1].max()), .02 * L)
        fitto = np.stack([np.interp(np.linspace(0, 1, 90), np.linspace(0, 1, len(lab)), lab[:, k]) for k in (0, 1)], 1)
        d = cKDTree(fitto).query(XY)[0].reshape(n, n)
        d = np.where(Y < np.interp(X, fitto[:, 0], fitto[:, 1]), 0, d) - .45 * filtro            # il resto serve alla bocca, per raccordarsi
        sotto = 1 - d / max(.35 * filtro, .02 * L)
        vieta = np.maximum(vieta, sotto)
    return dict(X=X, Y=Y, z=z, col=col, nor=nor, lo=lo, passo=passo, n=n, cen=cen, pulito=pulito, vieta=vieta, unito=liscio((sotto - .4) / .3) if labbra is not None else np.zeros((n, n)), ruvido=M.ruvido(qt[visto], pe[visto]))


class Camera:
    """Da dove è stata scattata la foto, rispetto al modello. Il naso sporge: se nella foto il viso è appena inclinato, o preso da vicino, punta e narici finiscono
    un paio di millimetri più su o di lato di dove sono. Si ricava dai punti del viso, che si conoscono in tutti e due: pixel = centro + (A·X + t) / (1 - ζ·inv),
    con ζ = quanto il punto sta verso la macchina e inv = 1 / distanza."""

    def __init__(self, p, f, L):
        k = np.setdiff1d(np.arange(468), CONTORNO)
        k = k[np.isfinite(p[k]).all(1)]
        self.c = np.median(p[k], 0)
        self.f = np.median(f[k, :2], 0)
        X, y = p[k] - self.c, f[k, :2] - self.f
        base = np.where(np.linalg.norm(p[k, :2] - p[PUNTA, :2], axis=1) < 1.0 * L, .5, 1.)
        base[np.isin(k, BOCCA)] = .2
        meglio = None
        for inv in np.r_[0, np.linspace(.035, .28, 8)] / L:                      # da lontanissimo a 14 cm
            z = np.zeros(len(k))
            w = base
            for _ in range(6):
                q = (1 - z * inv)[:, None]
                M = np.c_[X, np.ones(len(k))] / q
                S = np.linalg.lstsq(M * w[:, None], y * w[:, None], rcond=None)[0].T
                v = np.cross(S[0, :3], S[1, :3])                                 # y dei pixel va in giù: la macchina sta dalla parte opposta
                v = -v / max(np.linalg.norm(v), 1e-12)
                z = X @ v
                r = np.linalg.norm(M @ S.T - y, axis=1)
                w = base / np.maximum(1, r / max(1.5 * np.median(r), 1e-9))
            e = float(np.average(np.minimum(r, 3 * np.median(r)) ** 2, weights=base)) * (1 + .10 * (inv * L / .10) ** 2 * (inv * L > .10) + 1e-3)
            if meglio is None or e < meglio[0]:
                meglio = e, inv, S, v, float(np.sqrt(np.mean(r ** 2)))
        _, self.inv, self.S, self.v, self.resto = meglio

    def pixel(self, X):
        X = X - self.c
        return self.f + (X @ self.S[:, :3].T + self.S[:, 3]) / (1 - X @ self.v * self.inv)[:, None]

    def modello(self, f, z):
        """Il punto del modello (x, y) che sta a quota [z] e nella foto cade in [f]."""
        y, zz = f - self.f, z - self.c[2]
        a, b = self.S[:, :2], self.S[:, 2:3]
        out = np.full((len(f), 2), np.nan)
        for i in np.flatnonzero(np.isfinite(zz) & np.isfinite(y).all(1)):
            # (A·xy + b·z + t) = y·(1 - (v·X)·inv), lineare in xy
            M = a + self.inv * np.outer(y[i], self.v[:2])
            out[i] = np.linalg.solve(M, y[i] * (1 - zz[i] * self.v[2] * self.inv) - b[:, 0] * zz[i] - self.S[:, 3])
        return out + self.c[:2]


CONTORNO = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21,
            54, 103, 67, 109]                  # il bordo del viso: scivola quando la testa gira
BOCCA = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409, 78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 191, 80, 81, 82, 13, 312,
         311, 310, 415]


def bersagli(p, qm, vista):
    """Dove devono andare i punti del viso: la foto se il viso guarda avanti, il modello se nella foto è girato (lì la punta del naso copre un lato)."""
    s = stampo()
    k = s["lm"].astype(int)
    fid = float(np.clip((vista - .80) / .14, 0, 1)) * .75
    a, b = qm[k, :2], p[k, :2]
    return np.where(np.isfinite(b), a * fid + np.nan_to_num(b) * (1 - fid), a)


def adatta(T, g, L):
    """Lo stampo nella forma di questo naso: (punti nella testa raddrizzata, forme usate, scarto medio dai punti in [L], unità per centimetro).
    I punti del viso dicono dove stanno le cose viste di fronte, la superficie del modello quanto sporgono."""
    from scipy.optimize import lsq_linear
    s = stampo()
    X0, D = s["P"].astype(float), s["forme_d"].astype(float)
    nf, np_ = len(D), len(s["pose"])
    lt, lw, lm = s["lm_i"].astype(int), s["lm_w"].astype(float), s["lm"].astype(int)
    H0, HD = np.einsum("nk,nkc->nc", lw, X0[lt]), np.einsum("nk,fnkc->fnc", lw, D[:, lt])
    peso = np.array([FORTI.get(k, .35 if k in DEBOLI else .8) for k in lm]) * np.isfinite(T).all(1)
    T = np.nan_to_num(T)
    cm = s["larga"] / L
    c0 = np.average(T, axis=0, weights=peso)
    Tc = (T - c0) * cm
    # i punti della superficie: davanti, lontano dalle narici, uno ogni due
    q = np.flatnonzero((s["N"][:, 2] > .30) & (s["cavo"] < -.28) & (s["racc"] < 1.1))[::2]
    pz0 = np.clip((s["N"][q, 2] - .30) / .4, 0, 1) * np.where(s["solco"][q] > 90, .4, 1)
    c, a, u, w0 = np.zeros(nf), 1., np.zeros(2), 0.
    z0 = float(np.median(g["z"]))
    for giro in range(5):
        righe, noto = [], []
        for k in (0, 1):
            A = np.zeros((len(lm), nf + 4))
            A[:, :nf], A[:, nf], A[:, nf + 1 + k] = HD[:, :, k].T, -Tc[:, k], -1
            righe.append(A * peso[:, None]), noto.append(-H0[:, k] * peso)
        V = X0 + np.tensordot(c, D, 1)
        if giro:
            xy = (V[q, :2] - u) / (a * cm) + c0
            z = (leggi(g, g["z"], xy) - z0) * cm
            pul = leggi(g, g["pulito"].astype(float), xy)
            r = V[q, 2] - a * z - w0 if giro > 1 else np.zeros(len(q))
            r = r - (np.median(r) if giro > 1 else 0)
            pz = .30 * pz0 * pul / np.maximum(1, np.abs(r) / .20)
            A = np.zeros((len(q), nf + 4))
            A[:, :nf], A[:, nf], A[:, nf + 3] = D[:, q, 2].T, -z, -1
            righe.append(A * pz[:, None]), noto.append(-X0[q, 2] * pz)
        righe.append(np.diag(np.r_[np.full(np_, .9), np.full(nf - np_, .30), 0, 0, 0, 1e-4])), noto.append(np.zeros(nf + 4))
        lo = np.r_[np.zeros(np_), np.full(nf - np_, -2.6), .6, -99, -99, -99]
        x = lsq_linear(np.concatenate(righe), np.concatenate(noto), (lo, np.r_[np.full(np_, 1.), np.full(nf - np_, 2.6), 1.7, 99, 99, 99])).x
        c, a, u, w0 = x[:nf], x[nf], x[nf + 1:nf + 3], x[nf + 3]
    V = X0 + np.tensordot(c, D, 1)
    k3 = 1 / (a * cm)
    V = np.c_[(V[:, :2] - u) * k3 + c0, (V[:, 2] - w0) * k3 + z0]
    # quel che resta: ogni punto tira la pelle che ha attorno, ma non tutto (i punti sbagliano di mezzo millimetro)
    resto = T - np.einsum("nk,nkc->nc", lw, V[lt])[:, :2]
    d2 = ((X0[:, None] - H0[None]) ** 2).sum(2)
    pw = np.exp(-d2 / (2 * .42 ** 2)) * peso
    pelle = ~s["dentro"]
    muovi = (pw @ resto) / (pw.sum(1, keepdims=True) + 1.5)
    V[pelle, :2] += muovi[pelle]
    V[~pelle, :2] += np.einsum("nk,nkc->nc", s["sacca_w"], muovi[s["sacca_i"]])
    return V, {x: round(float(y), 2) for x, y in zip(s["nomi"], c) if y > .12 and x in s["pose"]}, float((np.linalg.norm(resto, axis=1) * peso).sum() / peso.sum() / L), k3


# ------------------------------------------------------------------ le narici, lette nella foto
COPERTA = .08         # quanto resta alta (poi [liscia_orlo] la riapre un po') l'apertura di una narice che nella foto la punta copre


def misura(im):
    """Centro e semiassi (matrice) di una macchia."""
    j, i = np.nonzero(im)
    X = np.c_[i, j].astype(float)
    w, U = np.linalg.eigh(np.cov(X.T))
    return X.mean(0), U @ np.diag(np.sqrt(np.maximum(w, 1e-6))) @ U.T


def narici(V, foto, rgb, cam, L):
    """L'apertura di ogni narice com'è nella foto: (di quanto spostare ogni punto dell'orlo dello stampo, come si è letta). None dove non si capisce."""
    import cv2
    from scipy import ndimage as nd
    s = stampo()
    f = foto[1]
    Lp = float(np.linalg.norm(f[ALI[0], :2] - f[ALI[1], :2]))
    if Lp < 40:
        return [None, None], ["stampo", "stampo"]
    S = 420
    tutti = cam.pixel(V[s["orlo"].astype(int)])
    cen = tutti.mean(0)
    k = S / (1.25 * Lp)
    im = cv2.warpAffine(rgb, np.float32([[k, 0, S / 2 - cen[0] * k], [0, k, S / 2 - cen[1] * k]]), (S, S), flags=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    luce = lineare(cv2.GaussianBlur(im, (0, 0), max(1., .008 * S)).astype(float) / 255) @ [.3, .55, .15]
    out, come, mezzo = [], [], len(s["orlo"]) // 2

    def chiudi(P, m):
        """Dove dovrebbe esserci il buco si vede pelle: la punta o l'ala lo coprono, quindi l'orlo di sopra scende verso quello di sotto."""
        c, C = misura(m)
        w, U = np.linalg.eigh(C)
        u = U[:, 0] * np.sign(U[1, 0] or 1)                         # il lato corto dell'apertura, verso il basso della foto
        q = (P - c) @ u
        sotto = np.percentile(q, 85)
        return np.where(q < sotto, sotto + (q - sotto) * COPERTA, q)[:, None] * u + (P - c) - q[:, None] * u + c - P
    for orlo in (s["orlo"][:mezzo].astype(int), s["orlo"][mezzo:].astype(int)):
        P = (cam.pixel(V[orlo]) - cen) * k + S / 2
        porta = lambda d: cam.modello((P + d - S / 2) / k + cen, V[orlo, 2]) - V[orlo, :2]
        o = P.mean(0)
        giro = np.argsort(np.arctan2(*(P - o).T[::-1]))
        m = np.zeros((S, S), np.uint8)
        cv2.fillPoly(m, [np.round(P[giro] * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
        area = int(m.sum())
        out.append(None), come.append("stampo")
        if area < .004 * S * S:                                   # la punta scende: di fronte la narice non si vede
            continue
        largo = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(.075 * S) | 1,) * 2)) > 0
        fuori = (cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(.16 * S) | 1,) * 2)) > 0) & ~largo
        pelle, buio = float(np.median(luce[fuori])), float(np.percentile(luce[m > 0], 8))
        if buio > .55 * pelle:                                    # non c'è un'ombra vera
            out[-1], come[-1] = porta(chiudi(P, m)), "coperta"
            continue
        nero = largo & (luce < buio + .40 * (pelle - buio))
        q, quanti = nd.label(nero)
        if not quanti:
            continue
        conta = np.bincount(q[(m > 0) & nero], minlength=quanti + 1)
        nero = nd.binary_fill_holes(q == int(conta[1:].argmax()) + 1)
        a = int(nero.sum())
        if not .25 * area < a < 2.6 * area or (nero & ~nd.binary_erosion(largo, iterations=2)).sum() > .12 * a:      # si perde nell'ombra di fianco: non è l'apertura
            continue
        c = np.array(nd.center_of_mass(nero))[::-1]
        if np.linalg.norm(c - o) > .10 * S:
            continue
        # l'orlo dello stampo prende il posto, la grandezza e l'inclinazione dell'ombra, ma resta un orlo liscio: il contorno esatto di un'ombra non è l'orlo
        (c1, C1), (c0, C0) = misura(nero), misura(m)
        w, U = np.linalg.eigh((lambda A: (A + A.T) / 2)(C1 @ np.linalg.inv(C0)))
        A = U @ np.diag(1 + (np.clip(w, .70, 1.35) - 1) * .8) @ U.T
        sposta = c1 - c0
        sposta *= min(1, .06 * S / max(np.linalg.norm(sposta), 1e-9))
        d = c0 + sposta + (P - c0) @ A.T - P
        out[-1], come[-1] = porta(d), "foto"
    for a, b in ((0, 1), (1, 0)):                                   # quella che non si capisce segue l'altra
        if come[a] == "coperta" and come[b] == "stampo":
            X, Y = (s["P"][s["orlo"][q * mezzo:(q + 1) * mezzo].astype(int)].astype(float) for q in (a, b))
            i = np.linalg.norm(Y[:, None] * [-1, 1, 1] - X[None], axis=2).argmin(1)
            out[b], come[b] = out[a][i] * [-1, 1], "coperta"
    return out, come


# ------------------------------------------------------------------ sul viso del modello
def distendi(noto, peso, lati, mu, n):
    """Lo spostamento più liscio lungo la maglia che passa vicino a quelli noti: minimo di Σ peso·(d-noto)² + mu·Σ (differenze fra vicini)²."""
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    a, b = lati.T
    W = sparse.coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), (n, n)).tocsr()
    Lap = sparse.diags(np.asarray(W.sum(1)).ravel()) - W
    return spsolve((sparse.diags(peso + 1e-6) + mu * Lap).tocsc(), peso * noto)


def liscia_orlo(V, k3):
    """Attorno alle narici lo spostamento dallo stampo passa liscio da un punto al vicino: ogni aggiustamento ha tirato per conto suo, e l'orlo usciva a spigoli."""
    s = stampo()
    X, (a, b) = s["P"].astype(float) * k3, s["lati"].T
    D, n = V - X, len(V)
    k = .7 * liscio((s["cavo"] + .45) / .25)[:, None]
    vicini = (np.bincount(a, minlength=n) + np.bincount(b, minlength=n))[:, None]
    for _ in range(12):
        m = np.zeros_like(D)
        np.add.at(m, a, D[b]), np.add.at(m, b, D[a])
        D = D * (1 - k) + m / vicini * k
    return X + D


def scolpisci(X, cavo, solco):
    """Le forme che nella media di tante scansioni si spianano, in centimetri lungo la normale. [X] = il punto sullo stampo di partenza: lì il posto di ogni cosa
    è sempre lo stesso."""
    x, y, z = np.abs(X[:, 0]), X[:, 1], X[:, 2]
    fuori = liscio((-cavo - .05) / .20)
    b = lambda x0, y0, lx, ly: np.exp(-((x - x0) / lx) ** 2 - ((y - y0) / ly) ** 2)
    avanti = liscio((z - 11.6) / .8)
    h = -.050 * solco ** 1.2                                                 # la piega attorno all'ala
    h = h + avanti * (.018 * b(.46, .30, .30, .34) - .012 * b(0, .28, .16, .42))      # le due cupole della punta, e l'incavo fra loro
    h = h - avanti * .014 * b(0, 1.25, .60, .30)                             # sopra la punta la linea rientra appena
    h = h - .016 * b(.98, .52, .22, .40) * liscio((z - 11.) / .6)            # fra punta e ala
    h = h - .010 * np.exp(-((x - .60) / .20) ** 2) * np.exp(-((y + .28) / .22) ** 2) * avanti      # il triangolo morbido, sopra la narice
    return h * fuori


def parete(X, alb, P, N):
    """Quanto è spessa la pelle fra i punti [X] della narice e la superficie di fuori ([P], normali [N], albero [alb]), e da che parte sta il fuori."""
    k = alb.query(X, 5)[1]
    m = N[k].mean(1)
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
    return ((P[k].mean(1) - X) * m).sum(1), m


def dentro_la_pelle(P, N, cp, k3):
    """La narice non deve bucare la pelle: dove la parete verrebbe molto più sottile di com'è nello stampo il canale rientra, trascinando chi ha attorno."""
    from scipy.spatial import cKDTree
    pel, q = np.flatnonzero((cp["cavo"] < LONTANO) & (cp["X"][:, 1] > SOPRA)), np.flatnonzero(cp["cavo"] > .04)
    alb, p0 = cKDTree(P[pel]), cp["parete"][q]
    vuole = np.where(p0 > .20, .10 * p0, -9) * k3
    vicini = cKDTree(cp["X"][q]).query(cp["X"][q], 90)
    peso = np.exp(-(vicini[0] / .26) ** 2)
    peso /= peso.sum(1, keepdims=True)
    lascia = liscio((cp["cavo"][q] - .04) / .25)                                # all'orlo resta l'apertura che si è letta nella foto
    for _ in range(12):
        c, m = parete(P[q], alb, P[pel], N[pel])
        manca = np.clip(vuole - c, 0, .4 * k3)
        if (manca * lascia).max() < .012 * k3:
            break
        u = -m * manca[:, None]
        P[q] += np.einsum("nk,nkc->nc", peso, u[vicini[1]]) * lascia[:, None]


def posa(V, g, L, k3):
    """Il naso adattato [V] posato sul viso: vertici fitti, normali, facce, campi, quanto la quota era diversa."""
    s = stampo()
    V = V.copy()
    pelle = ~s["dentro"]
    vieta = leggi(g, g["vieta"], V)
    racc = np.maximum(s["racc"], np.where(pelle, vieta, 0))
    # la quota: quella del modello dove si vede bene, lontano dalle narici e dalle pieghe (che il motore impasta), distesa sul resto
    N = normali(V, s["tri"])
    z = leggi(g, g["z"], V)
    pul = leggi(g, g["pulito"].astype(float), V)
    peso = np.clip((N[:, 2] - .28) / .45, 0, 1) ** 2 * pul * pelle * liscio((-s["cavo"] - .20) / .25) * (1 - .8 * s["solco"] / 255.)
    # sotto al naso il motore riempie l'angolo col labbro: lì vale la forma dello stampo
    X0 = s["P"]
    peso *= 1 - .9 * liscio((-.75 - X0[:, 1]) / .25) * liscio((X0[:, 1] + 1.95) / .35) * liscio((2.1 - np.abs(X0[:, 0])) / .4)
    peso = np.maximum(peso, liscio((racc - .30) / .45) * pelle * pul * np.clip((N[:, 2] - .10) / .35, 0, 1))      # verso il bordo comanda la pelle del modello
    noto = z - V[:, 2]
    d = np.zeros(len(V))
    for _ in range(3):                                                       # chi è molto diverso dai vicini conta meno: è l'ala del motore, un po' spostata
        d = distendi(noto, peso / np.maximum(1, np.abs(noto - d) / (.05 * L)), s["lati"], 2.5, len(V))
    scarto = float((np.abs(noto) * peso).sum() / max(peso.sum(), 1e-9) / L)
    muovi = np.where(pelle, d, 0)
    muovi[s["sacca"]] = np.einsum("nk,nk->n", s["sacca_w"], d[s["sacca_i"]])
    V[:, 2] += muovi
    A, T, cp = s["fitta"], triangoli(s["F_fitta"]), s["campi"]
    P = A @ V
    e = np.maximum(cp["racc"], np.where(cp["cavo"] < .05, leggi(g, g["vieta"], P), 0))
    N = normali(P, T)
    P += N * (scolpisci(cp["X"], cp["cavo"], cp["solco"]) * k3 * (1 - liscio((e - .35) / .45)))[:, None]
    # vicino al bordo della toppa la pelle è quella del modello, e l'orlo le passa sotto
    zm = leggi(g, g["z"], P)
    w = liscio((e - .50) / .35) * (cp["cavo"] < .05)
    giu = 1 - leggi(g, g["unito"], P)                                        # verso il labbro no: lì è la pelle della bocca che passa sotto a questa
    P[:, 2] = P[:, 2] * (1 - w) + zm * w + L * np.interp(e, [.72, .90, .97, 1.10], [0, .0010, 0, -.012]) * np.where(e > .97, giu, 1) * (cp["cavo"] < .05)
    N = normali(P, T)
    dentro_la_pelle(P, N, cp, k3)
    N = normali(P, T)
    return P, N, T, dict(cp, e=e, sua=leggi(g, g["nor"], P)), scarto


# ------------------------------------------------------------------ i colori e le mappe
LARGA = 1536          # pixel della texture


def pori(G, H, W, passo):
    """Una pelle a pori: buchini sparsi, uno per quadretto di [passo] pixel ma mai in fila, ognuno con la sua misura. 0 = pelle, 1 = fondo del poro."""
    import cv2
    ny, nx = int(H / passo) + 2, int(W / passo) + 2
    out = np.zeros((H, W), np.float32)
    j, i = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    y, x = (j + G.random((ny, nx)) * .9 - .45) * passo, (i + G.random((ny, nx)) * .9 - .45) * passo
    r, f = (.17 + .15 * G.random((ny, nx))) * passo, .35 + .65 * G.random((ny, nx))
    for a, b, c, d in zip(x.ravel(), y.ravel(), r.ravel(), f.ravel()):
        cv2.circle(out, (int(a * 8), int(b * 8)), int(c * 8), float(d), -1, cv2.LINE_AA, 3)
    return sfuma(out, .13 * passo)


def nascosti(P, T, vista):
    """I punti che dalla macchina fotografica non si vedono perché il naso stesso li copre. [vista] = la direzione verso la macchina."""
    import cv2
    x = np.cross([0, 1, 0], vista)
    x /= np.linalg.norm(x)
    y = np.cross(vista, x)
    q = np.stack([P @ x, P @ y], 1)
    lo, hi = q.min(0), q.max(0)
    n = 260
    k = n / float((hi - lo).max())
    z, a = P @ vista, ((q - lo) * k)
    t = T[np.argsort(z[T].mean(1))]
    im = np.full((n + 1, n + 1), -1e9, np.float32)
    zz = z[t].mean(1)
    for c, h in zip(np.round(a[t] * 16).astype(np.int32), zz):
        cv2.fillConvexPoly(im, c, float(h), cv2.LINE_8, 4)
    im = cv2.erode(im, np.ones((3, 3), np.uint8))
    i = a.astype(int).clip(0, n)
    return z < im[i[:, 1], i[:, 0]] - 3.5 / k


def dipingi(P, N, T, at, g, L, foto, cam, qm, rgb, seme, rif=None):
    """Le tre texture della pelle nuova: colore, rilievo fine, umido. E il rapporto."""
    from PIL import Image
    from scipy import ndimage as nd
    s = stampo()
    W, H = LARGA, int(round(LARGA * s["aspetto"]))
    uv = np.c_[s["uv_fitta"][:, 0], 1 - s["uv_fitta"][:, 1]]
    attr = dict(P=P, N=N, cavo=at["cavo"], e=at["e"], solco=at["solco"], grasso=at["grasso"])
    if cam is not None:
        attr["coperto"] = nascosti(P, T, cam.v).astype(float)
    t, c_e = tavola(uv, T, attr, H, W)
    cavo, e, solco, grasso = t["cavo"], np.where(c_e, t["e"], 2.), t["solco"], np.clip(t["grasso"], 0, 1)
    j, i = np.nonzero(c_e)
    mod = np.zeros((H, W, 3))
    mod[j, i] = lineare(np.clip(leggi(g, g["col"], t["P"][j, i]), 0, 1))
    G = np.random.default_rng(seme)
    rap = {}
    cm = s["larga"] / L                                                       # centimetri per unità
    # ---- la pelle del modello, dove si vede di fronte e non è narice dipinta: è la base, e a lei si pareggia la luce della foto
    liscia = c_e & (cavo < -.30) & (t["N"][..., 2] > .35) & (e < 1)
    if liscia.sum() < 3000:
        return None, "pelle non leggibile"
    tinta = np.median(mod[liscia], 0)
    l = mod.mean(2)
    macchia = l < .45 * sfuma(np.where(liscia, l, tinta.mean()), 40)           # ombre dipinte dal motore
    base = membrana_t(mod, liscia & ~nd.binary_dilation(macchia, iterations=6))
    col, fid = base.copy(), np.zeros((H, W))
    # ---- dalla foto
    if cam is not None and rgb is not None:
        r = dalla_foto_ai_punti(foto, None, qm, t["P"][j, i], t["N"][j, i], L, rgb, W * .56, punti=[*ALI, PUNTA, BASE, 195], estremi=ALI, raggio=1.15, camera=cam)
        if r is not None:
            fot = np.zeros((H, W, 3))
            fot[j, i], fid[j, i] = r[0], r[1]
            rap["pixel_foto"] = round(float(r[2]))
            pix = s["larga"] / max(float(r[2]), 1)                              # centimetri per pixel della foto
            fid = fid * (1 - np.clip(sfuma(t["coperto"], 3) * 1.6, 0, 1))
            # vicino all'orlo della narice la foto prende il buio di dentro: lì si ripete il colore di poco prima
            orlo = float(np.clip(1.9 * pix, .045, .16))
            lf = fot.mean(2)
            chiara = np.median(lf[c_e & (cavo < -.5) & (fid > .6) & (e < .8)]) if (c_e & (cavo < -.5) & (fid > .6) & (e < .8)).any() else lf[c_e].mean()
            # il buio della narice, com'è nella foto, può cadere un po' fuori dall'orlo: quello che è attaccato al nero non è pelle
            pc = W * .56 / s["larga"]
            vicino = c_e & (cavo > -1.)
            buia = nd.binary_propagation(vicino & (lf < .28 * chiara), mask=vicino & (lf < .52 * chiara))
            buia = nd.binary_dilation(buia, iterations=max(1, int((1.2 * pix + .03) * pc)))
            fid = fid * (cavo < -orlo) * ~buia
            # la parte che la foto non vede bene la presta l'altra metà del naso (la texture è simmetrica)
            q = int(.09 * pc) | 1                                              # da una parte all'altra si passa in un paio di millimetri, sennò si vede la riga
            fid = np.minimum(fid, sfuma(nd.minimum_filter(np.where(c_e, fid, 1), q), .9 * q)) * c_e
            sp, fs = fot[:, ::-1], fid[:, ::-1] * .92
            a = np.clip(fs - fid, 0, 1) * liscio((.55 - fid) / .35)
            k = (fid / np.maximum(fid + a, 1e-6))[..., None]
            fot, fid = fot * k + sp * (1 - k), np.maximum(fid, fs)
            an = liscia & (fid > .6) & (fot.max(2) > .004) & (mod.max(2) > .004) & ~macchia & (e < .97)
            if an.sum() > 2500:
                # la luce della foto si pareggia alla parte più grande che ha una luce sola: mezzo naso può essere al sole e mezzo in ombra, e la media non è di nessuno
                y = np.log(np.maximum(sfuma(mod, 6), 2e-3)) - np.log(np.maximum(sfuma(fot, 6), 2e-3))
                med = np.median(y[an], 0)
                for _ in range(8):
                    vic = np.abs(y[an] - med).max(1) < .30
                    med = np.median(y[an][vic], 0) if vic.sum() > .1 * an.sum() else med
                if rif is not None and np.abs(rif - med).max() < .30:
                    med = (med + rif) / 2
                fot = fot * np.exp(np.clip(med, -1.6, 1.6))
                rap["scarto_foto"] = round(float(np.median(np.abs(schermo(sfuma(fot, 20)[an]) - schermo(sfuma(mod, 20)[an])).mean(1))), 3)
                if rap["scarto_foto"] <= .17:
                    ok = c_e & (fid > .45)
                    sicuro = sfuma(nd.minimum_filter(np.where(c_e, fid, 1), 9), 5)
                    a = liscio((sicuro - .40) / .35)[..., None]
                    fot = membrana_t(fot, ok) * (1 - a) + fot * a
                    # dalla foto si prende il disegno della pelle (lentiggini, rossori, macchie), non la sua luce: dove è molto diversa dal modello è un'ombra o un
                    # riflesso, e quelli li fa la forma. Il bordo di un'ombra è netto: lo sfumato lo segue (filtro guidato), sennò lascia una riga
                    d = np.log(np.maximum(fot, 2e-3)) - np.log(np.maximum(base, 2e-3))
                    guida, sg = d @ [.3, .55, .15], .012 * W
                    mg = sfuma(guida, sg)
                    var = sfuma(guida * guida, sg) - mg * mg + .10 ** 2
                    largo = np.empty_like(d)
                    for q in range(3):
                        mq = sfuma(d[..., q], sg)
                        a = (sfuma(guida * d[..., q], sg) - mg * mq) / var
                        largo[..., q] = sfuma(a, sg) * guida + sfuma(mq - a * mg, sg)
                    netto = sfuma(np.clip(sfuma(guida * guida, sg) - mg * mg, 0, None), sg)[..., None]
                    fine = np.clip(d - largo, -.30, .20) * (.04 ** 2 / (netto + .04 ** 2))
                    largo = sfuma(largo * np.exp(-(np.abs(largo).max(2) / .18) ** 2)[..., None], .012 * W)
                    k = (1 - liscio((e - .45) / .45))[..., None]
                    col = base * np.exp((fine + largo) * k)
                else:
                    rap["nota"] = "la foto non somiglia al modello: colori del modello"
    k = liscio((e - .55) / .38)[..., None] * (cavo < -.05)[..., None]
    col = col * (1 - k) + mod * k
    # ---- i baffi: sotto alla base del naso, se verso l'orlo della toppa è scuro, non è un'ombra dipinta dal motore: sono peli, e salgono fino al naso
    linea = qm[SOTTO_NASO, :2]
    if np.isfinite(linea).all():
        linea = linea[np.argsort(linea[:, 0])]
        giu = liscio((np.interp(t["P"][..., 0], linea[:, 0], linea[:, 1]) - t["P"][..., 1] + .02 * L) / (.08 * L)) * c_e * liscio((-cavo - .05) / .12)
        orlo = (giu > .5) & (e > .62) & (e < .98)
        if orlo.sum() > 300:
            k = liscio((e - .35) / .25)[..., None]
            est = membrana_t(mod, orlo) * (1 - k) + mod * k                    # il colore dell'orlo steso in su: lì vicino il modello ha le narici dipinte
            k = (giu * liscio((.80 - est.mean(2) / max(tinta.mean(), 1e-4)) / .30))[..., None]
            col = col * (1 - k) + est * k
    # ---- dentro la narice: la pelle gira nell'orlo, si fa rossa e poi scura, ma si legge ancora
    pel = np.median(col[liscia & (e < .6)], 0) if (liscia & (e < .6)).any() else tinta
    k = liscio((cavo + .10) / .16)[..., None]
    col = col * (1 - k * .12)
    k = liscio((cavo - .02) / .30)[..., None]
    luce = .035 + .965 * np.exp(-np.clip(cavo - .03, 0, None) / .27)
    muc = pel * [.82, .52, .50]
    col = (col * (1 - k) + muc * k) * np.where(cavo > 0, luce, 1)[..., None]
    col = col * (1 - .20 * solco * (cavo < 0))[..., None]                       # l'ombra della piega
    # ---- il rilievo: pori larghi su punta e ali, fini altrove; e la grana della pelle
    pc = W * .56 / s["larga"]                                                  # pixel per centimetro
    grossi, fini = pori(G, H, W, .085 * pc), pori(G, H, W, .050 * pc)
    grana = sfuma(G.random((H, W)), 1.6) - sfuma(G.random((H, W)), 4.0)
    grana = grana / max(grana.std(), 1e-9)
    X = (t["P"][..., :2] - g["cen"]) / (2 * L) + .5
    vario = .55 + .9 * rumore(G, X[..., 0], X[..., 1], 14, 14)
    pelle = liscio(-cavo / .06) * (1 - liscio((e - .40) / .45))
    h = (-.0052 * grossi * grasso ** .8 * vario - .0016 * fini * (1 - .6 * grasso) + .00042 * grana) * pelle / cm
    col = col * (1 - (.13 * grossi * grasso + .04 * fini * (1 - grasso)) * vario * pelle)[..., None]
    col = col * (1 + .05 * (rumore(G, X[..., 0], X[..., 1], 60, 60) - .5) * pelle)[..., None]
    dPu, dPv = np.gradient(t["P"], axis=1), np.gradient(t["P"], axis=0)
    lu, lv = (np.clip(np.linalg.norm(d, axis=2), .15 * L / W, 6 * L / W) for d in (dPu, dPv))
    nx, ny = -np.gradient(h, axis=1) / lu, np.gradient(h, axis=0) / lv
    q = nd.binary_erosion(c_e, iterations=3)
    nx, ny = np.clip(nx, -.8, .8) * q, np.clip(ny, -.8, .8) * q
    nz = 1 / np.sqrt(1 + nx * nx + ny * ny)
    nm = np.stack([nx * nz, ny * nz, nz], -1) * .5 + .5
    # ---- l'umido: punta e ali un po' più lucide, i pori opachi, dentro bagnato
    ru = g["ruvido"] - (.17 * grasso - .10 * grossi * grasso + .06 * (rumore(G, X[..., 0], X[..., 1], 30, 30) - .5)) * pelle + .06 * solco
    k = liscio((cavo - .10) / .30)
    ru = np.clip(ru * (1 - k) + .72 * k, .18, 1)
    # quanta luce della stanza arriva: dentro poca, sennò il fondo prende riflessi che lì non possono esserci
    ombra = (1 - .35 * solco - .15 * liscio((cavo + .15) / .15)) * (.05 + .95 * np.exp(-np.clip(cavo, 0, None) / .22))
    ind = nd.distance_transform_edt(~c_e, return_distances=False, return_indices=True)
    im = lambda a: Image.fromarray((np.clip(a, 0, 1) * 255).round().astype(np.uint8))
    rap["pelle"] = [round(float(x), 3) for x in schermo(pel)]
    return dict(colore=im(schermo(np.clip(col, 0, 1))[tuple(ind)]), rilievo=im(np.where(c_e[..., None], nm, [.5, .5, 1.])),
                umido=im(np.stack([ombra[tuple(ind)], ru[tuple(ind)], np.zeros((H, W))], -1)), uv=uv), rap


def membrana_t(a, fisso, r=6):
    """[membrana] su una texture: si fa su un'immagine più piccola, e i punti fissi restano i loro."""
    import cv2
    H, W = fisso.shape
    h, w = H // r, W // r
    p = cv2.resize(fisso.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    b = cv2.resize((a * fisso[..., None]).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) / np.maximum(p, 1e-6)[..., None]
    b = membrana(np.where((p > .5)[..., None], b, 0), p > .5)
    b = cv2.resize(b.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float64)
    k = sfuma(cv2.erode(fisso.astype(np.uint8), np.ones((5, 5), np.uint8)), 3)[..., None]
    k = np.where(fisso[..., None], np.clip(k * 1.6, 0, 1), 0)
    return b * (1 - k) + a * k


ALTI = [151, 9, 108, 337, 8, 168, 6, 193, 417, 122, 351]                         # fronte e radice del naso: una mascherina non ci arriva
SOPRA_NASO = [4, 5, 195, 45, 275, 51, 281, 1, 220, 440]


def pallore(foto, rgb):
    """Quanto il naso nella foto è più rosso del resto della pelle (logaritmo): molto meno rosso è una mascherina, un cerotto, un fiore."""
    f = foto[1][:, :2]
    r = max(1, int(np.linalg.norm(f[ALI[0]] - f[ALI[1]]) * .03))

    def rosso(k):
        i, j = f[k].astype(int)
        if not (r <= i < rgb.shape[1] - r and r <= j < rgb.shape[0] - r):
            return np.nan
        c = lineare(rgb[j - r:j + r + 1, i - r:i + r + 1].reshape(-1, 3) / 255).mean(0)
        return np.log((c[0] + .012) / (c[1] + .012))
    a, b = np.array([rosso(k) for k in SOPRA_NASO]), np.array([rosso(k) for k in ALTI])
    return float(np.nanmedian(a) - np.nanmedian(b)) if np.isfinite(a).sum() > 4 and np.isfinite(b).sum() > 4 else 0.


# ------------------------------------------------------------------ tutto insieme
def metti(g, M, w, c, R, p, foto, rgb, nome, avanti=0., seme=0, lenti=(), labbra=None):
    """Rifà il naso di un viso dentro al GLB [g]. Come bocca.metti; torna (rapporto o perché no, triangoli vecchi da togliere, contorno della zona presa).
    [labbra] = il bordo del rosso che farà la bocca."""
    if foto is not None and rgb is not None and pallore(foto, rgb) < ALTRO:
        return "coperto nella foto", None, None
    if avanti > OSTACOLO:
        return "coperto", None, None
    s = stampo()
    qm, cam, vista = p.copy(), None, 1.
    if foto is not None and np.isfinite(p[[*ALI, PUNTA], :]).all():
        cam = Camera(p, foto[1], float(np.linalg.norm(p[ALI[0], :2] - p[ALI[1], :2])))
        vista = float(cam.v[2])
        qm[:468, :2] = cam.modello(foto[1][:468, :2], p[:468, 2])
    T = bersagli(p, qm, vista)
    lm = s["lm"].astype(int)
    larga = float(np.linalg.norm(T[lm == ALI[0]][0] - T[lm == ALI[1]][0]))
    if not np.isfinite(T).all(1).mean() > .9 or not np.isfinite(larga):
        return "non si vede", None, None
    if larga < .10 * abs(p[454, 0] - p[234, 0]):
        return "troppo di lato", None, None
    L = larga
    zm = float(np.nanmedian(p[[*ALI, BASE], 2]))
    tri = tri_attorno(c, T[np.isfinite(T).all(1)], .45 * L, zm, L)
    gr = griglia(M, w, tri, L, p, qm, lenti, labbra)
    if gr is None:
        return "superficie mancante", None, None
    V, pose, resto, k3 = adatta(T, gr, L)
    if resto > STRANO:
        return f"forma troppo diversa ({resto:.2f})", None, None
    letto, come = [None, None], ["stampo", "stampo"]
    if cam is not None and rgb is not None and vista > .86:
        letto, come = narici(V, foto, rgb, cam, L)
        n = len(s["orlo"]) // 2
        for lato, d in enumerate(letto):
            if d is None:
                continue
            o = s["orlo"][lato * n:(lato + 1) * n].astype(int)
            X0 = s["P"].astype(float)
            q = np.flatnonzero((np.linalg.norm(X0[:, None] - X0[o][None], axis=2).min(1) < .75) & ~s["dentro"])
            d2 = ((X0[q][:, None] - X0[o][None]) ** 2).sum(2)
            pw = np.exp(-(d2 - d2.min(1, keepdims=True)) / (2 * .10 ** 2))
            muovi = np.zeros((len(X0), 2))
            muovi[q] = (pw @ d) / pw.sum(1, keepdims=True) * np.exp(-d2.min(1) / (2 * .24 ** 2))[:, None]
            V[:, :2] += muovi
            V[s["sacca"], :2] += np.einsum("nk,nkc->nc", s["sacca_w"], muovi[s["sacca_i"]])
    P, N, T3, at, quota = posa(liscia_orlo(V, k3), gr, L, k3)
    rif = pelle_a_confronto(M, w, tri_attorno(c, p[[50, 280, 101, 330, 4], :2], .2 * L, zm, L), p, foto, rgb) if foto is not None and rgb is not None and np.isfinite(p[[50, 280, 101, 330, 4], :2]).all() else None
    tex, rap = dipingi(P, N, T3, at, gr, L, foto, cam, qm, rgb, seme, rif)
    if tex is None:
        return rap, None, None
    # ---- la pelle nuova
    e = at["e"]
    tieni = ((e[T3] < FINE) | (at["cavo"][T3] > 0)).all(1) | (e[T3].min(1) < FINE)          # chi è a cavallo resta: la bocca conta di trovarla fin lì
    us, ii = np.unique(T3[tieni], return_inverse=True)
    bene = (np.linalg.norm(at["sua"], axis=1) > .5) & (((N @ R) * at["sua"]).sum(1) > .2)
    k = (liscio((e - .55) / .30) * (at["cavo"] < 0) * bene)[:, None]
    NN = (N @ R) * (1 - k) + at["sua"] * k                       # vicino al bordo la luce la prende come la pelle di prima
    NN = NN / np.maximum(np.linalg.norm(NN, axis=1, keepdims=True), 1e-9)
    mat = g.materiale("Naso", ruvido=1.0, tex=g.texture(tex["colore"], 95), doubleSided=True, normalTexture=dict(g.texture(tex["rilievo"], 95), scale=1.0))
    um = g.texture(tex["umido"], 92)
    g.j["materials"][mat]["pbrMetallicRoughness"]["metallicRoughnessTexture"] = um
    g.j["materials"][mat]["occlusionTexture"] = um
    g.aggiungi(f"Naso{nome}", (P @ R)[us], ii.reshape(-1, 3), mat, tex["uv"][us], nor=NN[us])
    # ---- la pelle vecchia che sta sotto quella nuova
    zona = copre(P, T3, e, at["cavo"], gr)
    ce = c[tri].mean(1)
    ee, zz = leggi(gr, zona, ce), leggi(gr, gr["z"], ce)
    fuori = leggi(gr, zona, c[tri].reshape(-1, 3)).reshape(-1, 3).max(1)
    nel = (np.abs(ce[:, :2] - gr["cen"]) < .87 * L).all(1)
    puo = (ce[:, 2] - zz > -.75 * L) & (ce[:, 2] > zm - .28 * L) & nel
    q = (ee < .88) & (fuori < .94) & puo
    return dict(rap, larga=round(L, 4), resto=round(resto, 4), quota=round(quota, 4), narici=come, pose=pose), tri[q], dict(bordo(zona, gr), quota=quote(P, T3, e, at["cavo"], gr), taglio=(lambda X: leggi(gr, zona, X), tri[puo], .03 * L), pavimento=float(P[at["cavo"] > .15, 1].min()))


def copre(P, T, e, cavo, g):
    """Quanto si è lontani dal naso ([e]) su ogni punto della griglia, visto di fronte; 2 dove la toppa non arriva."""
    import cv2
    t = T[(cavo[T] < 0).all(1)]
    t = t[np.argsort(-e[t].mean(1))]                              # per ultimi i più interni
    im = np.full((g["n"], g["n"]), 2., np.float32)
    for a, x in zip(np.round((P[t][:, :, :2] - g["lo"]) / g["passo"] * 16).astype(np.int32), e[t].mean(1)):
        cv2.fillConvexPoly(im, a, float(x), cv2.LINE_8, 4)
    from scipy import ndimage as nd
    buchi = nd.binary_fill_holes(im < 1) & (im >= 1)              # le narici viste di fronte
    im[buchi] = 0
    return im.astype(np.float64)


def quote(P, T, e, cavo, g):
    """La quota della pelle nuova sulla griglia, prima che passi sotto a quella vecchia; nan dove non c'è."""
    import cv2
    t = T[(cavo[T] < 0).all(1) & (e[T] < .97).all(1)]
    z = P[t][:, :, 2].mean(1)
    i = np.argsort(z)
    im = np.full((g["n"], g["n"]), np.nan, np.float32)
    for a, x in zip(np.round((P[t[i]][:, :, :2] - g["lo"]) / g["passo"] * 16).astype(np.int32), z[i]):
        cv2.fillConvexPoly(im, a, float(x), cv2.LINE_8, 4)
    return im.astype(np.float64)


def bordo(zona, g):
    """I punti dove finisce la toppa, visti di fronte."""
    from scipy import ndimage as nd
    m = zona < FINE
    j, i = np.nonzero(m & ~nd.binary_erosion(m))
    return dict(punti=g["lo"] + np.c_[i, j] * g["passo"], dentro=m, lo=g["lo"], passo=g["passo"], n=g["n"])
