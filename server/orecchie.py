"""Le orecchie vere sul modello a colori (GLB): i motori ne fanno una gobba con le pieghe dipinte, qui diventano padiglioni con elice, antelice, conca, trago e lobo.

  1. la testa si guarda di fianco: dove dovrebbe stare l'orecchio lo dicono i punti del viso, dov'è davvero lo dice la gobba che c'è sul modello. Posto, altezza,
     larghezza, inclinazione e sporgenza sono i suoi, uno per lato: destro e sinistro non si specchiano mai;
  2. la forma è quella media di scansioni vere (orecchio.bin): le pieghe del soggetto dal modello non si leggono, quindi quelle sono inventate, e il rapporto lo dice;
  3. si posa sulla testa seguendone la pelle, la vecchia si toglie, e i colori sono quelli dell'orecchio che c'era.

Coperto da capelli, cuffie o cappello resta com'era. Sul telefono lo stesso lavoro lo fa RealEar.kt: chi cambia una misura qui la cambia anche là. Misure in centimetri
di un viso medio; di fianco x = verso la nuca, y = in alto, z = quanto sporge.
"""
from __future__ import annotations

import json
import struct
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np

from bocca import leggi
from occhi import davanti, lineare, liscio, membrana, normali

FILE = Path(__file__).resolve().parent / "orecchio.bin"
MEZZO, PASSO = 5.6, .07          # quanto è grande la griglia di fianco (metà), e il suo passo
SOMIGLIA = .55                   # quanto la gobba del modello deve somigliare a un orecchio perché sia lei a dire posto e misura
STRETTO = 1.6                    # la toppa sulla pelle è più stretta di quella dello stampo: attorno ci sono capelli, e un cappello si tocca il meno possibile
DAVANTI = 1.6                    # la testa di fianco non arriva qui: più in fuori è un pompon, una mano, una cartellina
CERTO = .78                      # oltre, la forma è proprio quella di un orecchio, anche se il colore è strano
PELLE = .50                      # quanta parte dell'orecchio deve avere il colore della pelle: sotto è coperto


@lru_cache(1)
def stampo():
    d = FILE.read_bytes()
    n = struct.unpack_from("<i", d, 4)[0]
    s = json.loads(d[8:8 + n])
    corpo, o = zlib.decompress(d[8 + n:]), 0
    for nome, tipo, forma in s.pop("tabelle"):
        q = int(np.prod(forma))
        s[nome] = np.frombuffer(corpo, tipo, q, o).reshape(forma)
        o += q * np.dtype(tipo).itemsize
    s["cen"] = np.array([s["dietro"], s["alto"]])
    s["P"] = s["P"].astype(float) * s["scala"] - [*s["cen"], 0]
    s["T"], s["ao"] = s["T"].astype(int), s["ao"] / 255.
    s["giro"] = np.array(s["giro"]) - s["cen"]
    s["e"] = lontano(s, s["P"])
    # quanto è alto, visto di fianco: serve a riconoscere la gobba del modello
    q = np.arange(-4.2, 4.21, .3)
    X = np.stack(np.meshgrid(q, q), -1).reshape(-1, 2)
    X = X[lontano(s, X) < .75]
    from scipy.spatial import cKDTree
    v = cKDTree(s["P"][:, :2]).query_ball_point(X, .2)
    s["sagoma"] = np.c_[X, [max((s["P"][i, 2].max() if len(i) else 0), 0) for i in v]]
    return s


def lontano(s, X):
    """Quanto si è lontani dall'orecchio visto di fianco: 0 dentro al suo contorno, 1 dove finisce il raccordo."""
    a = s["giro"]
    b = np.roll(a, -1, 0)
    d, fuori = np.full(len(X), np.inf), np.zeros(len(X), bool)
    verso = np.sign(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]))
    for p, q in zip(a, b):                       # il contorno è convesso
        u, w = q - p, X[:, :2] - p
        t = np.clip(w @ u / max(u @ u, 1e-12), 0, 1)
        d = np.minimum(d, np.linalg.norm(w - t[:, None] * u, axis=1))
        fuori |= verso * (u[0] * w[:, 1] - u[1] * w[:, 0]) < 0
    return np.where(fuori, d, 0) / s["racc"]


class Posto:
    """Dove sta l'orecchio, di fianco: centro, scala (nuca, alto), inclinazione."""

    def __init__(self, c=(0., 0.), sx=1., sy=1., a=0.):
        self.c, self.sx, self.sy, self.a = np.array(c, float), sx, sy, a
        self.R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

    def va(self, X):
        return (X[:, :2] * [self.sx, self.sy]) @ self.R.T + self.c

    def torna(self, Y):
        return (Y[:, :2] - self.c) @ self.R / [self.sx, self.sy]


def cerca(s, g, gobba, a0, prima=None):
    """La gobba del modello che somiglia di più allo stampo: (posto, somiglianza). [prima] = dove si era trovata al giro di prima."""
    S = s["sagoma"]
    h = S[:, 2] - S[:, 2].mean()
    h = h / np.linalg.norm(h)

    def voto(c, sx, sy, a):
        z = leggi(g, gobba, Posto(c, sx, sy, a).va(S))
        z = z - z.mean()
        n = np.linalg.norm(z)
        return float(z @ h / n) if n > .10 * np.sqrt(len(z)) else 0.

    def costo(q):
        return voto(q[:2], q[2], q[3], q[4]) - .030 * (q[0] ** 2 + q[1] ** 2) - .35 * (np.log(q[2]) ** 2 + np.log(q[3]) ** 2) - .5 * np.log(q[2] / q[3]) ** 2 - .35 * (q[4] - a0) ** 2
    prove = [(x, y, k, k, a0 + a) for x in np.arange(-2, 2.1, .5) for y in np.arange(-1.5, 1.6, .5) for k in (.82, 1., 1.2) for a in (-.2, 0., .2)]
    meglio = max(prove + ([(*prima.c, prima.sx, prima.sy, prima.a)] if prima else []), key=costo)
    q, v, passi = np.array(meglio, float), costo(meglio), np.array([.3, .3, .1, .1, .12])
    while passi[0] > .02:
        mosso = False
        for i in range(5):
            for d in (-1, 1):
                r = q.copy()
                r[i] += d * passi[i]
                if .65 < r[2] < 1.5 and .65 < r[3] < 1.5 and (x := costo(r)) > v + 1e-6:
                    q, v, mosso = r, x, True
        if not mosso:
            passi = passi / 2
    return Posto(q[:2], q[2], q[3], q[4]), voto(q[:2], q[2], q[3], q[4])


def tutte(g, M, w, R, p, nome, capello=None):
    """Rifà le due orecchie: {lato: quello che torna [metti]}. Se una non si trova dove dicono i punti del viso, la si cerca dove sta l'altra: più avanti o più indietro
    uguale (il viso è profondo male) o al contrario (la testa è raddrizzata un po' storta)."""
    out = {lato: metti(g, M, w, R, p, lato, nome, capello) for lato in ("destro", "sinistro")}
    for lato, altro in (("destro", "sinistro"), ("sinistro", "destro")):
        r = out[altro]
        if out[lato][1] is None and r[1] is not None and r[0]["somiglia"] > CERTO and abs(r[0]["avanti"]) > .8:
            for verso in (1, -1):
                x = metti(g, M, w, R, p, lato, nome, capello, verso * r[0]["avanti"])
                if x[1] is not None:
                    out[lato] = x
                    break
    return out


def metti(g, M, w, R, p, lato, nome, capello=None, aiuto=0.):
    """Rifà l'orecchio di un [lato] dentro al GLB [g]. [w] = i vertici nella testa raddrizzata di [R], [p] = i punti del viso lì; [capello](punti) = quanto sono capelli;
    [aiuto] = quanto più verso la nuca va cercato, in centimetri. Torna (rapporto o perché no, triangoli vecchi da togliere, contorno per il taglio, zona presa) come naso.metti."""
    import fisionomia as fis
    s, f, p = stampo(), fis.stampo(), fis.interi(p)
    fermi = f["fermi"].astype(int)
    fermi = fermi[np.isfinite(p[fermi]).all(1)]
    if len(fermi) < 200:
        return "il viso non si vede abbastanza", None, None, None
    k, A, t = fis.sovrapponi(f["media"][fermi], p[fermi])                    # k = unità del modello per centimetro
    segno = -1. if lato == "destro" else 1.
    Q = np.array([[0, 0, -1.], [0, 1, 0], [segno, 0, 0]])                    # di fianco: nuca, alto, fuori (il destro è specchiato)
    E = Q @ (k * A @ np.array([segno * s["fuori"], s["alto"], -s["dietro"]]) + t)
    E = E + np.array([aiuto * k, 0, 0])
    su = Q @ A[:, 1]
    a0 = float(np.arctan2(-su[0], su[1]))
    w2 = (w @ Q.T - E) / k                                                   # centimetri, dal centro dove l'orecchio dovrebbe stare
    c = w2[M.f]
    tri = np.flatnonzero((np.abs(c[..., :2]).min(1) < MEZZO).all(1) & (c[..., 2].max(1) > -3.5) & (c[..., 2].min(1) < 6))
    if len(tri) < 30:
        return "superficie mancante", None, None, None
    n = int(2 * MEZZO / PASSO) + 1
    lo = np.array([-MEZZO, -MEZZO])
    gr = dict(lo=lo, passo=PASSO, n=n)
    z, qt, pe = davanti(M, w2, tri, lo, PASSO, n)
    visto = (qt >= 0) & (z > -3.5) & (z < 6)
    if visto.mean() < .45:
        return "superficie mancante", None, None, None
    z = np.where(visto, z, 0)
    col, nor = np.zeros((n, n, 3)), np.zeros((n, n, 3))
    col[visto] = lineare(np.clip(M.colore(qt[visto], pe[visto]), 0, 1))
    nor[visto] = np.einsum("nk,nkc->nc", pe[visto], M.n[M.f[qt[visto]]])
    X, Y = np.meshgrid(lo[0] + PASSO * np.arange(n), lo[1] + PASSO * np.arange(n))
    XY = np.c_[X.ravel(), Y.ravel()]
    # ---- che cos'è pelle: il colore delle guance
    guance = np.array([50, 280, 101, 330, 36, 266, 205, 425])
    guance = guance[np.isfinite(p[guance]).all(1)]
    from scipy.spatial import cKDTree
    q = np.unique(np.concatenate(cKDTree(w).query_ball_point(p[guance], .55 * k)).astype(int)) if len(guance) else []
    if len(q) < 3:
        return "il viso non si vede abbastanza", None, None, None
    tinta = lineare(np.clip(M.colori_vertici()[q], 0, 1))
    lg, lc = np.log(np.median(tinta, 0) + .02), np.log(col + .02)
    d, du = lc.mean(2) - lg.mean(), (lc[..., 0] - lc[..., 1]) - (lg[0] - lg[1])
    pelle = (1 - liscio((np.abs(d) - .95) / .6)) * (1 - liscio((np.where(du > 0, du / 2.4, -du) - .38) / .3)) * visto      # un orecchio è spesso più rosso e più scuro
    if capello is not None:
        P3 = (np.c_[XY, z.ravel()] * k + E) @ np.linalg.inv(Q).T
        pelle = pelle * (1 - liscio((capello(P3).reshape(n, n) - .45) / .3))
    # ---- la gobba sopra alla testa, e dove sta
    from bocca import sfuma
    colorita = liscio(sfuma(pelle, 2) / .5)
    posto, quanto = Posto(a=a0), 0.
    zona = lontano(s, posto.torna(XY)).reshape(n, n)
    for giro in range(3):
        noto = visto & (z < DAVANTI) & (zona > (1.0 if giro == 0 else .55))
        testa = membrana(np.where(noto, z, 0), noto)
        gobba = np.where(visto & (z - testa < 2.9), np.clip(z - testa, -.3, 3.), 0)
        nuovo, v = cerca(s, gr, gobba * colorita, a0, quanto and posto)                              # un pompon o i capelli lì accanto non sono orecchio
        if v < CERTO:                                                             # ma un orecchio in ombra può non sembrare pelle
            altro, v2 = cerca(s, gr, gobba, a0, quanto and posto)
            nuovo, v = (altro, v2) if v2 > max(v, CERTO) else (nuovo, v)
        if v > SOMIGLIA:
            posto, quanto = nuovo, v
        zona = lontano(s, posto.torna(XY)).reshape(n, n)
    if not quanto:
        return "non si riconosce", None, None, None                                # niente orecchie inventate: potrebbero finire accanto a quella vera
    dentro = zona <= 0
    if not visto[dentro].any() or float(pelle[dentro].mean()) < (PELLE if quanto < CERTO else .20):
        return f"coperto ({float(pelle[dentro].mean()):.2f}, somiglia {quanto:.2f})", None, None, None
    noto = visto & (z < DAVANTI) & (zona > .55) & (gobba < 1.0)
    testa = membrana(np.where(noto, z, 0), noto)
    gobba = np.where(visto, z - testa, 0)
    # l'orecchio di prima, dove sborda da quello nuovo: lì la toppa si allarga fino a coprirlo tutto
    from scipy import ndimage as nd
    vecchio = visto & (gobba > .28) & (gobba < 3.2) & (pelle > .3) & (zona < .75)
    q, _ = nd.label(vecchio | dentro)
    vecchio &= np.isin(q, np.unique(q[dentro]))
    vecchio = nd.binary_dilation(vecchio, iterations=3)
    visto = visto & (gobba < .9) & ~vecchio | dentro & visto & (gobba < 3.2)      # quello che gli sta davanti non è suo
    gobba = np.where(visto, gobba, 0)
    stretta = zona * (STRETTO + (.95 - STRETTO) * np.clip(sfuma((vecchio & ~dentro).astype(float), 3) * 2, 0, 1))
    S = s["sagoma"]
    hs, hm = S[:, 2], leggi(gr, gobba, posto.va(S))
    alto = hs > .6
    sporge = float(np.clip(np.percentile(hm[alto], 75) / np.percentile(hs[alto], 75), .65, 1.45))
    # ---- la forma, posata
    P, T, ao = s["P"], s["T"], s["ao"]
    xy = posto.va(P)
    e = leggi(gr, stretta, xy)
    e[s["e"] <= 0] = 0
    zz = leggi(gr, np.where(visto & ~dentro, z, testa), xy)
    k1 = liscio((e - .30) / .45)
    misura = (posto.sx + posto.sy) / 2
    tetto = np.where(dentro | vecchio, min(3.2, 1.75 * sporge * misura + .6), .9)      # più in fuori dell'orecchio nuovo c'è altro
    alt = leggi(gr, testa, xy) + P[:, 2] * sporge * misura
    V = np.c_[xy, alt * (1 - k1) + zz * k1 + np.interp(e, [.72, .90, .97, 1.10], [0, .004, 0, -.05])]
    # ---- i colori: quelli dell'orecchio che c'era, senza le pieghe dipinte; le pieghe ora sono vere, e in fondo la pelle è più rossa e in ombra
    buona = dentro & (pelle > .5)
    media = np.median(col[buona], 0)
    largo = membrana(np.where(buona[..., None], col, 0), buona)
    largo = np.exp(sfuma(np.log(largo + 1e-3), 9))
    c0 = np.clip(leggi(gr, largo, xy), 0, 1)
    c0 = (.5 * c0 + .5 * media) * [1.03, .97, .96]
    luce = .30 + .70 * np.clip(ao / .85, 0, 1)
    C = c0 * np.stack([luce ** .70, luce ** 1.05, luce ** 1.10], 1)
    attorno = visto & (zona > .04) & (gobba < .45)                            # la pelle e i capelli attorno restano loro, fin contro l'orecchio
    k2 = liscio(e / .25)[:, None]
    C = np.clip(C * (1 - k2) + leggi(gr, membrana(np.where(attorno[..., None], col, 0), attorno), xy) * k2, 0, 1)
    B = np.linalg.inv(Q)
    giu = lambda V: ((V * k + E) @ B.T) @ R                                   # di nuovo nel posto del modello
    T = T[(e[T].min(1) < 1.06)]
    T = T if segno > 0 else T[:, ::-1]
    VM = giu(V)
    N, sua = normali(VM, T), leggi(gr, nor, xy)
    bene = (np.linalg.norm(sua, axis=1) > .5) & ((N * sua).sum(1) > .2)
    kn = (liscio((e - .55) / .35) * bene)[:, None]
    N = N * (1 - kn) + sua * kn
    N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    us, ii = np.unique(T, return_inverse=True)
    ruvido = float(np.clip(M.ruvido(qt[buona], pe[buona]), .45, .9))
    g.aggiungi(f"Orecchio {lato}{nome}", VM[us], ii.reshape(-1, 3), g.materiale("Orecchio", ruvido=ruvido, doubleSided=True), ombra=C[us], nor=N[us])
    # ---- la pelle vecchia che sta sotto
    def di(X):
        Y = (X @ Q.T - E) / k
        return np.where((np.abs(Y[:, :2]) < MEZZO).all(1), leggi(gr, stretta, Y), 9.)
    c = c[tri]
    fondo = leggi(gr, testa, c.mean(1))
    puo = (c[..., 2].mean(1) > fondo - 1.1) & (np.abs(c[..., :2]).max(1) < MEZZO + 1).all(1)
    ev = leggi(gr, stretta, c.reshape(-1, 3)).reshape(-1, 3)
    puo &= c[..., 2].max(1) - fondo < leggi(gr, tetto, c.mean(1))
    q = puo & (ev.max(1) < .93)
    cm = lambda x: round(float(x), 1)
    rap = dict(somiglia=round(quanto, 2), avanti=round(float(posto.c[0]) + aiuto, 2), alto=cm(5.6 * posto.sy), largo=cm(3.1 * posto.sx), sporge=cm(1.75 * sporge * misura), gradi=cm(np.degrees(posto.a)),
               pieghe="di un orecchio medio")
    return rap, tri[q], (di, tri[puo], .06 * k), di
