"""La fisionomia e i punti del viso: prima di rifare occhi, naso e bocca, la forma del viso torna quella della foto.

I motori azzeccano i colori ma non le proporzioni: viso troppo largo, mento corto, naso di un altro, profilo piatto. Da davanti si nota poco, di lato molto.

  1. il modello si guarda dallo stesso punto da cui è stata scattata la foto, e i punti del viso si confrontano lì: in due viste uguali MediaPipe sbaglia allo
     stesso modo, e quello che resta è la differenza vera;
  2. dai 468 punti della foto si ricava la forma intera del viso, profondità compresa. La regola (viso.bin) è imparata su migliaia di teste di scansioni vere,
     disegnate e rilette da MediaPipe: vale anche per quello che di fronte non si vede (quanto sporge il naso, quanto rientrano gli occhi);
  3. la pelle del modello si sposta in modo liscio: prima di lato, perché ogni punto cada dov'è nella foto, poi in profondità, verso quella forma. Rughe, barba e
     asimmetrie restano. Capelli, occhiali, mani e fiori davanti al viso non contano;
  4. si riguarda: se i punti non sono più vicini di prima, il viso resta com'era.

Si spostano solo i vertici: triangoli, texture e chiusura del modello non cambiano, quindi va bene anche per la stampa. Alla fine i punti anatomici (glabella, nasion,
zygion, gonion, menton…) e le proporzioni restano scritti nel GLB: li mostra il visore. Le proporzioni sono misure, non regole di bellezza: vale la foto.
Sul telefono lo stesso lavoro lo fa FaceShape.kt: chi cambia una misura qui la cambia anche là. Misure in larghezze di viso [W], da zygion a zygion.
"""
from __future__ import annotations

import copy
import json
import struct
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np

FILE = Path(__file__).resolve().parent / "viso.bin"
VERSIONE = 1
SEGNO = "foto3d_viso"                          # extras della scena: punti e misure di ogni viso
# i punti anatomici e i punti di MediaPipe: (destro, sinistro), o uno solo sulla linea di mezzo
PUNTI = {"glabella": (9,), "nasion": (168,), "pronasale": (4,), "subnasale": (2,), "labiale superius": (0,), "stomion": (13,), "labiale inferius": (17,),
         "pogonion": (199,), "menton": (152,), "endocanthion": (133, 362), "exocanthion": (33, 263), "alare": (129, 358), "cheilion": (61, 291),
         "zygion": (234, 454), "gonion": (172, 397), "frontotemporale": (103, 332), "sopracciglio": (105, 334)}
DENTRO_BOCCA = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 191, 80, 81, 82, 13, 312, 311, 310, 415]      # aperta o chiusa la decide bocca.py
MASSIMO = .10                                  # di più un punto non si sposta
LONTANO = .25                                  # più lontano di così non è lo stesso punto
AVANTI, DIETRO = .055, .20                     # la superficie che sta tanto davanti alla forma sono capelli o altro; tanto dietro, un buco
STRANA = .028                                  # quanto i punti possono scostarsi dalla forma: oltre è un cartone, e la profondità non si tocca
LARGHE, PESI_L, RUMORE_L = (.40, .14), (.6, .4), .03          # la spinta di lato: macchie larghe e strette, quanto contano, quanto i punti ballano
FONDE, PESI_F, RUMORE_F = (.16, .075), (.5, .5), .05          # quella in profondità
STIRA_L, STIRA_F = 1.6, 2.5                    # in profondità la spinta si spegne più piano, sennò la pelle si piega su sé stessa


@lru_cache(1)
def stampo():
    """viso.bin: la forma media coi suoi modi di cambiare, e la regola che dai punti di MediaPipe porta a quei modi."""
    d = FILE.read_bytes()
    n = struct.unpack_from("<i", d, 4)[0]
    s = json.loads(d[8:8 + n])
    corpo, o = zlib.decompress(d[8 + n:]), 0
    for nome, tipo, forma in s.pop("tabelle"):
        q = int(np.prod(forma))
        s[nome] = np.frombuffer(corpo, tipo, q, o).reshape(forma)
        o += q * np.dtype(tipo).itemsize
    s["modi_d"] = s["modi"].astype(np.float64) * s["scala_modi"]
    s["regola_d"] = s["regola"].astype(np.float64) * s["scala_regola"].astype(np.float64)
    s["media"] = s["media"].astype(np.float64)
    s["larga"] = float(np.linalg.norm(s["media"][454] - s["media"][234]))
    return s


def sovrapponi(a, b):
    """Scala, rotazione e spostamento che portano [a] su [b], ai minimi quadrati."""
    ma, mb = a.mean(0), b.mean(0)
    A, B = a - ma, b - mb
    U, s, Vt = np.linalg.svd(B.T @ A)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    k = float((s * np.diag(D)).sum() / (A ** 2).sum())
    return k, R, mb - k * R @ ma


def interi(p):
    """I 468 punti di un viso nella testa raddrizzata, coi mancanti messi dove li vuole un viso medio: sul bordo spesso non si vedono."""
    s, p = stampo(), p[:468]
    k = s["fermi"].astype(int)
    k = k[np.isfinite(p[k]).all(1)]
    if len(k) < 60:
        return p
    q, R, t = sovrapponi(s["media"][k], p[k])
    return np.where(np.isfinite(p).all(1)[:, None], p, q * s["media"][:468] @ R.T + t)


def forma(f):
    """Dai punti della foto ([f], in pixel) la forma del viso in centimetri: 468 punti, poi quelli sparsi sulla pelle."""
    s = stampo()
    a = f[:468] * [1., -1., -1.]
    k, R, t = sovrapponi(a, s["riferimento"].astype(np.float64))
    q = (k * a @ R.T + t - s["riferimento"]).ravel()
    x, y = R[0, 2], R[1, 2]                      # da che parte era la macchina, visto dalla testa
    c = (np.r_[q, 5 * x, 5 * y, 10 * x * x, 10 * y * y, 10 * x * y] - s["centro_regola"]) @ s["regola_d"]
    return s["media"] + np.tensordot(c, s["modi_d"], 1)


# ------------------------------------------------------------------ da dove è stata scattata la foto
def ruota(r):
    a = float(np.linalg.norm(r))
    if a < 1e-12:
        return np.eye(3)
    x, y, z = r / a
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


class Macchina:
    """La macchina fotografica rispetto a un viso: gira, ingrandisce e avvicina, ma non deforma. [X] = punti in 3D, [f] = gli stessi nella foto (pixel).
    [vicina] = larghezza del viso / distanza, se si sa già."""

    def __init__(self, X, f, vicina=None, parti=(0., 0., 0.)):
        k = np.isfinite(X).all(1)
        X, f = X[k], f[k, :2] * [1, -1]
        self.c, self.m = np.median(X, 0), np.median(f, 0)
        self.W = float(np.ptp(X[:, 0]))
        self.s = float(np.ptp(f, axis=0).max() / np.ptp(X[:, :2], axis=0).max())
        y, Y = (f - self.m) / self.s, X - self.c
        att, freno = (.16, 2.5) if vicina is None else (vicina, 50.)
        p, passo = np.r_[np.asarray(parti, float), 1., 0., 0., att], np.array([1e-5, 1e-5, 1e-5, 1e-5, 1e-5 * self.W, 1e-5 * self.W, 1e-5])

        def scarti(p):
            return np.r_[((self._mira(Y, p) - y) / self.W).ravel(), (p[6] - att) * freno / 40]
        costo, mu = np.inf, 1e-4
        for _ in range(40):                      # minimi quadrati, coi punti lontani che contano meno
            r = scarti(p)
            w = 1 / np.sqrt(1 + np.r_[np.repeat((r[:-1].reshape(-1, 2) ** 2).sum(1), 2), 0] / .012 ** 2)
            J = np.stack([(scarti(p + np.eye(7)[i] * passo[i]) - r) / passo[i] for i in range(7)], 1)
            A, b = (J * w[:, None]).T @ J, (J * w[:, None]).T @ r
            d = np.linalg.solve(A + mu * np.diag(np.diag(A)) + 1e-12 * np.eye(7), -b)
            nuovo = float((np.sqrt(1 + (scarti(p + d)[:-1].reshape(-1, 2) ** 2).sum(1) / .012 ** 2) - 1).sum())
            if nuovo <= costo:
                fermo = costo - nuovo < 1e-7 * max(nuovo, 1e-9)
                p, costo, mu = p + d, nuovo, max(mu / 5, 1e-7)
                if fermo:
                    break
            else:
                mu *= 10
                if mu > 1e4:
                    break
        self.p, self.R = p, ruota(p[:3])
        self.resto = float(np.linalg.norm(self._mira(Y, p) - y, axis=1).mean() / self.W)
        self.pixel = self.s * p[3]               # pixel per unità

    def _mira(self, Y, p):
        w = Y @ ruota(p[:3]).T
        return w[:, :2] * (p[3] / (1 - w[:, 2] * p[6] / self.W))[:, None] + p[4:6]

    def vista(self, X):
        """(x, y come nella foto, quanto si è verso la macchina)"""
        w = (X - self.c) @ self.R.T
        return np.c_[w[:, :2] * self.lente(w[:, 2])[:, None] + self.p[4:6], w[:, 2]]

    def lente(self, z):
        return self.p[3] / (1 - z * self.p[6] / self.W)

    def torna(self, q):
        return np.c_[(q[:, :2] - self.p[4:6]) / self.lente(q[:, 2])[:, None], q[:, 2]] @ self.R + self.c

    def foto(self, f):
        return (f[:, :2] * [1, -1] - self.m) / self.s


def come_nella_foto(M, w, cam, f, det, S=900):
    """Il modello visto da dove stava la macchina: (i 468 punti ritrovati lì, l'immagine, i punti in pixel) o None."""
    from occhi import nel_modello
    m = copy.copy(M)
    m.v = cam.vista(w)
    y = cam.foto(f[:468])
    im, z, o, k = m.vista(np.eye(3), (y.min(0) + y.max(0)) / 2, 1.7 * float(np.ptp(y, axis=0).max()), S, 1_800_000)
    g = det(im)
    if not g:
        return None
    p = min(g, key=lambda p: np.hypot(*(p[:, :2].mean(0) - S / 2)))
    return nel_modello(p, z, o, k)[:468], im, p


# ------------------------------------------------------------------ la spinta
def spinta(C, D, peso, larghe, quanto, rumore, stira):
    """Lo spostamento liscio che nei punti [C] vale circa [D] e lontano si spegne. [peso] = quanto ci si fida di ogni punto; [stira] = quanto è più lungo in z."""
    k = peso > .03
    C, D, peso = C[k] / [1, 1, stira], D[k], peso[k]
    if len(C) < 20:
        return None

    def vicini(a):
        d2 = np.maximum((a ** 2).sum(1)[:, None] + (C ** 2).sum(1)[None] - 2 * a @ C.T, 0)
        return sum(q * np.exp(-d2 / (2 * l * l)) for l, q in zip(larghe, quanto))
    A = np.linalg.solve(vicini(C) + np.diag(rumore / peso), D)
    lo, hi = C.min(0) - 3.2 * max(larghe), C.max(0) + 3.2 * max(larghe)

    def muovi(X):
        X = X / [1, 1, stira]
        out, q = np.zeros_like(X), np.flatnonzero(((X > lo) & (X < hi)).all(1))
        for i in np.array_split(q, max(1, len(q) // 20000)):
            out[i] = vicini(X[i]) @ A
        return out
    return muovi


def piano(x, y, z, w):
    """Il piano che passa per (x, y, z), senza farsi tirare da chi è lontano."""
    A, q = np.c_[np.ones(len(x)), x, y], w.copy()
    for _ in range(12):
        co = np.linalg.solve((A * q[:, None]).T @ A + 1e-9 * np.eye(3), (A * q[:, None]).T @ z)
        r = np.abs(z - A @ co)
        q = w / np.maximum(1, r / (1.5 * np.median(r[w > .1]) + 1e-9)) ** 2
    return co


def frena(d, massimo=MASSIMO):
    n = np.linalg.norm(d, axis=1, keepdims=True)
    return d * np.minimum(1, massimo / np.maximum(n, 1e-12))


def sembra_pelle(c, sicuri):
    """1 dove il colore è quello della pelle ([sicuri] = i punti che lo sono di certo), 0 dove è barba, capelli, una montatura."""
    from occhi import lineare, liscio
    l = np.log(lineare(np.clip(c, 0, 1)) + .02)
    luce, tinta = l.mean(1), l[:, 0] - l[:, 1]
    return (1 - liscio((np.abs(luce - np.median(luce[sicuri])) - .55) / .5)) * (1 - liscio((np.abs(tinta - np.median(tinta[sicuri])) - .30) / .3))


def spostato(M, v):
    """Il modello coi vertici in [v]: le normali girano quanto è girata la superficie, così il rilievo che portavano resta."""
    from occhi import normali
    m = copy.copy(M)
    m.v = v
    mossi = (np.abs(v - M.v) > 1e-9).any(1)
    f = M.f[mossi[M.f].any(1)]
    n = M.n + np.where(mossi[:, None], normali(v, f) - normali(M.v, f), 0)
    m.n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return m


def rovesciati(prima, dopo, f):
    """Quanta pelle si è girata su sé stessa."""
    a, b = (np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]) for v in (prima, dopo))
    return float(np.linalg.norm(a, axis=1)[(a * b).sum(1) < 0].sum() / max(np.linalg.norm(a, axis=1).sum(), 1e-20))


def correggi(M, R, p, f, det, avanti=None):
    """Porta il viso [p] del modello (468 punti nella testa raddrizzata di [R]) alla fisionomia di quello della foto [f] (punti in pixel). [avanti] = quanto
    sporge quello che copre occhi, bocca e naso. Torna (modello nuovo o None, rapporto o perché no, dove finisce un punto del modello)."""
    from occhi import OSTACOLO, davanti
    from scipy import ndimage as nd
    s, avanti = stampo(), avanti or {}
    fermi, f = s["fermi"].astype(int), f[:468]
    w, X = M.v @ R.T, p[:468].copy()
    if np.isfinite(X[fermi]).all(1).mean() < .8 or not np.isfinite(X[[234, 454]]).all():
        return None, "non si vede abbastanza", None
    W = float(np.linalg.norm(X[454] - X[234]))
    S = forma(f)
    cs = Macchina(S[fermi], f[fermi])
    cam = Macchina(X[fermi], f[fermi], cs.p[6])
    for _ in range(2):                           # la seconda volta il punto di vista è già quasi giusto
        v = come_nella_foto(M, w, cam, f, det)
        if v is None or np.isfinite(v[0][fermi]).all(1).mean() < .8:
            return None, "dal lato della foto il modello non mostra un viso", None
        X = cam.torna(v[0])
        cam = Macchina(X[fermi], f[fermi], cs.p[6], cam.p[:3])
    q, y = cam.vista(X), cam.foto(f)
    scarto = lambda q: float(np.nanmean(np.linalg.norm(y - q[:, :2], axis=1)[fermi]) / W)
    # la forma ricavata dalla foto, messa davanti alla stessa macchina
    Y = cs.vista(S)
    Y = np.c_[(Y[:, :2] * cs.s + cs.m - cam.m) / cam.s, Y[:, 2] * cs.pixel / cam.pixel]
    rap = dict(prima=scarto(q), forma=cs.resto, gradi=[round(float(x), 1) for x in np.degrees(cam.p[:3])])
    if rap["prima"] > .12:
        return None, f"i punti non tornano ({rap['prima']:.2f})", None
    persona = cs.resto < STRANA
    meta = np.c_[.5 * y + .5 * Y[:468, :2] if persona else y, Y[:468, 2]]
    occhio = {"destro": (33, 133), "sinistro": (263, 362)}
    nascosti = [(Y[list(k), :2].mean(0), 1.15 * float(np.linalg.norm(Y[k[0], :2] - Y[k[1], :2]))) for l, k in occhio.items() if avanti.get(l, 0) > OSTACOLO]
    bocca, naso = (float(np.linalg.norm(Y[a, :2] - Y[b, :2])) for a, b in ((61, 291), (129, 358)))
    tappati = [(Y[13, :2], 1.1 * bocca)] * (avanti.get("bocca", 0) > .22) + [(Y[2, :2], 1.2 * naso)] * (avanti.get("naso", 0) > .26)
    fuori = lambda P, dove: np.prod([np.linalg.norm(P[:, :2] - c, axis=1) > r for c, r in dove], 0) if dove else np.ones(len(P))
    # ---- di lato: ogni punto dov'è nella foto (e un po' dove lo vuole la forma, che non balla)
    d = np.nan_to_num(meta[:, :2] - q[:, :2]) / W
    peso = np.isfinite(q).all(1) * np.where(np.isin(np.arange(468), DENTRO_BOCCA), .05, 1.) * (np.linalg.norm(d, axis=1) < LONTANO) * (.15 + .85 * fuori(meta, tappati))
    q0, X0 = np.nan_to_num(q), np.nan_to_num(X)
    d = np.c_[frena(d) / cam.lente(q0[:, 2])[:, None], np.zeros(468)] @ cam.R
    lato = spinta(X0 / W, d, peso, LARGHE, PESI_L, RUMORE_L, STIRA_L)
    if lato is None:
        return None, "non si vede abbastanza", None
    passi = [lambda P: P + lato(P / W) * W]
    w1 = passi[0](w)
    # ---- in profondità: verso la forma, tolta la pendenza (la testa guarda dove guardava)
    if persona:
        c, m = Y[468:], copy.copy(M)
        m.v = cam.vista(w1)
        n, lo = 360, c[:, :2].min(0) - .05 * W
        passo = float((np.ptp(c[:, :2], axis=0).max() + .1 * W) / (n - 1))
        t = m.v[M.f]
        t = np.flatnonzero((t[..., 0].max(1) > lo[0]) & (t[..., 0].min(1) < lo[0] + n * passo) & (t[..., 1].max(1) > lo[1]) & (t[..., 1].min(1) < lo[1] + n * passo) &
                           (t[..., 2].max(1) > np.nanmedian(q[:, 2]) - .6 * W))
        z, qt, pe = davanti(m, m.v, t, lo, passo, n)
        z = nd.percentile_filter(np.where(np.isfinite(z), z, -1e6), 80, 5)               # un guscio bucherellato si legge dalla pelle, non dai fori
        i, j = ((c[:, :2] - lo) / passo).round().astype(int).clip(0, n - 1).T
        zc, visto = z[j, i], z[j, i] > -1e5
        interno, scuri = s["interno"] / 255., s["scuri"] / 255.
        peso = visto * interno * np.clip(((s["normali"] @ cs.R.T)[:, 2] - .15) / .35, 0, 1) * fuori(c, nascosti + tappati)
        ok = visto & (qt[j, i] >= 0)
        pelle = np.ones(len(c))
        if (ok & (interno > .6) & (scuri < .1)).sum() > 40:
            col = np.zeros((len(c), 3))
            col[ok] = M.colore(qt[j, i][ok], pe[j, i][ok])
            pelle = np.where(ok, np.maximum(sembra_pelle(col, ok & (interno > .6) & (scuri < .1)), scuri), 0)
        peso = peso * (.12 + .88 * pelle)
        if (peso > .3).sum() > 60:
            d = np.where(visto, c[:, 2] - zc, 0) / W
            co = piano(c[:, 0] / W, c[:, 1] / W, d, peso)
            d = d - np.c_[np.ones(len(c)), c[:, :2] / W] @ co
            rap["fondo"] = float((np.abs(d) * peso).sum() / peso.sum())
            peso = peso * (d > -np.where(pelle > .5, .13, AVANTI)) * (d < DIETRO)
            d = frena(d[:, None])[:, 0] * W
            C = cam.torna(np.c_[c[:, :2], zc])
            D = cam.torna(np.c_[c[:, :2], zc + d]) - C
            fondo = spinta(C @ cam.R.T / W, D @ cam.R.T / W, peso, FONDE, PESI_F, RUMORE_F, STIRA_F)
            if fondo is not None:
                passi.append(lambda P: P + fondo(P @ cam.R.T / W) @ cam.R * W)
    # ---- com'è venuto: si riguarda dallo stesso punto, e si tiene se i punti sono al loro posto e la pelle non si è piegata
    tri = M.f[(np.abs(w[M.f] - np.nanmedian(X, 0)).max(2) < 1.1 * W).all(1)]
    while passi:
        w2 = w
        for g in passi:
            w2 = g(w2)
        v, giri = come_nella_foto(M, w2, cam, f, det), rovesciati(w[:, :], w2, tri)
        dopo = scarto(v[0]) if v is not None and np.isfinite(v[0][fermi]).all(1).mean() > .8 else 9.
        if dopo < max(1.1 * rap["prima"], .006) and giri < .01:
            break
        passi.pop()
    if not passi:
        return None, "non migliora", None
    passi = list(passi)

    def porta(P):
        P = P @ R.T
        for g in passi:
            P = g(P)
        return P @ R
    X2 = cam.torna(v[0])
    rap.update(dopo=dopo, profondita=len(passi) > 1, misure=confronta(X, X2, cam.torna(meta)))      # X, non X0: un punto che non si vede non è zero, e la mascella usciva «più larga del 99%»
    return spostato(M, w2 @ R), rap, porta


# ------------------------------------------------------------------ le misure
def _lungo(P, a, b):
    return float(np.linalg.norm(P[a] - P[b]))


def _z(P, *k):
    """Quanto i punti [k] stanno davanti alla retta glabella-subnasale, di profilo: così non conta se la testa guarda un po' in su o in giù."""
    y, z = P[2, 1] - P[9, 1], P[2, 2] - P[9, 2]
    return float(np.mean([(P[i, 1] - P[9, 1]) * z - (P[i, 2] - P[9, 2]) * y for i in k]) / np.hypot(y, z))


# nome: (come si misura, [che cosa è cresciuto, che cosa è calato], di quanto deve cambiare perché si noti)
MISURE = {
    "viso": (lambda P, a, z: z / a, ["viso più largo", "viso più stretto"], .025),
    "terzo inferiore": (lambda P, a, z: (P[2, 1] - P[152, 1]) / a, ["mento più lungo", "mento più corto"], .03),
    "mascella": (lambda P, a, z: _lungo(P, 172, 397) / z, ["mascella più larga", "mascella più stretta"], .025),
    "fronte": (lambda P, a, z: _lungo(P, 103, 332) / z, ["fronte più larga", "fronte più stretta"], .03),
    "distanza degli occhi": (lambda P, a, z: _lungo(P, 133, 362) / z, ["occhi più distanti", "occhi più vicini"], .03),
    "larghezza degli occhi": (lambda P, a, z: (_lungo(P, 33, 133) + _lungo(P, 263, 362)) / 2 / z, ["occhi più grandi", "occhi più piccoli"], .04),
    "lunghezza del naso": (lambda P, a, z: (P[168, 1] - P[2, 1]) / a, ["naso più lungo", "naso più corto"], .03),
    "larghezza del naso": (lambda P, a, z: _lungo(P, 129, 358) / z, ["naso più largo", "naso più stretto"], .04),
    "sporgenza del naso": (lambda P, a, z: (_z(P, 4) - _z(P, 129, 358)) / z, ["naso più sporgente", "naso meno sporgente"], .08),
    "bocca": (lambda P, a, z: _lungo(P, 61, 291) / z, ["bocca più larga", "bocca più stretta"], .04),
    "orbite": (lambda P, a, z: (_z(P, 105, 334) - _z(P, 159, 145, 386, 374)) / z, ["occhi più incassati", "occhi meno incassati"], None),
    "mento": (lambda P, a, z: _z(P, 199) / z, ["mento più avanti", "mento più indietro"], None),
}


def misura(P):
    """Le proporzioni di un viso raddrizzato: altezze sul tratto glabella-menton, larghezze e sporgenze sulla distanza fra gli zygion."""
    a, z = float(P[9, 1] - P[152, 1]), _lungo(P, 234, 454)
    if not (np.isfinite([a, z]).all() and a > 0 and z > 0):
        return {}
    return {k: round(x, 4) for k, (g, _, _) in MISURE.items() if np.isfinite(x := float(g(P, a, z)))}


def confronta(prima, dopo, foto):
    """{misura: [prima, dopo, nella foto]}"""
    a, b, c = misura(prima), misura(dopo), misura(foto)
    return {k: [a[k], b[k], c[k]] for k in MISURE if k in a and k in b and k in c}


def parole(m, quante=4):
    """Che cosa è cambiato, a parole, dal cambiamento più grosso."""
    out = []
    for k, (a, b, _) in m.items():
        _, nomi, soglia = MISURE[k]
        d = b - a if soglia is None else b / a - 1 if a > 0 else 0
        s = .02 if soglia is None else soglia
        if abs(d) >= s:
            out.append((abs(d) / s, nomi[d < 0] + ("" if soglia is None else f" del {abs(d) * 100:.0f}%")))
    return [x for _, x in sorted(out, reverse=True)[:quante]]


def scheda(P, R):
    """Quello che resta scritto nel GLB per un viso: i punti anatomici (nel posto del modello) e le sue misure. [P] = punti nella testa raddrizzata."""
    punti = {}
    for nome, k in PUNTI.items():
        for i, lato in zip(k, ("",) if len(k) == 1 else (" destro", " sinistro")):
            if np.isfinite(P[i]).all():
                punti[nome + lato] = [round(float(x), 6) for x in P[i] @ R]
    return dict(punti=punti, misure=misura(P))
