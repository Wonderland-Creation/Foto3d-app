"""La bocca vera sul modello a colori (GLB): il motore la dipinge su una superficie impastata, qui si rifà con la forma di una bocca vera.

  1. la forma è quella media di scansioni vere (bocca.bin: labbra, interno, denti uno per uno, gengive, lingua) con le pose che può prendere: si cerca la
     combinazione che mette bordo del rosso e rima dove sono nella foto, e quel che resta si aggiusta punto per punto;
  2. si posa sul viso del modello seguendone la pelle, così il bordo della toppa non si vede; la pelle vecchia lì sotto si toglie;
  3. si scolpiscono le forme che nella media si perdono: orlo del labbro, arco di Cupido, tubercolo, i due cuscinetti di sotto, le colonne del filtro;
  4. i colori vengono dalla foto, portati alla luce del modello; solchi, umido e pori stanno nelle mappe, più fitti dove servono e mai uguali;
  5. se la bocca è aperta ci sono denti, gengive, lingua e fondo, pezzi separati.

Gira insieme agli occhi (occhi.py), che gli passa i visi già trovati. Sul telefono lo stesso lavoro lo fa RealMouth.kt: chi cambia una misura qui la cambia anche là. L'STL non cambia. Una bocca coperta resta com'era.
Misure in larghezze di bocca [W]: una bocca vera è larga 5 cm.
"""
from __future__ import annotations

import json
import struct
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np

from occhi import dentro_a, liscio, lineare, membrana, normali, schermo

FILE = Path(__file__).resolve().parent / "bocca.bin"
# punti di MediaPipe, dall'angolo destro del viso (a sinistra di chi guarda) al sinistro
BORDO = {1: [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291], -1: [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291]}
RIMA = {1: [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308], -1: [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]}
TUTTI = sorted({x for t in (BORDO, RIMA) for l in t.values() for x in l})
NASO, MENTO = 2, 152
CHIUSA = .030         # apertura / larghezza: sotto, le labbra si toccano
OSTACOLO = .16        # quanto può stare più avanti del viso quello che c'è al posto della bocca: oltre è una mano, un fiore, una mascherina
GONFIA = .40          # lo stesso, se nella foto le labbra si vedono bene: è il motore che l'ha fatta gonfia
ALTRO, NUDA = -.13, .15      # quanto le labbra sono più rosse della pelle nella foto (rossore): sotto c'è altro al posto della bocca, sopra si vedono di sicuro
VERSIONE = 2


# ------------------------------------------------------------------ la forma
@lru_cache(1)
def stampo():
    """bocca.bin, e le tabelle per renderla quattro volte più fitta (suddivisione di Catmull-Clark: tutto lineare, una matrice)."""
    from scipy import sparse
    d = FILE.read_bytes()
    n = struct.unpack_from("<i", d, 4)[0]
    s = json.loads(d[8:8 + n])
    corpo, o = zlib.decompress(d[8 + n:]), 0
    for nome, tipo, forma in s.pop("tabelle"):
        q = int(np.prod(forma))
        s[nome] = np.frombuffer(corpo, tipo, q, o).reshape(forma)
        o += q * np.dtype(tipo).itemsize
    s["forme_d"] = np.cumsum(s["forme"], axis=1, dtype=np.int16).astype(np.float32) * s["scala"]
    s["sopra"] = np.linalg.norm(s["forme_d"][s["pose"].index("jawOpen")], axis=1) < .05      # quello che non scende con la mandibola
    s["nomi"] = s["pose"] + json.loads(d[8:8 + n])["forme"]
    a, b = s["gruppi"]["viso"]
    F, T = s["F"][a:b].astype(int), s["T"][a:b].astype(int)
    A = sparse.identity(len(s["P"]), format="csr")
    # le uv si interpolano sui lati: la texture non ha cuciture qui dentro, quindi un solo punto uv per vertice
    uv = np.zeros((len(s["P"]), 2))
    uv[F[F >= 0]] = s["uv"][T[F >= 0]]
    for _ in range(2):
        S, F = suddividi(F, A.shape[0])
        A, uv = S @ A, _lineare(S, uv)
    lo, hi = uv[np.unique(F)].min(0), uv[np.unique(F)].max(0)
    s["fitta"], s["F_fitta"], s["uv_fitta"], s["aspetto"] = A.tocsr(), F, (uv - lo) / (hi - lo), float((hi - lo)[1] / (hi - lo)[0])
    # denti, gengive e lingua: una volta sola, per le curve
    for nome in ("denti", "gengive", "lingua"):
        S, Q = suddividi(s["F"][slice(*s["gruppi"][nome])].astype(int), len(s["P"]))
        for _ in range(2 if nome == "lingua" else 0):                            # le papille hanno bisogno di punti
            S2, Q = suddividi(Q, S.shape[0])
            S = S2 @ S
        s[nome] = (S, Q)
    s["dente"] = s["parte"][np.asarray(s["denti"][0].argmax(1)).ravel()].astype(int).clip(1, 28)
    return s


def _lineare(S, a):
    return S @ a


def suddividi(F, n):
    """Un passo di Catmull-Clark: (matrice dai punti vecchi ai nuovi, quadrilateri nuovi). -1 = triangolo."""
    from scipy import sparse
    tre = F[:, 3] < 0
    m = np.where(tre, 3, 4)
    f = np.repeat(np.arange(len(F)), m)
    k = np.concatenate([np.arange(x) for x in m])
    v = F[f, k]
    w = F[f, (k + 1) % m[f]]
    prima = F[f, (k - 1) % m[f]]
    lato, dove, quante = np.unique(np.sort(np.c_[v, w], 1), axis=0, return_inverse=True, return_counts=True)
    dove = dove.ravel()
    dietro = {(int(a), int(b)): i for i, (a, b) in enumerate(lato)}
    dietro = np.array([dietro[min(a, b), max(a, b)] for a, b in zip(prima.tolist(), v.tolist())])
    nf, ne = len(F), len(lato)
    fac = sparse.csr_matrix((1 / m[f], (f, v)), (nf, n))
    mezzo = sparse.csr_matrix((np.full(2 * ne, .5), (np.repeat(np.arange(ne), 2), lato.ravel())), (ne, n))
    ef = sparse.csr_matrix((np.ones(len(dove)), (dove, f)), (ne, nf))
    orlo = quante == 1
    E = sparse.diags(np.where(orlo, 1., .5)) @ mezzo + sparse.diags(np.where(orlo, 0., .25)) @ ef @ fac
    # vertici: (media delle facce + 2 media dei lati + (g-3) sé) / g; sul bordo 1/8 6/8 1/8; quelli che nessuna faccia usa restano
    g = np.bincount(v, minlength=n).astype(float)
    ve = sparse.csr_matrix((np.ones(2 * ne), (lato.ravel(), np.repeat(np.arange(ne), 2))), (n, ne))
    vf = sparse.csr_matrix((np.ones(len(v)), (v, f)), (n, nf))
    b = np.zeros(n, bool)
    b[lato[orlo].ravel()] = True
    d = np.where(g > 0, 1 / np.maximum(g, 1), 0)
    gl = np.asarray(ve.sum(1)).ravel()
    dl = np.where(gl > 0, 1 / np.maximum(gl, 1), 0)
    dentro = (~b) & (g > 0)
    V = sparse.diags(dentro * d * d) @ vf @ fac + sparse.diags(dentro * 2 * d * dl) @ ve @ mezzo + sparse.diags(np.where(dentro, (g - 3) * d, 0))
    vo = sparse.csr_matrix((np.ones(2 * int(orlo.sum())), (lato[orlo].ravel(), np.repeat(np.flatnonzero(orlo), 2))), (n, ne))
    V = V + sparse.diags(np.where(b, .25, 0)) @ vo @ mezzo + sparse.diags(np.where(b, .5, np.where(g > 0, 0, 1)))
    Q = np.c_[v, n + dove, n + ne + f, n + dietro]
    return sparse.vstack([V, E, fac]).tocsr(), Q


def triangoli(F):
    q = F[F[:, 3] >= 0]
    return np.r_[q[:, [0, 1, 2]], q[:, [0, 2, 3]], F[F[:, 3] < 0][:, :3]]


def curva(p, f):
    """Una linea liscia per gli 11 punti [p] (il sesto è il centro), letta alle frazioni [f]: 0 un angolo, ½ il centro, 1 l'altro angolo."""
    from scipy.interpolate import splev, splprep
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if t[-1] <= 0:
        return np.repeat(p[:1], len(f), 0)
    tck = splprep(p.T, u=t / t[-1], s=len(p) * (.004 * t[-1]) ** 2, k=3)[0]
    u = np.linspace(0, 1, 401)
    c = np.array(splev(u, tck)).T
    a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    m = int(np.argmin(np.linalg.norm(c - p[5], axis=1)))
    g = np.where(np.arange(401) <= m, .5 * a / max(a[m], 1e-12), .5 + .5 * (a - a[m]) / max(a[-1] - a[m], 1e-12))
    return np.stack([np.interp(f, g, c[:, k]) for k in (0, 1)], 1)


def traccia(p):
    """Dai punti di MediaPipe [p] (x, y nella testa raddrizzata) alle 148 maniglie dello stampo: bordo del rosso e rima. Torna anche larghezza e apertura."""
    s = stampo()
    W = float(np.linalg.norm(p[BORDO[1][0], :2] - p[BORDO[1][-1], :2]))
    q = {(c, l): p[t[l], :2].copy() for c, t in (("b", BORDO), ("r", RIMA)) for l in (1, -1)}
    luce = np.linalg.norm(q["r", 1][3:8] - q["r", -1][3:8], axis=1) * np.sign((q["r", 1] - q["r", -1])[3:8, 1])
    ap = float(np.max(luce) / W)
    if ap < CHIUSA:                     # si toccano: una linea sola
        m = (q["r", 1] + q["r", -1]) / 2
        q["r", 1], q["r", -1], ap = m, m.copy(), 0.
    su = s["alto_c"] >= 0
    out = []
    for c, f in (("b", s["bordo_f"]), ("r", s["rima_f"])):
        a, b = curva(q[c, 1], f), curva(q[c, -1], f)
        out.append(np.where(su[:, None], a, b))
    return np.concatenate(out), W, ap


def adatta(man, p, W, ap, stretti=False):
    """La bocca dello stampo nella posa della foto: punti di tutto (labbra, interno, denti) nella testa raddrizzata, con la z sua, e pesi delle pose.
    [stretti] = nella foto i denti riempiono l'apertura: la mandibola è chiusa e a muoversi sono le labbra."""
    from scipy.optimize import lsq_linear
    s = stampo()
    X0, D = s["P"].astype(float), s["forme_d"]
    n, G, k = 74, s["anelli"].astype(int), np.arange(74)

    def maniglie(V):
        out = []
        for r in (s["bordo_r"], s["rima_r"]):
            a = np.floor(r).astype(int)
            w = (r - a)[:, None]
            out.append(V[..., G[a, k], :] * (1 - w) + V[..., G[np.minimum(a + 1, 13), k], :] * w)
        return np.concatenate(out, -2)
    H0, HD = maniglie(X0), maniglie(D)
    np_ = len(s["pose"])
    nf = len(D)
    # in centimetri: a·T + u = H0 + Σ c·HD. La scala la dicono bocca e distanza fra gli occhi insieme
    cm = s["larga"] / W
    T = man * cm
    c0 = T[:n].mean(0)
    peso = np.r_[np.full(n, 1.0), np.full(n, 1.3)]
    righe, noto = [], []
    for c in (0, 1):
        A = np.zeros((2 * n, nf + 3))
        A[:, :nf] = HD[:, :, c].T
        A[:, nf] = -(T[:, c] - c0[c])
        A[:, nf + 1 + c] = -1
        righe.append(A * peso[:, None]), noto.append(-H0[:, c] * peso)
    largo = np.linalg.norm(np.subtract(*s["occhi"]))
    if np.isfinite(p[[33, 263], :2]).all():
        a = float(np.clip(largo / (np.linalg.norm(p[33, :2] - p[263, :2]) * cm), .6, 1.5))      # nei cartoni gli occhi non fanno testo
        r = np.zeros((1, nf + 3))
        r[0, nf] = 4.0
        righe.append(r), noto.append(np.array([4.0 * a]))
    if np.isfinite(p[NASO, :2]).all():                                   # la base del naso dice quanto è alto il labbro di sopra
        r = np.zeros((1, nf + 3))
        r[0, :nf], r[0, nf], r[0, nf + 2] = D[:, s["naso"], 1], -(p[NASO, 1] * cm - c0[1]), -1
        righe.append(r * 1.5), noto.append(np.array([-X0[s["naso"], 1] * 1.5]))
    freno = np.r_[np.full(np_, .55), np.full(nf - np_, .28), 0, 0, 0]
    # le pose che muovono la mandibola di lato o in avanti non si leggono da davanti
    for i, x in enumerate(s["pose"]):
        if x in ("jawForward", "jawLeft", "jawRight", "mouthClose"):
            freno[i] = 4
        if x == "jawOpen" and stretti:
            freno[i] = 12
    righe.append(np.diag(freno)), noto.append(np.zeros(nf + 3))
    lo = np.r_[np.zeros(np_), np.full(nf - np_, -2.2), .5, -99, -99]
    hi = np.r_[np.full(np_, 1.1), np.full(nf - np_, 2.2), 1.9, 99, 99]
    c = lsq_linear(np.concatenate(righe), np.concatenate(noto), (lo, hi)).x
    V = X0 + np.tensordot(c[:nf], D, 1)
    a, u = c[nf], c[nf + 1:]
    k3 = 1 / (a * cm)
    V = np.c_[(V[:, :2] - u) * k3 + c0 / cm, V[:, 2] * k3]
    # quel che resta: ogni punto del bordo e della rima va dove dice la foto, e si porta dietro la pelle
    H = maniglie(V)
    resto = man - H[:, :2]
    w = s["man_w"].astype(float) / 65535
    V[:, :2] += np.einsum("nk,nkc->nc", w, resto[s["man_i"]])
    return V, k3, {x: round(float(y), 2) for x, y in zip(s["nomi"], c[:nf]) if y > .12 and x in s["pose"]}, float(np.abs(resto).mean() / W)


# ------------------------------------------------------------------ il contorno vero, letto nella foto
def segui(voti, liscia):
    """La strada migliore attraverso [voti] (punti × spostamenti): in ogni punto uno spostamento, vicini quelli dei vicini (programmazione dinamica)."""
    n, m = voti.shape
    k = np.arange(m)
    costo = liscia * (k[:, None] - k[None]) ** 2
    s, da = voti[0].copy(), []
    for i in range(1, n):
        t = s[None] - costo
        j = t.argmax(1)
        da.append(j)
        s = t[k, j] + voti[i]
    o = [int(s.argmax())]
    for j in da[::-1]:
        o.append(int(j[o[-1]]))
    return np.array(o[::-1])


def affina(foto, rgb):
    """MediaPipe sbaglia il contorno delle labbra di qualche centesimo di bocca. Qui si appoggia a quello che si vede: il bordo del rosso dove il colore cambia
    di più, la rima dov'è più scuro (bocca chiusa) o dove finisce il labbro (aperta). Dove non si vede niente restano i suoi punti."""
    import cv2

    from occhi import raddrizza
    q, f = foto[0].copy(), foto[1].copy()
    Wp = float(np.linalg.norm(f[61, :2] - f[291, :2]))
    if Wp < 45:
        return foto, 0.
    lato, S = 1.9 * Wp, 640
    cen = f[TUTTI, :2].mean(0)
    k = S / lato
    A = np.float32([[k, 0, S / 2 - cen[0] * k], [0, k, S / 2 - cen[1] * k]])
    im = cv2.warpAffine(rgb, A, (S, S), flags=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    W = Wp * k
    # quanto è rosso, senza la luce: il rapporto fra rosso e verde è lo stesso al sole e all'ombra, più alto sulle labbra che su pelle, peli e denti
    c = lineare(cv2.GaussianBlur(im, (0, 0), max(1.2, .010 * W)).astype(np.float64) / 255)
    rosso = np.log((c[..., 0] + .012) / (c[..., 1] + .012)).astype(np.float32)
    p = f[:, :2] * k + (S / 2 - cen * k)
    mezzo = p[TUTTI].mean(0)
    aperta = np.linalg.norm(p[RIMA[1][3:8]] - p[RIMA[-1][3:8]], axis=1).max() / W >= CHIUSA
    sposta = np.arange(-14, 15) * .0050 * W                            # quanto si può spostare: ±7% della bocca
    u = np.linspace(0, 1, 61)
    vista = raddrizza(np.stack([f[:, 0], -f[:, 1], -f[:, 2]], 1)) @ np.array([0, 0, 1.])
    quanto = float(np.clip((vista[2] - .5) / .3, 0, 1))                 # di profilo il contorno lontano è quello della guancia
    if quanto <= 0:
        return foto, 0.
    tot = []

    def salto(c, n, quanti):
        """Quanto è più rosso appena dentro che appena fuori, per ogni punto e ogni spostamento."""
        a = np.arange(1, quanti + 1) * .008 * W
        P = (c[:, None, None] + n[:, None, None] * (sposta[None, :, None, None] + np.r_[-a[::-1], a][None, None, :, None])).reshape(len(u), -1, 2).astype(np.float32)
        v = cv2.remap(rosso, P[..., 0], P[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(len(u), 29, 2 * quanti)
        return v[:, :, :quanti].mean(2) - v[:, :, quanti:].mean(2)

    def curva_e_normale(t):
        c = curva(p[t], u)
        d = np.gradient(c, axis=0)
        n = np.stack([d[:, 1], -d[:, 0]], 1) / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        n *= np.sign(((c - mezzo) * n).sum(1).mean())
        return c, n                                                      # la normale guarda fuori

    def applica(t, c, n, voti, liscia):
        passi = np.arange(29) - 14
        voti = voti - .008 * passi ** 2
        voti -= .06 * np.clip(1 - np.minimum(np.arange(61), 60 - np.arange(61)) / 8, 0, 1)[:, None] * passi ** 2      # agli angoli si va piano
        o = segui(voti, liscia)
        from scipy.ndimage import gaussian_filter1d
        d = gaussian_filter1d(sposta[o], 1.6, mode="nearest") * quanto
        i = [int(np.argmin(np.linalg.norm(c - p[x], axis=1))) for x in t]
        tot.append(np.abs(d).mean() / W)
        return {x: d[j] * n[j] for x, j in zip(t[1:-1], i[1:-1])}
    muovi = {}
    for l, t in BORDO.items():
        c, n = curva_e_normale(t)
        v = salto(c, n, 6)
        muovi.update(applica(t, c, n, v / max(np.percentile(v, 92), .05) * 3, .30))
    if aperta:
        for l, t in RIMA.items():
            c, n = curva_e_normale(t)                                    # verso fuori c'è il labbro
            v = -salto(c, n, 4)
            muovi.update(applica(t, c, n, v / max(np.percentile(v, 92), .05) * 3, .45))
    else:
        t = RIMA[1]
        m = {a: (p[a] + p[b]) / 2 for a, b in zip(RIMA[1], RIMA[-1])}
        vecchi = p[t].copy()
        p[t] = [m[a] for a in t]
        c = curva(p[t], u)
        d = np.gradient(c, axis=0)
        n = np.stack([-d[:, 1], d[:, 0]], 1) / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        l = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), max(1., .006 * W))
        P = (c[:, None] + n[:, None] * sposta[None, :, None]).astype(np.float32)
        v = cv2.remap(l, P[..., 0], P[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        v = v - np.median(v, 1, keepdims=True)
        mu = applica(t, c, n, -v / max(-np.percentile(v, 4), 4) * 3, .30)
        p[t] = vecchi
        for a, b in zip(RIMA[1], RIMA[-1]):
            muovi[a] = m[a] + mu.get(a, 0) - p[a]
            muovi[b] = m[a] + mu.get(a, 0) - p[b]
    # il bordo resta sempre fuori dalla rima, anche vicino agli angoli dove le due linee si confondono
    for l in (1, -1):
        for a, b in zip(BORDO[l][1:-1], RIMA[l][1:-1]):
            prima, na = p[a] - p[b], p[a] + muovi.get(a, 0)
            nb = p[b] + muovi.get(b, 0)
            g = float(np.linalg.norm(prima))
            if g > 1e-6 and (na - nb) @ prima / g < .45 * g:
                muovi[a] = nb + prima * .45 - p[a]
    R = raddrizza(np.stack([f[:, 0], -f[:, 1], -f[:, 2]], 1))
    for x, d in muovi.items():
        d = np.asarray(d) / k
        f[x, :2] += d
        q[x] += np.array([d[0], -d[1], 0]) @ R.T
    return (q, f), float(np.mean(tot))


# ------------------------------------------------------------------ sul viso del modello
def sul_modello(p, foto):
    """I punti della foto portati sul modello: (punti x y z nella testa raddrizzata, similitudine). La bocca del motore è sbavata, quindi il posto lo
    dicono tutti i punti attorno; la forma è quella della foto. Senza foto valgono i punti trovati sul modello."""
    from teste import simile
    if foto is None:
        return p.copy(), None
    q = foto[0]
    cen, W = q[TUTTI].mean(0), np.linalg.norm(q[61, :2] - q[291, :2])
    k = np.zeros(len(q), bool)
    k[:468] = np.linalg.norm(q[:468, :2] - cen[:2], axis=1) < 1.5 * W
    k &= np.isfinite(p[:, :2]).all(1)
    if k.sum() < 40:
        return p.copy(), None
    s, R, t = simile(q[k][:, :2], p[k][:, :2], 4)
    if not .2 < abs(R[0, 0]) <= 1.001:
        return p.copy(), None
    out = np.c_[s * q[:, :2] @ R.T + t, s * q[:, 2]]
    out[:, 2] += np.nanmedian(p[k, 2] - out[k, 2])
    return out, (s, R, t)


def campana(x, c, l):
    return np.exp(-((x - c) / l) ** 2)


def scolpisci(V, N, lab, alto, giro, W, naso, cen, filtro=True):
    """Le forme che nella media di tante scansioni si spianano, dalla tavola dei piani: quanto spostare ogni punto lungo la sua normale."""
    su, giu = np.clip(alto, 0, 1), np.clip(-alto, 0, 1)
    fuori = np.clip(-lab, 0, None)
    lato = np.clip(np.minimum(giro, 1 - giro) / .10, 0, 1)                      # agli angoli si spegne tutto
    pieno = lambda a, b: liscio((lab - a) / .22) * liscio((b - lab) / .22)
    h = (.0058 * su + .0016 * giu) * campana(fuori, .012, .024) * lato * np.where(lab > 0, np.exp(-(lab / .10) ** 2), 1)      # l'orlo chiaro attorno al rosso
    h += su * pieno(.25, 1.05) * (.0150 * campana(giro, .5, .055) - .0050 * (campana(giro, .385, .05) + campana(giro, .615, .05)))   # il tubercolo
    h += giu * pieno(.05, 1.0) * (.0140 * (campana(giro, .365, .085) + campana(giro, .635, .085)) - .0060 * campana(giro, .5, .030))  # i due cuscinetti
    # il filtro: un solco fra due colonne, dai picchi dell'arco di Cupido alla base del naso
    if naso is not None and filtro:
        t = np.clip((V[:, 1] - cen[1]) / max(naso[1] - cen[1], 1e-9), 0, 1)
        x = (V[:, 0] - (cen[0] + (naso[0] - cen[0]) * t)) / W
        col = .098 - .030 * t
        q = su * (lab < 0) * liscio(fuori / .03) * liscio((.98 - t) / .25)
        h += q * (.0065 * (campana(x, col, .026) + campana(x, -col, .026)) - .0110 * campana(x, 0, .045))
    return h * W


def raddrizza_labbro(z, X, Y, lo, passo, lab, qm):
    """I motori a volte fanno una rampa che dal labbro sale in avanti fino alla punta del naso. Fra naso e labbro la pelle non può stare molto più avanti dell'orlo
    del labbro ([lab], da sinistra a destra): quello che avanza si toglie dalla quota [z] della griglia. Uguale a RealNose.straighten."""
    linea, ali = qm[[98, 97, 2, 326, 327], :2], qm[[129, 358], 0]
    if not (np.isfinite(linea).all() and np.isfinite(ali).all() and len(lab) > 4):
        return z
    linea, L, cx = linea[np.argsort(linea[:, 0])], abs(ali[1] - ali[0]), ali.mean()
    zl = leggi(dict(lo=lo, passo=passo, n=len(z)), z, lab)
    r = max(1, len(lab) // 8)
    zl = np.median(np.stack([zl[np.clip(np.arange(len(lab)) + k, 0, len(lab) - 1)] for k in range(-r, r + 1)]), 0)
    troppo = np.clip(z - np.interp(X, lab[:, 0], zl) - .12 * L, 0, None) * (X > lab[0, 0]) * (X < lab[-1, 0]) * (Y > np.interp(X, lab[:, 0], lab[:, 1]))
    return z - troppo * liscio((np.interp(X, linea[:, 0], linea[:, 1]) + .06 * L - Y) / (.08 * L)) * liscio((.60 * L - np.abs(X - cx)) / (.24 * L))


def griglia_viso(M, w, tri, man, W, ap, p, zona_naso=None):
    """Il viso del modello attorno alla bocca, su una griglia: quota, colore, normale e quanto si è lontani dalle labbra (e: 0 bordo del rosso, 1 fine zona).
    [zona_naso] = dove finisce la pelle del naso rifatto (naso.py): la bocca si ferma un filo prima."""
    from scipy import ndimage as nd
    from scipy.spatial import cKDTree

    from occhi import davanti
    C = man[:74]
    cen, passo = C.mean(0), W / 115
    semi = 1.02 * W
    n = int(2 * semi / passo) + 1
    lo = cen - semi
    X, Y = np.meshgrid(lo[0] + passo * np.arange(n), lo[1] + passo * np.arange(n))
    z, qt, pe = davanti(M, w, tri, lo, passo, n)
    XY = np.c_[X.ravel(), Y.ravel()]
    d, i = cKDTree(C).query(XY)
    v = (XY[:, 1] - C[i, 1]) / np.maximum(d, 1e-9)
    # fin dove si può arrivare: sotto al naso e sopra al mento
    fine = stretto = None
    cima, fondo = C[:, 1].max(), C[:, 1].min()
    su = np.clip(.86 * (p[NASO, 1] - cima) / W, .10, .36) if np.isfinite(p[NASO, 1]) else .25
    giu = np.clip(.70 * (fondo - p[MENTO, 1]) / W, .12, .40) if np.isfinite(p[MENTO, 1]) else .30
    naso = liscio((.62 - np.abs(XY[:, 0] - cen[0]) / W) / .25)               # di fianco al naso si può salire di più
    su = su * naso + np.maximum(su, .30) * (1 - naso)
    r = .36 + np.clip(v, 0, 1) ** 1.5 * (su - .36) + np.clip(-v, 0, 1) ** 1.5 * (giu - .36)
    dentro = dentro_a(C, X, Y)
    e = np.where(dentro, -1, 1) * (d / W / r).reshape(n, n)
    e = np.where(dentro, e, nd.gaussian_filter(np.where(dentro, 0, e), 2))
    if zona_naso is not None:
        alb = cKDTree(zona_naso["punti"])
        ij = np.round((XY - zona_naso["lo"]) / zona_naso["passo"]).astype(int)
        q = ((ij >= 0) & (ij < zona_naso["n"])).all(1)
        quota = np.full(len(XY), np.nan)
        quota[q] = zona_naso["quota"][ij[q, 1], ij[q, 0]]
        q[q] = zona_naso["dentro"][ij[q, 1], ij[q, 0]]
        dn = alb.query(XY)[0].reshape(n, n)
        q = q.reshape(n, n)
        largo = float(np.clip(alb.query(C)[0].min(), .05 * W, .30 * W))
        # la toppa arriva fino al naso alla stessa quota (.96: lì finisce di stare sopra), e scende solo quando gli è sotto: sennò fra i due resta un solco
        e = np.where(dentro, e, np.maximum(e, np.where(q, .96 + .18 * np.minimum(dn / (.03 * W), 9), .96 - dn / largo)))
        fine = 1.14
        # fra naso e labbro c'è poco posto, e la pelle del motore lì ha le labbra impastate: si va dritti dall'uno all'altro
        stretto = ~dentro & (dn + d.reshape(n, n) < .20 * W) | q & (dn < .04 * W)
    c0 = float(np.nanmedian(p[TUTTI, 2]))
    bene = np.isfinite(z) & (np.abs(z - c0) < 1.1 * W)
    if bene[(e > 0) & (e < 1)].mean() < .75:
        return None
    z = np.where(bene, z, membrana(np.where(bene, z, c0), bene))
    med = nd.median_filter(z, 9)
    punta = np.abs(z - med) > .03 * W
    z = np.where(punta, med, z)
    if stretto is not None:
        orlo = C[C[:, 1] >= cen[1] - 1e-9]
        prima = z
        z = raddrizza_labbro(z, X, Y, lo, passo, orlo[np.argsort(orlo[:, 0])], p)
        rampa = prima - z
        stretto |= rampa > .02 * W                             # la rampa del motore va via tutta
        quota = quota.reshape(n, n)
        liscia = nd.gaussian_filter(z, 5)                      # la forma larga resta quella del motore: tirando dritto fra gli orli il labbro si sgonfierebbe
        z = liscia + membrana(np.where(np.isfinite(quota), quota, z) - liscia, np.isfinite(quota) | ~(stretto | dentro))
    col, nor, visto = np.zeros((n, n, 3)), np.zeros((n, n, 3)), qt >= 0
    col[visto] = M.colore(qt[visto], pe[visto])
    nor[visto] = np.einsum("nk,nkc->nc", pe[visto], M.n[M.f[qt[visto]]])
    pulito = bene & ~nd.binary_dilation(punta)
    col = membrana(np.where(pulito[..., None], col, 0), pulito)
    return dict(X=X, Y=Y, z=z, e=e, col=col, nor=nor, lo=lo, passo=passo, n=n, C=C, cen=cen, pulito=pulito, ruvido=M.ruvido(qt[visto], pe[visto]), **({"fine": fine, "stretto": stretto, "rampa": rampa, "fatto": np.isfinite(quota)} if fine else {}))


def leggi(g, a, xy):
    from scipy import ndimage as nd
    ij = np.clip((np.asarray(xy)[:, :2] - g["lo"]) / g["passo"], 0, g["n"] - 1)
    if a.ndim == 2:
        return nd.map_coordinates(a, [ij[:, 1], ij[:, 0]], order=1)
    return np.stack([nd.map_coordinates(a[..., k], [ij[:, 1], ij[:, 0]], order=1) for k in range(a.shape[2])], 1)


def posa(V, g, W, naso):
    """La bocca adattata [V] posata sul viso: vertici fitti, normali, quote di tutto il resto, facce della toppa."""
    from scipy import ndimage as nd
    from scipy.interpolate import LinearNDInterpolator
    s = stampo()
    A = s["fitta"]
    P = A @ V
    lab, alto, giro = (A @ s[k].astype(float) for k in ("labbro", "alto", "giro"))
    F = s["F_fitta"]
    T = triangoli(F)
    # fin dove arriva la toppa: dove lo stampo finisce prima della zona (labbro tirato su fin sotto al naso) conta il suo orlo
    import cv2
    piena = np.zeros((g["n"], g["n"]), np.uint8)
    q = T[(lab[T] < .5).all(1)]
    for t in np.round((P[q][:, :, :2] - g["lo"]) / g["passo"] * 16).astype(np.int32):
        cv2.fillConvexPoly(piena, t, 1, cv2.LINE_8, 4)
    piena = nd.binary_fill_holes(piena > 0)
    orlo = nd.distance_transform_edt(piena) * g["passo"] / W
    g["e"] = np.maximum(g["e"], np.where(piena, 1 - np.clip(orlo - .012, 0, None) / .30, 1.2))
    g["taglio"] = np.where(g["stretto"] & piena & (g["e"] < 1.10), .5, g["e"]) if "stretto" in g else g["e"]
    us = np.unique(F)
    pelle = us[lab[us] < 0]
    zt = LinearNDInterpolator(P[pelle, :2], P[pelle, 2])(g["X"], g["Y"])
    noto = np.isfinite(zt) & (g["e"] > .42) & (g["e"] < 1.12) & g["pulito"]
    D = np.where(noto, g["z"] - np.nan_to_num(zt), 0)
    D = membrana(D, noto)
    D = D + (nd.gaussian_filter(D, 3) - D) * (1 - liscio((g["e"] - .55) / .30))
    dz = leggi(g, D, P)
    P[:, 2] += dz
    # le forme, dove è labbra e poco attorno
    N = normali(P, T)
    e = leggi(g, g["e"], P)
    h = scolpisci(P, N, lab, alto, giro, W, naso, g["C"][0], "fine" not in g)
    P += N * (h * (1 - liscio((e - .45) / .40)))[:, None]
    # vicino al bordo della toppa la pelle è quella del modello, e l'orlo le passa sotto
    q = (lab < 0) & (e > .5)
    zm = leggi(g, g["z"], P)
    w = liscio((e - .55) / .30) * q
    P[:, 2] = P[:, 2] * (1 - w) + zm * w + W * np.interp(e, [.70, .90, .96, 1.02], [0, .0016, 0, -.007]) * q
    N = normali(P, T)
    sua = leggi(g, g["nor"], P)
    altri = np.ones(len(P), bool)                       # denti, gengive e lingua stanno nello stesso elenco di punti ma non sono labbra
    altri[us] = False
    lab[altri] = 9
    return P, N, T, F, dict(lab=lab, alto=alto, giro=giro, e=e, sua=sua, D=D)


# ------------------------------------------------------------------ i colori e le mappe
LARGA = 1536          # pixel della texture


def tavola(uv, T, attr, H, L):
    """Gli attributi dei vertici su ogni pixel della texture: ({nome: immagine}, dove c'è qualcosa)."""
    import cv2
    p = uv * [L, H]
    quale = np.zeros((H, L), np.int32)
    for i, t in enumerate(np.round((p[T] - .5) * 16).astype(np.int32)):
        cv2.fillConvexPoly(quale, t, i + 1, cv2.LINE_8, 4)
    j, i = np.nonzero(quale)
    t = T[quale[j, i] - 1]
    a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    x = np.c_[i + .5, j + .5]
    d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    l0 = ((b[:, 1] - c[:, 1]) * (x[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (x[:, 1] - c[:, 1])) / d
    l1 = ((c[:, 1] - a[:, 1]) * (x[:, 0] - c[:, 0]) + (a[:, 0] - c[:, 0]) * (x[:, 1] - c[:, 1])) / d
    l = np.clip(np.stack([l0, l1, 1 - l0 - l1], 1), -.5, 1.5)
    out = {}
    for k, v in attr.items():
        v = np.asarray(v, float)
        r = np.einsum("nk,nk...->n...", l, v[t])
        m = np.zeros((H, L) + v.shape[1:])
        m[j, i] = r
        out[k] = m
    return out, quale > 0


def rumore(g, u, v, fx, fy):
    """Rumore liscio 0-1 con [fx]×[fy] celle, letto nei punti (u, v) fra 0 e 1."""
    from scipy import ndimage as nd
    a = g.random((fy + 4, fx + 4))
    return nd.map_coordinates(a, [1 + np.clip(v, 0, 1) * fy, 1 + np.clip(u, 0, 1) * fx], order=1)


def dalla_foto_ai_punti(foto, sim, qm, P, N, W, rgb, passo_px, punti=TUTTI, estremi=(61, 291), raggio=1.05, camera=None):
    """Il colore della foto nei punti [P] della bocca (o del naso) posata: (rgb lineare, quanto fidarsi 0-1). Il modello non ha la profondità della foto, quindi dove cade
    ogni punto si corregge coi punti del viso che si conoscono in tutti e due."""
    import cv2
    from scipy.interpolate import RBFInterpolator

    from occhi import raddrizza
    q, f = foto
    if camera is None:
        s, R, t = sim
        Rf = raddrizza(np.stack([f[:, 0], -f[:, 1], -f[:, 2]], 1))
        vista = Rf @ np.array([0, 0, 1.])

        def pixel(X):
            u = np.c_[(X[:, :2] - t) @ R / s, X[:, 2] / s] @ Rf
            return u[:, :2] * [1, -1]
    else:
        pixel, vista = camera.pixel, camera.v
    cen = qm[punti, :2].mean(0)
    vic = np.flatnonzero(np.linalg.norm(qm[:468, :2] - cen, axis=1) < raggio * W)
    # la quota di ogni punto noto è quella della bocca posata lì accanto
    from scipy.spatial import cKDTree
    davanti_ = N[:, 2] > .05
    dd, ii = cKDTree(P[davanti_][:, :2]).query(qm[vic, :2])
    vic, zz = vic[dd < .04 * W], P[davanti_][ii, 2][dd < .04 * W]
    if len(vic) < 25:
        return None
    X = np.c_[qm[vic, :2], zz]
    resto = f[vic, :2] - pixel(X)
    medio = np.median(resto, 0)
    lf = np.linalg.norm(f[estremi[0], :2] - f[estremi[1], :2])
    buoni = np.linalg.norm(resto - medio, axis=1) < .35 * np.linalg.norm(q[estremi[0], :2] - q[estremi[1], :2])
    corr = RBFInterpolator((X[buoni, :2] - cen) / W, resto[buoni], smoothing=.02, kernel="thin_plate_spline")
    n = 48
    a = np.linspace(-1.1, 1.1, n)
    A = np.stack(np.meshgrid(a, a), -1).reshape(-1, 2)
    C = corr(A).reshape(n, n, 2)
    from scipy import ndimage as nd
    ij = np.clip(((P[:, :2] - cen) / W + 1.1) / 2.2 * (n - 1), 0, n - 1)
    px = pixel(P) + np.stack([nd.map_coordinates(C[..., k], [ij[:, 1], ij[:, 0]], order=1) for k in (0, 1)], 1)
    # la foto, senza quello che c'è dentro la bocca
    im = rgb.astype(np.float32) / 255
    x0, y0 = np.floor(px.min(0)).astype(int) - 4
    x1, y1 = np.ceil(px.max(0)).astype(int) + 5
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, im.shape[1]), min(y1, im.shape[0])
    if x1 - x0 < 16 or y1 - y0 < 12:
        return None
    im = im[y0:y1, x0:x1]
    px = px - [x0, y0]
    # la profondità di vista: quanto ogni punto guarda verso la macchina
    cos = N @ vista
    fid = liscio((cos - .12) / .38)
    fid = fid * ((px[:, 0] > 1) & (px[:, 1] > 1) & (px[:, 0] < im.shape[1] - 2) & (px[:, 1] < im.shape[0] - 2))
    dens = lf / passo_px             # pixel della foto per pixel della texture
    if dens > 1.6:
        im = cv2.GaussianBlur(im, (0, 0), .4 * dens)
    m = px.astype(np.float32).reshape(-1, 1, 2)
    righe = [cv2.remap(im, m[k:k + 30000], None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3) for k in range(0, len(m), 30000)]
    return lineare(np.clip(np.concatenate(righe), 0, 1)), fid, lf, (im, (x0, y0))


def sfuma(a, s):
    import cv2
    return cv2.GaussianBlur(a.astype(np.float32), (0, 0), s, borderType=cv2.BORDER_REFLECT).astype(np.float64)


def dipingi(P, N, T, at, g, W, ap, foto, sim, qm, rgb, seme, rif=None):
    """Le tre texture della pelle nuova: colore, rilievo fine, umido. Torna anche il rapporto e la correzione di luce foto→modello."""
    from PIL import Image
    from scipy import ndimage as nd
    s = stampo()
    L, H = LARGA, int(round(LARGA * s["aspetto"]))
    uv = np.c_[s["uv_fitta"][:, 0], 1 - s["uv_fitta"][:, 1]]
    t, c_e = tavola(uv, T, dict(P=P, N=N, lab=at["lab"], alto=at["alto"], giro=at["giro"]), H, L)
    lab, giro, su, giu = t["lab"], t["giro"], np.clip(t["alto"], 0, 1), np.clip(-t["alto"], 0, 1)
    j, i = np.nonzero(c_e)
    e = np.full((H, L), 2.)
    e[j, i] = leggi(g, g["e"], t["P"][j, i])
    mod = np.zeros((H, L, 3))
    mod[j, i] = lineare(np.clip(leggi(g, g["col"], t["P"][j, i]), 0, 1))
    G = np.random.default_rng(seme)
    rap, luce = {}, np.ones(3)
    # ---- dalla foto
    fot = fid = None
    if foto is not None and sim is not None and rgb is not None:
        r = dalla_foto_ai_punti(foto, sim, qm, t["P"][j, i], t["N"][j, i], W, rgb, L * .47)
        if r is not None:
            fot, fid = np.zeros((H, L, 3)), np.zeros((H, L))
            fot[j, i], fid[j, i] = r[0], r[1]
            rap["pixel_foto"] = round(float(r[2]))
            # la parte che la foto non vede bene la presta l'altra metà della bocca (la texture è simmetrica)
            sp, fs = fot[:, ::-1], fid[:, ::-1] * .92
            a = np.clip(fs - fid, 0, 1) * liscio((.55 - fid) / .35)
            k = (fid / np.maximum(fid + a, 1e-6))[..., None]
            fot, fid = fot * k + sp * (1 - k), np.maximum(fid, fs)
            # la luce: la pelle attorno deve venire come quella del modello
            an = (e > .30) & (e < .97) & (fid > .6) & c_e & (fot.max(2) > .004) & (mod.max(2) > .004)
            if an.sum() > 2000:
                # il pareggio è locale ma largo (un quinto di bocca): segue la luce della stanza, non le pieghe e i peli
                y = np.log(np.maximum(sfuma(mod, 6), 2e-3)) - np.log(np.maximum(sfuma(fot, 6), 2e-3))
                med = rif if rif is not None else np.median(y[an], 0)
                y = med + np.clip(y - med, -.40, .40)
                r8, sg = 8, .30 * W / (float(np.ptp(P[T, 0])) / L) / 8
                m8 = an[::r8, ::r8].astype(float)
                den = nd.gaussian_filter(m8, sg) + 1e-3
                k8 = np.stack([(nd.gaussian_filter(np.where(m8 > 0, y[::r8, ::r8, q], 0), sg) + 1e-3 * med[q]) / den for q in range(3)], -1)
                k = np.stack([nd.zoom(k8[..., q], (H / k8.shape[0], L / k8.shape[1]), order=1, grid_mode=True, mode="nearest") for q in range(3)], -1)[:H, :L]
                # sulle labbra il pareggio è uno solo: una piega scura di fianco alla bocca non deve schiarirne metà
                q = liscio((e + .02) / .30)[..., None]
                k = med * (1 - q) + k * q
                fot = fot * np.exp(np.clip(k, -1.6, 1.6))
                luce = np.exp(np.clip(med, -1.6, 1.6))
                rap["_med"] = med
                scarto = float(np.median(np.abs(schermo(sfuma(fot, 20)[an]) - schermo(sfuma(mod, 20)[an])).mean(1)))
                rap["scarto_foto"] = round(scarto, 3)
                if scarto > .17:                                 # non è la stessa pelle: nella foto la bocca è coperta
                    fot = None
            else:
                fot = None
    # ---- quello che si sa anche senza foto: pelle del modello, labbra della tinta giusta
    pulita = c_e & (e > .42) & (e < 1.0)
    # la pelle del modello stesa anche dove aveva dipinto la bocca (sulla griglia del viso, che è piccola)
    q = (g["e"] > .42) & g["pulito"]
    piana = membrana(np.where(q[..., None], lineare(np.clip(g["col"], 0, 1)), 0), q) if q.any() else lineare(np.clip(g["col"], 0, 1))
    base = np.zeros((H, L, 3))
    base[j, i] = leggi(g, piana, t["P"][j, i])
    tinta = np.median(mod[pulita], 0) if pulita.any() else np.array([.45, .25, .18])
    rosso = tinta * [.80, .42, .60]
    lb = (lab > 0) & (lab < .86) & c_e
    if fot is not None and (fid[lb] > .5).sum() > 500:
        q = lb & (fid > .5) & (lab > .12) & (lab < .72)
        rosso = np.median(fot[q], 0)
        # le labbra sono sempre un po' più rosse della pelle: se la luce della foto dice il contrario sbaglia la luce
        pel = lineare(np.clip(np.median(schermo(mod[pulita]).reshape(-1, 3), 0), 0, 1)) if rif is None else np.exp(rif) * lineare(np.median([rgb[y, x] / 255 for x, y in foto[1][PELLE, :2].astype(int) if 0 <= y < rgb.shape[0] and 0 <= x < rgb.shape[1]], 0))
        for q, k in ((1, 1.16), (2, .80)):                                    # guance bruciate dal sole sono bianche: conta anche la pelle attorno alla bocca
            rosso[q] = min(rosso[q], rosso[0] * min(pel[q] / max(pel[0], 1e-4), tinta[q] / max(tinta[0], 1e-4)) / k)
        # il modello ha spesso la pelle più rossa o più gialla della foto: le labbra la seguono solo a metà
        cruda = rosso / np.exp(med0) if (med0 := rap.pop("_med", None)) is not None else rosso
        una = np.sqrt(np.maximum(rosso / rosso.mean(), 1e-4) * np.maximum(cruda / cruda.mean(), 1e-4))
        una[2] = np.clip(una[2], .82 * una[1], 1.25 * una[1])                # né arancio né viola
        rosso = una / una.mean() * rosso.mean()
        # chiaro e scuro, solchi e macchie restano quelli della foto; la tinta è una sola, più un quarto della sua: la finestra a sinistra non la fa viola
        l = fot.mean(2, keepdims=True)
        tin = fot / np.maximum(l, 1e-5)
        una = rosso / rosso.mean()
        k = liscio((lab + .05) / .13)[..., None]                              # il rosso sfuma nella pelle, non ha un contorno netto
        fot = l * (una * .78 + tin * .22) * k + l * (base / np.maximum(base.mean(2, keepdims=True), 1e-5) * .75 + tin * .25) * (1 - k)      # e la pelle attorno ha quella del modello
        rap["labbra"] = [round(float(x), 3) for x in schermo(rosso)]
    m = liscio((lab + .012) / .035)[..., None]
    finto = base * (1 - m) + rosso * (1 + .16 * (rumore(G, giro, np.clip(lab, 0, 1), 9, 3) - .5))[..., None] * m
    col = finto
    if fot is not None:
        # riflessi: la lucentezza la fa la luce della scena, non la texture
        l = fot.mean(2)
        for z in (lb, c_e & (lab <= 0)):
            if z.any():
                a = np.percentile(l[z], 88)
                k = np.where(z & (l > a), (a + (l - a) * .30) / np.maximum(l, 1e-6), 1)
                fot = fot * k[..., None]
        # vicino alla rima la foto prende i denti o il buio: si ripete il colore di poco prima
        f = foto[1][:, :2]
        lim = np.full(lab.shape, .93)
        if ap > 0:                                               # il contorno trovato sbaglia di un paio di pixel: su un labbro sottile sono tanti
            grosso = [max(np.linalg.norm(f[a] - f[b]), 1) for a, b in ((0, 13), (17, 14))]
            sottile = np.clip(np.minimum(giro, 1 - giro) / .28, .35, 1)      # verso gli angoli il labbro si assottiglia
            lim = 1 - np.clip((2.6 / grosso[0] * su + 2.6 / grosso[1] * giu) / sottile, .14, .60)
        ok = c_e & (lab < lim) & ~((np.minimum(giro, 1 - giro) < .055) & (lab > -.02) & (ap > 0))
        ind = nd.distance_transform_edt(~ok, return_distances=False, return_indices=True)
        fot, fid = fot[tuple(ind)], fid[tuple(ind)]
        k = (fid * (1 - liscio((e - .06) / .34)))[..., None]
        col = finto * (1 - k) + fot * k
    k = liscio((e - .55) / .38)[..., None]
    col = col * (1 - k) + mod * k
    # dentro: mucosa, più scura e più rossa in fondo; e l'ombra dove i due labbri si toccano
    k = liscio((lab - 1.0) / .5)[..., None]
    muc = rosso * [.72, .42, .44] * np.exp(-np.clip(lab - 1.2, 0, None) / 1.4)[..., None]
    col = col * (1 - k) + muc * k
    col = col * (1 - (.45 if ap == 0 else .25) * liscio((lab - .84) / .16) * np.clip(np.minimum(giro, 1 - giro) / .08, .25, 1))[..., None]
    # ---- il rilievo: solchi delle labbra, irregolari e in fila coi muscoli; pori attorno
    onda = (rumore(G, giro, np.clip(lab / 1.2, 0, 1), 14, 5) - .5) * .020
    sol = np.zeros((H, L))
    for fx, fy, k in ((58, 3, .50), (104, 4, .34), (190, 5, .16)):
        r = 1 - np.abs(2 * rumore(G, giro + onda, np.clip(lab / 1.2, 0, 1), fx, fy) - 1)
        sol += k * r ** 3.2
    forte = .55 + .9 * rumore(G, giro, np.clip(lab / 1.2, 0, 1), 11, 3)
    zona = liscio(lab / .16) * liscio((1.25 - lab) / .30) * np.clip(np.minimum(giro, 1 - giro) / .07, 0, 1) * (.75 * su + 1.0 * giu)
    hl = -.0054 * sol * forte * zona
    xy = (t["P"][..., :2] - g["cen"]) / (2.2 * W) + .5
    por = sfuma(G.random((H, L)), 2.0) - sfuma(G.random((H, L)), 4.0)
    por = por / max(por.std(), 1e-9)
    pel = rumore(G, xy[..., 0], xy[..., 1], 150, 150) - .5
    hs = (-.00030 * np.clip(por, 0, 2.5) + .0009 * pel) * liscio(-lab / .02) * (1 - liscio((e - .40) / .45))
    h = (hl + hs) * W
    col = col * np.clip(1 + (hl / .0054) * .16, .6, 1)[..., None]
    dPu, dPv = np.gradient(t["P"], axis=1), np.gradient(t["P"], axis=0)
    lu, lv = (np.clip(np.linalg.norm(d, axis=2), .15 * W / L, 6 * W / L) for d in (dPu, dPv))
    nx, ny = -np.gradient(h, axis=1) / lu, np.gradient(h, axis=0) / lv
    dentro = nd.binary_erosion(c_e, iterations=3)
    nx, ny = np.clip(nx, -1.2, 1.2) * dentro, np.clip(ny, -1.2, 1.2) * dentro
    nz = 1 / np.sqrt(1 + nx * nx + ny * ny)
    nm = np.stack([nx * nz, ny * nz, nz], -1) * .5 + .5
    # ---- l'umido: labbra più lucide verso la rima, bagnate dentro; asciutte nei solchi e sull'orlo
    ru = np.full((H, L), g["ruvido"])
    k = liscio((lab + .01) / .08)
    lr = .50 - .20 * liscio((lab - .35) / .55) + .10 * sol * zona + .07 * (rumore(G, giro, np.clip(lab / 1.2, 0, 1), 23, 6) - .5)
    lr = np.where(lab > .96, np.minimum(lr, .32 - .06 * liscio((lab - .96) / .2)), lr)
    ru = np.clip(ru * (1 - k) + lr * k, .10, 1)
    # fuori dalla toppa si continua il colore, così i pixel del bordo non pescano nero
    ind = nd.distance_transform_edt(~c_e, return_distances=False, return_indices=True)
    im = lambda a: Image.fromarray((np.clip(a, 0, 1) * 255).round().astype(np.uint8))
    return dict(colore=im(schermo(np.clip(col, 0, 1))[tuple(ind)]), rilievo=im(np.where(c_e[..., None], nm, [.5, .5, 1.])),
                umido=im(np.stack([np.ones((H, L)), ru[tuple(ind)], np.zeros((H, L))], -1))), uv, luce, {k: v for k, v in rap.items() if k[0] != "_"}


PELLE = [50, 280, 205, 425, 101, 330, 118, 347, 36, 266, 117, 346, 4, 5, 195, 45, 275]      # guance e naso: dove la barba non cresce


def pelle_a_confronto(M, w, tri, p, foto, rgb):
    """Di quanto cambia, colore per colore (logaritmo), la pelle dalla foto al modello, guardando dove non crescono peli. None se non si vede."""
    from scipy.spatial import cKDTree

    from occhi import raddrizza
    f = foto[1]
    r = max(2, int(np.linalg.norm(f[61, :2] - f[291, :2]) * .04))
    vista = raddrizza(np.stack([f[:, 0], -f[:, 1], -f[:, 2]], 1)) @ np.array([0, 0, 1.])
    ce = w[M.f[tri]].mean(1)
    zm = np.nanmedian(p[PELLE, 2])
    q = tri[ce[:, 2] > zm - .5 * abs(p[454, 0] - p[234, 0])]
    if len(q) < 50:
        return None
    alb = cKDTree(w[M.f[q]].mean(1))
    d = []
    for x in PELLE:
        cx, cy = f[x, :2].astype(int)
        z = rgb[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1]
        if z.size < 27 or not np.isfinite(p[x]).all():
            continue
        # da che parte guarda la guancia: di fianco nella foto non si vede
        if vista[0] * np.sign(p[x, 0] - p[4, 0]) < -.55 and x not in (4, 5, 195):
            continue
        k = q[alb.query(p[x], 24)[1]]
        m = np.median(M.colore(k, np.full((len(k), 3), 1 / 3)), 0)
        d.append(np.log(np.maximum(lineare(m), 2e-3)) - np.log(np.maximum(lineare(np.median(z.reshape(-1, 3), 0) / 255), 2e-3)))
    return np.median(d, 0) if len(d) >= 5 else None


ALTI = [151, 9, 108, 337, 6, 197, 195, 118, 347, 101, 330, 50, 280]      # fronte, naso e zigomi: quello che copre la bocca non ci arriva


def rossore(foto, rgb):
    """Quanto le labbra nella foto sono più rosse della pelle. Misurato il 29/12/2026: da -0,05 (controsole) a +0,53 su cinque bocche vere, -0,22 su un mazzo di
    fiori. In mezzo può esserci una mano, che ha il colore della pelle: quella la dice quanto sporge."""
    f = foto[1][:, :2]
    r = max(1, int(np.linalg.norm(f[61] - f[291]) * .02))

    def rosso(x):
        i, j = x.astype(int)
        if not (r <= i < rgb.shape[1] - r and r <= j < rgb.shape[0] - r):
            return np.nan
        c = lineare(rgb[j - r:j + r + 1, i - r:i + r + 1].reshape(-1, 3) / 255).mean(0)
        return np.log((c[0] + .012) / (c[1] + .012))
    pelle = np.array([rosso(f[k]) for k in ALTI])
    labbra = np.array([rosso(f[a] * (1 - t) + f[b] * t) for l in (1, -1) for a, b in zip(BORDO[l][2:9], RIMA[l][2:9]) for t in (.3, .5, .7)])
    if np.isfinite(pelle).sum() < 6 or np.isfinite(labbra).sum() < 21:
        return 0.
    return float(np.nanmedian(labbra) - np.nanmedian(pelle))


# ------------------------------------------------------------------ dentro
def denti_della_foto(foto, rgb):
    """Il colore dei denti nella foto, e (quanta parte dell'apertura riempiono, dove finiscono quelli di sopra, dove cominciano). None se non se ne vedono."""
    import cv2
    f = foto[1]
    poly = np.r_[f[RIMA[1], :2], f[RIMA[-1][-2:0:-1], :2]]
    lo, hi = np.floor(poly.min(0)).astype(int).clip(0), np.ceil(poly.max(0)).astype(int) + 1
    a = rgb[lo[1]:hi[1], lo[0]:hi[0]].astype(float) / 255
    if a.shape[0] < 4 or a.shape[1] < 10:
        return None, (0., None, None)
    m = np.zeros(a.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round((poly - lo) * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
    m = m > 0
    if m.sum() < 30:
        return None, (0., None, None)
    l, sat = a.mean(2), (a.max(2) - a.min(2)) / np.maximum(a.max(2), .02)
    f2 = foto[1][:, :2].astype(int)
    lab = np.median([rgb[y, x] / 255 for x, y in (f2[k] for k in (37, 267, 84, 314, 17, 0)) if 0 <= y < rgb.shape[0] and 0 <= x < rgb.shape[1]], 0)
    satl = (lab.max() - lab.min()) / max(lab.max(), .02)
    d = m & (l > max(.30, .85 * lab.mean())) & (sat < max(.14, .72 * satl))
    if d.sum() < .06 * m.sum():
        return None, (float(d.sum() / m.sum()), None, None)
    # fin dove arrivano i denti di sopra, al centro: 0 rima di sopra, 1 rima di sotto
    giu, su = [], []
    for x in np.linspace(*np.interp([.36, .64], [0, 1], [f[78, 0], f[308, 0]]), 15) - lo[0]:
        x = int(np.clip(x, 0, m.shape[1] - 1))
        r = np.flatnonzero(m[:, x])
        k = np.flatnonzero(d[:, x])
        if len(r) > 3 and len(k):
            q = np.flatnonzero(np.diff(k) > max(2, .08 * len(r)))        # la prima fila chiara: sotto a un buio ci sono quelli di sotto
            su.append((k[0] - r[0]) / len(r))
            giu.append((k[q[0]] if len(q) else k[-1]) + 1 - r[0]), giu.append(len(r))
    taglio = float(np.median(np.array(giu[::2]) / np.array(giu[1::2]))) if len(giu) >= 10 else None
    su = float(np.median(su)) if len(su) >= 5 else None
    if su is None or su > .40:                     # sotto alla rima c'è buio: quelli chiari più in basso sono i denti di sotto, e quelli di sopra non si vedono
        taglio, su = 0., None
    return lineare(np.median(a[d & (l >= np.percentile(l[d], 45))], 0)), (float(d.sum() / m.sum()), taglio, su)


def interno(V, P, at, g, W, man, dente, taglio, spazio, zona_naso=None):
    """Denti, gengive, lingua e fondo della bocca già adattati, arretrati quel che basta a non bucare le labbra: {nome: (vertici, triangoli, colore lineare)}."""
    from scipy import ndimage as nd
    from scipy.interpolate import LinearNDInterpolator
    s = stampo()
    V = V.copy()
    rima = man[74:]
    V[:, 2] += float(np.median(leggi(g, at["D"], rima)))
    pelle = at["lab"] < .95
    q = (at["lab"] > -.25) & pelle
    zs = LinearNDInterpolator(P[q, :2], P[q, 2])
    d = np.unique(s["F"][slice(*s["gruppi"]["denti"])])
    d = d[d >= 0]
    # i denti di sopra finiscono dove finiscono nella foto
    su = d[(s["parte"][d] <= 14) & (np.abs(V[d, 0] - rima[:, 0].mean()) < .10 * W)]
    interni = np.unique(s["F"][s["gruppi"]["gengive"][0]:])
    interni = interni[interni >= 0]
    m = np.abs(rima[:, 0] - rima[:, 0].mean()) < .10 * W
    alto, basso = rima[m, 1].max(), rima[m, 1].min()
    if taglio[0] is not None and len(su):
        V[interni, 1] += np.clip(alto + (basso - alto) * min(taglio[0], 1.04) - V[su, 1].min(), -.12 * W, .08 * W)
        # se nella foto la gengiva non si vede, il dente arriva fin sotto al labbro: ognuno ha la sua altezza
        if taglio[1] is not None and taglio[1] < .12:
            taglia, corona = V[su, 1].min(), .165 * W                                     # quanto è alto un incisivo dello stampo, dal taglio alla gengiva
            k = np.clip((alto - taglia + .035 * W) / corona, 1, 1.32)
            sopra = interni[s["sopra"][interni]]
            V[sopra, 1] = taglia + (V[sopra, 1] - taglia) * k
            V[sopra[s["parte"][sopra] == 0], 1] += .022 * W
    # i denti si toccano: lo stampo li tiene un filo staccati
    for i in range(1, 29):
        q = s["parte"] == i
        V[q, 0:3:2] = V[q, 0:3:2].mean(0) + (V[q, 0:3:2] - V[q, 0:3:2].mean(0)) * 1.09
    # contano i denti davanti, dove hanno il labbro sopra: nell'apertura non c'è niente da bucare
    apre = np.r_[rima[:38], rima[38:]]
    d = d[(np.abs(V[d, 0] - rima[:, 0].mean()) < .34 * W) & ~dentro_a(apre, V[d, 0], V[d, 1])]
    z = zs(V[d, :2])
    male = np.where(np.isfinite(z), V[d, 2] - (z - .030 * W), -np.inf)
    V[:, 2] -= float(np.clip(np.percentile(male, 99.7) if len(d) else 0, 0, .14 * W))
    # niente deve uscire dalla guancia
    zg = LinearNDInterpolator(P[pelle, :2], P[pelle, 2])

    def sotto(X, aria):
        z = zg(X[:, :2])
        z = np.where(np.isfinite(z), z, leggi(g, g["z"], X))
        return np.where(dentro_a(apre, X[:, 0], X[:, 1]), 0, np.minimum(0, z - aria * W - X[:, 2]))
    gen = np.unique(s["F"][s["gruppi"]["gengive"][0]:s["gruppi"]["gengive"][1]])
    gen = np.setdiff1d(gen[gen >= 0], np.unique(s["F"][slice(*s["gruppi"]["lingua"])]))
    from scipy.spatial import cKDTree
    k = np.clip(sotto(V[gen], .045), -.10 * W, 0)                             # insieme ai vicini: un punto spinto da solo diventa una spina
    V[gen, 2] += k[cKDTree(V[gen]).query(V[gen], 9)[1]].mean(1)
    for arco in (range(1, 15), range(15, 29)):                                # i denti arretrano interi e tutti insieme: un'arcata non ha scalini
        q = [np.flatnonzero(s["parte"] == i) for i in arco]
        k = nd.minimum_filter1d([np.clip(np.percentile(sotto(V[x], .03), 1), -.12 * W, 0) for x in q], 5, mode="nearest")
        for x, a in zip(q, nd.gaussian_filter1d(k, 2., mode="nearest")):
            V[x, 2] += a
    zr = float(np.median(P[(at["lab"] > .9) & (at["lab"] < 1.1), 2]))
    cima, cen = float(rima[:, 1].max()), rima.mean(0)
    # una testa sottile (un bassorilievo) non ha posto per la gola: tutto si accorcia
    corto = float(np.clip(.80 * spazio / max(zr - V[interni, 2].min(), 1e-9), .15, 1))
    V[interni, 2] = zr - (zr - V[interni, 2]) * np.where(V[interni, 2] < zr, corto, 1)
    # più in fondo c'è meno luce, ma si deve leggere: un foro nero non è una bocca
    buio = lambda X, k: .30 + .70 * np.exp(-np.clip(zr - .10 * W - X[:, 2], 0, None) / (k * W))
    out = {}
    # il palato sta sotto al pavimento del naso: con le narici cave si vedrebbe dentro
    tetto = zona_naso["pavimento"] - .05 * W if zona_naso else np.inf
    piatto = lambda y, da: np.where(y > da, da + (tetto - da) * np.tanh((y - da) / max(tetto - da, 1e-9)), y) if tetto > da else np.minimum(y, tetto)
    if zona_naso:
        V[interni, 1] = piatto(V[interni, 1], max(cima, tetto - .14 * W))
    for nome in ("denti", "gengive", "lingua"):
        S, Q = s[nome]
        X, T = S @ V, triangoli(Q)
        if nome == "denti":
            t = S @ s["labbro"].astype(float)
            su = (S @ (s["parte"] <= 14).astype(float)) > .5
            c = dente * (1 - .10 * liscio((.55 - t) / .4)[:, None] * [0, .5, 1.4]) * (1 + .05 * liscio((t - .80) / .2)[:, None] * [-.9, -.2, .7])      # più caldi al colletto, vetrosi al taglio
            ombra = 1 - .42 * campana(np.clip(cima - X[:, 1], 0, None) / W, 0, .055) * su                 # l'ombra del labbro di sopra
            c = c * (buio(X, .55) * ombra)[:, None]
            # ogni dente ha la sua tinta: i canini più caldi e scuri, gli incisivi laterali appena, i molari un po' grigi
            n = s["dente"]
            posto = np.where(n <= 14, np.abs(n - 7.5), np.abs(n - 21.5)) - .5                          # 0 incisivo centrale, 2 canino, 6 secondo molare
            tinte = np.array([[1, 1, 1], [.975, .965, .94], [.945, .90, .82], [.97, .945, .89], [.96, .935, .88], [.93, .90, .85], [.90, .87, .82]])
            G = np.random.default_rng(int(abs(dente[0]) * 1e4))
            c = c * tinte[posto.astype(int)] * (1 + G.normal(0, .012, 29))[n][:, None]
        elif nome == "gengive":
            c = np.array([.54, .185, .175]) * buio(X, .50)[:, None]
        else:
            x = np.abs(X[:, 0] - cen[0]) / W
            # papille: piccole, più rade verso il solco di mezzo; la patina chiara sta sul dorso
            G = np.random.default_rng(7)
            xy = np.c_[(X[:, 0] - cen[0]) / (1.0 * W) + .5, (zr - X[:, 2]) / (1.6 * W)]
            pap = rumore(G, xy[:, 0], xy[:, 1], 74, 118) * .6 + rumore(G, xy[:, 0], xy[:, 1], 33, 52) * .4 - .5
            NN = normali(X, T)
            dorso = liscio(NN[:, 1] / .6)
            X = X + NN * (.011 * W * pap * dorso * (1 - .7 * campana(x, 0, .030)))[:, None]
            c = np.array([.50, .150, .150]) * (1 - .22 * campana(x, 0, .030) + .30 * pap * dorso)[:, None] * (1 + .10 * dorso[:, None] * [.2, 1., .9]) * buio(X, .60)[:, None]
        us, ii = np.unique(T, return_inverse=True)                                # i punti degli altri pezzi non servono
        out[nome] = (X[us], ii.reshape(-1, 3), np.clip(c, 0, 1)[us])
    # il fondo: parte dal giro più interno delle labbra, si allarga dietro ai denti (è lì che stanno le guance) e si chiude in gola
    giro, su = s["bordo_f"].astype(float), s["alto_c"] >= 0
    L0 = P[:len(V)][s["anelli"][0].astype(int)]
    f = np.pi * (1 - giro)
    # abbraccia gengive, palato e lingua, che così restano davanti
    lat = max(.66 * W, float(np.abs(V[interni, 0] - cen[0]).max()) + .05 * W)
    alto_, basso_ = max(.46 * W, float(V[interni, 1].max()) - cen[1] + .06 * W), max(.46 * W, cen[1] - float(V[interni, 1].min()) + .06 * W)
    gola = (zr - float(V[interni, 2].min())) / W + .05
    ell = np.c_[np.cos(f) * lat, np.where(su, alto_, -basso_) * np.sin(f)] + cen
    X, C = [], []
    for av, mischia, stringe in ((0, 0, 1), (.03, .25, 1), (.08, .75, 1), (.20, 1, 1.0), (.35 * gola, 1, 1.0), (.75 * gola, 1, .95), (.95 * gola, 1, .7), (gola, 1, .02)):
        xy = L0[:, :2] * (1 - mischia) + (cen + (ell - cen) * stringe) * mischia
        if zona_naso and av > .05:
            xy[:, 1] = piatto(xy[:, 1], max(cima, tetto - .14 * W))
        X.append(np.c_[xy, L0[:, 2] * (1 - mischia) + zr * mischia - av * W])
        if av:
            k = nd.minimum_filter1d(sotto(X[-1], .10 * min(1, av / .08)), 7, mode="wrap")
            X[-1][:, 2] += nd.gaussian_filter1d(k, 2.5, mode="wrap")
        C.append(np.array([.17, .040, .038]) * (.16 + .84 * np.exp(-av / .45)))
    m = len(L0)
    i, j = np.meshgrid(np.arange(len(X) - 1), np.arange(m), indexing="ij")
    p, p1 = (i * m + j).ravel(), (i * m + (j + 1) % m).ravel()
    out["fondo"] = (np.concatenate(X), np.r_[np.c_[p, p1, p + m], np.c_[p1, p1 + m, p + m]], np.repeat(np.array(C), m, 0))
    return out


# ------------------------------------------------------------------ tutto insieme
def coperta(P, T, g):
    """Dove c'è davvero pelle nuova, visto di fronte (e l'apertura della bocca): solo lì si può togliere quella vecchia."""
    import cv2
    from scipy import ndimage as nd
    im = np.zeros((g["n"], g["n"]), np.uint8)
    for t in np.round((P[T][:, :, :2] - g["lo"]) / g["passo"] * 16).astype(np.int32):
        cv2.fillConvexPoly(im, t, 1, cv2.LINE_8, 4)
    return nd.binary_erosion(nd.binary_fill_holes(im > 0))


def dove_labbra(p, foto, rgb):
    """Il bordo del rosso come lo farà [metti], o None: serve al naso, che gli lascia il posto."""
    qm = sul_modello(p, affina(foto, rgb)[0] if foto is not None and rgb is not None else foto)[0]
    return traccia(qm)[0][:74] if np.isfinite(qm[TUTTI, :2]).all() else None


def metti(g, M, w, c, R, p, foto, rgb, nome, avanti=0., seme=0, zona_naso=None):
    """Rifà la bocca di un viso dentro al GLB [g]. [w], [c] = punti e triangoli del modello nella testa raddrizzata da [R]; [p] = i punti del viso lì;
    [foto] = (punti di fronte, punti in pixel) o None; [zona_naso] = la zona del naso rifatto. Torna (rapporto o perché no, triangoli vecchi da togliere, dove
    tagliare quelli a metà)."""
    from occhi import tri_attorno
    r = rossore(foto, rgb) if foto is not None and rgb is not None else 0.
    if r < ALTRO:
        return "coperta nella foto", None, None
    if avanti > (GONFIA if r > NUDA else OSTACOLO):
        return "coperta", None, None
    ritocco = 0.
    if foto is not None and rgb is not None:
        foto, ritocco = affina(foto, rgb)
    qm, sim = sul_modello(p, foto)
    if not np.isfinite(qm[TUTTI, :2]).all() or not np.isfinite(p[TUTTI, 2]).any():
        return "non si vede", None, None
    dente, pieni = denti_della_foto(foto, rgb) if foto is not None and rgb is not None else (None, (0., None, None))
    man, W, ap = traccia(qm)
    if W < .18 * abs(p[454, 0] - p[234, 0]):
        return "troppo di lato", None, None
    V, _, pose, resto = adatta(man, qm, W, ap, pieni[0] > .5 and (pieni[1] or 0) > .85)
    zm = np.nanmedian(p[TUTTI, 2])
    tri = tri_attorno(c, man[:74], 1.1 * W, zm, W * .6)
    gr = griglia_viso(M, w, tri, man, W, ap, qm, zona_naso)
    if gr is None:
        return "superficie mancante", None, None
    P, N, T, F, at = posa(V, gr, W, qm[NASO] if np.isfinite(qm[NASO, 0]) else None)
    largo = tri_attorno(c, p[PELLE, :2][np.isfinite(p[PELLE, 0])], .3 * W, np.nanmedian(p[PELLE, 2]), W)
    rif = pelle_a_confronto(M, w, largo, p, foto, rgb) if foto is not None and rgb is not None and len(largo) else None
    tex, uv, luce, rap = dipingi(P, N, T, at, gr, W, ap, foto, sim, qm, rgb, seme, rif)
    # ---- la pelle nuova
    e = leggi(gr, gr["e"], P)
    tieni = ((e[T] < gr.get("fine", 1.0)) | (at["lab"][T] > 0)).all(1) | (e[T].min(1) < .97)      # chi è a cavallo resta: finisce sotto alla pelle vecchia
    us, ii = np.unique(T[tieni], return_inverse=True)
    F2 = ii.reshape(-1, 3)
    bene = (np.linalg.norm(at["sua"], axis=1) > .5) & (((N @ R) * at["sua"]).sum(1) > .2)
    k = (liscio((e - .55) / .30) * (at["lab"] < 0) * bene)[:, None]
    NN = (N @ R) * (1 - k) + at["sua"] * k                       # lontano dalle labbra la luce la prende come la pelle di prima
    NN = NN / np.maximum(np.linalg.norm(NN, axis=1, keepdims=True), 1e-9)
    mat = g.materiale("Labbra", ruvido=1.0, tex=g.texture(tex["colore"], 95), doubleSided=True, normalTexture=dict(g.texture(tex["rilievo"], 95), scale=1.0))
    g.j["materials"][mat]["pbrMetallicRoughness"]["metallicRoughnessTexture"] = g.texture(tex["umido"], 92)
    g.aggiungi(f"Labbra{nome}", (P @ R)[us], F2, mat, uv[us], nor=NN[us])
    # ---- dentro, se è aperta
    if ap > 0:
        if dente is None:
            dente = np.array([.66, .58, .45])
        else:
            dente = np.clip(dente * luce, .02, 1)
            dente = dente / max(dente.max(), 1e-3) * np.clip(dente.max(), .60, .80)
            dente = np.clip(dente, dente[0] * np.array([1, .80, .58]), dente[0] * np.array([1, .91, .77]))      # avorio: mai azzurri né gialli
        q = (np.abs(w[:, :2] - gr["cen"]) < .45 * W).all(1)
        spazio = float(zm - np.percentile(w[q, 2], 1)) if q.any() else W
        for k, (X, T3, col) in interno(V, P, at, gr, W, man, dente, pieni[1:], spazio, zona_naso).items():
            # nel fondo non arriva luce: senza riflessi suoi, sennò il buio diventa grigio
            m = g.materiale(k.capitalize(), ruvido=dict(denti=.18, gengive=.34, lingua=.42, fondo=1)[k], doubleSided=k != "denti",
                            **(dict(extensions={"KHR_materials_specular": {"specularFactor": 0.0}}) if k == "fondo" else {}))
            g.aggiungi(f"{k.capitalize()}{nome}", X @ R, T3, m, ombra=col)
    # ---- la pelle vecchia che sta sotto quella nuova
    ce = c[tri].mean(1)
    sotto = coperta(P, T[tieni], gr)
    gr["taglio"] = np.where(sotto, gr["taglio"], 2.)
    if "rampa" in gr:                                          # dove la pelle nuova l'ha già messa il naso, la rampa del motore si toglie anche se la bocca non ci arriva
        gr["taglio"][(gr["rampa"] > .01 * W) & (sotto | gr["fatto"])] = .5
    ee, zz = leggi(gr, gr["taglio"], ce), leggi(gr, gr["z"], ce)
    fuori = leggi(gr, gr["taglio"], c[tri].reshape(-1, 3)).reshape(-1, 3).max(1)           # un triangolo grande può uscire dalla toppa: lì resterebbe un buco
    puo = (np.abs(ce[:, 2] - zz) < .35 * W + (leggi(gr, gr["rampa"], ce) if "rampa" in gr else 0)) & (np.abs(ce[:, :2] - gr["cen"]) < 1.0 * W).all(1)
    q = (ee < .88) & (fuori < .94) & puo
    return dict(rap, apertura=round(ap, 3), larga=round(W, 4), resto=round(resto, 4), ritocco=round(ritocco, 4), pose=pose, denti=[round(x, 2) for x in pieni if x is not None]), tri[q], (lambda X: leggi(gr, gr["taglio"], X), tri[puo], .02 * W)
