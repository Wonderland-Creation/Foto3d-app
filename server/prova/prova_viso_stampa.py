"""Naso, bocca e occhi fusi nel modello da stampare (viso_stampa.py + pc/rifinitura.jar, serve Java), senza motori e senza MediaPipe: python prova/prova_viso_stampa.py
Il modello è la testa dell'app vista di fronte, impastata e chiusa dietro da un piano. Ha tre bolli di colore: chi cerca i visi trova quelli, e da lì sa dove stanno tutti i punti."""
import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2  # noqa: E402
import naso as N  # noqa: E402
import post  # noqa: E402
import trimesh  # noqa: E402
import viso_stampa  # noqa: E402
from bocca import BORDO, RIMA  # noqa: E402
from occhi import scrivi_colorato  # noqa: E402

errori = []


def ok(c, m):
    print(("OK   " if c else "ERRORE ") + m, flush=True)
    if not c:
        errori.append(m)


# ---- la testa: una griglia di quote davanti, un piano dietro, il muro attorno (Y in alto, davanti +Z, in metri come un motore)
b = (Path(__file__).resolve().parents[2] / "app/src/main/assets/testa/testa.bin").read_bytes()
n = struct.unpack_from("<i", b, 4)[0]
h = json.loads(b[8:8 + n])
P = np.frombuffer(b, "<f4", h["n"] * 3, 8 + n).reshape(-1, 3).astype(float)
T = np.frombuffer(b, "<i4", h["t"] * 3, 8 + n + h["n"] * 12).reshape(-1, 3)
V = np.stack([P[:, 0], P[:, 2], -P[:, 1]], 1)
p = np.full((478, 3), np.nan)
for a, i, *_ in h["landmarks"]:
    p[a] = V[i]
largo = abs(p[454, 0] - p[234, 0])
L = float(np.linalg.norm(p[129, :2] - p[358, :2]))
fitta = trimesh.Trimesh(V, T, process=False).subdivide().subdivide().subdivide().vertices
S = 330
passo = 1.5 * largo / (S - 1)
o = np.array([(p[454, 0] + p[234, 0]) / 2, (p[10, 1] + p[152, 1]) / 2]) - .75 * largo
ij = np.round((fitta[:, :2] - o) / passo).astype(int)
q = (ij >= 0).all(1) & (ij < S).all(1)
z = np.full((S, S), -1e9)
np.maximum.at(z, (ij[q, 1], ij[q, 0]), fitta[q, 2])
basso = float(np.percentile(z[z > -1e8], 5))
z = np.maximum(z, basso)
z = cv2.GaussianBlur(cv2.morphologyEx(z.astype(np.float32), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))), (0, 0), 1.6)


def quota(x, y):
    return cv2.remap(z, np.float32([[(x - o[0]) / passo]]), np.float32([[(y - o[1]) / passo]]), cv2.INTER_LINEAR)[0, 0]


# i punti che la testa non ha: MediaPipe li dà tutti
SU, GIU = ((33, 246, 161, 160, 159, 158, 157, 173, 133), (263, 466, 388, 387, 386, 385, 384, 398, 362)), ((33, 7, 163, 144, 145, 153, 154, 155, 133), (263, 249, 390, 373, 374, 380, 381, 382, 362))
for t in (SU, GIU):
    for a, c in zip(*t):
        if np.isfinite(p[a, 0]):
            p[c] = p[a] * [-1, 1, 1]
    for u in t:
        u = np.array(u)
        si = np.isfinite(p[u, 0])
        for c in (0, 1):
            p[u, c] = np.interp(np.arange(9), np.flatnonzero(si), p[u[si], c])
for l, i in enumerate((468, 473)):
    c = p[list(SU[l] + GIU[l]), :2].mean(0)
    p[i:i + 5, :2] = c + 5.6 * np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1]])
s = N.stampo()
X = np.einsum("nk,nkc->nc", s["lm_w"], s["P"][s["lm_i"]].astype(float))
p[np.array(s["lm"]), :2] = p[2, :2] + (X - X[list(s["lm"]).index(2)])[:, :2] * L / s["larga"]
bocca, W = p[[61, 291], :2].mean(0), float(np.linalg.norm(p[61, :2] - p[291, :2]))
t = np.linspace(-1, 1, 11)
cupido = np.array([0, .42, .72, .93, 1, .9, 1, .93, .72, .42, 0])
for u, y, l in ((BORDO[1], .17 * cupido, .5), (BORDO[-1], -.19 * np.sqrt(1 - t * t), .5), (RIMA[1], 0 * t, .44), (RIMA[-1], 0 * t, .44)):          # una bocca chiusa
    p[u, :2] = bocca + np.c_[t * l, y] * W
for i in range(468):
    if not np.isfinite(p[i, 0]):
        p[i, :2] = p[2, 0] + (i % 21 - 10) * .04 * largo, p[2, 1] + (i // 21 - 11) * .04 * largo
p[:, 2] = [quota(x, y) for x, y in p[:, :2]]

x, y = np.meshgrid(o[0] + passo * np.arange(S), o[1] + passo * np.arange(S))
davanti = np.stack([x, y, z], -1).reshape(-1, 3)
v = np.r_[davanti, davanti * [1, 1, 0] + [0, 0, basso - .25 * largo]]
k = np.arange(S * S).reshape(S, S)
a, bb, c, d = k[:-1, :-1].ravel(), k[:-1, 1:].ravel(), k[1:, 1:].ravel(), k[1:, :-1].ravel()
giro = np.r_[k[0], k[1:, -1], k[-1, -2::-1], k[-2:0:-1, 0]]
dopo = np.roll(giro, -1)
f = np.concatenate([np.c_[a, bb, c], np.c_[a, c, d], np.c_[a, c, bb] + S * S, np.c_[a, d, c] + S * S, np.c_[dopo, giro, giro + S * S], np.c_[dopo, giro + S * S, dopo + S * S]])
col = np.tile([.78, .58, .48], (len(v), 1))
BOLLI = np.array([p[10, :2] + [0, .02 * largo], p[172, :2] + [.10 * largo, 0], p[397, :2] - [.10 * largo, 0]])
TINTE = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 1.]])
for t, u in zip(BOLLI, TINTE):
    col[np.r_[np.hypot(*(davanti[:, :2] - t).T) < .035 * largo, np.zeros(S * S, bool)]] = u
m = trimesh.Trimesh(v / 1000, f, process=False)
ok(m.is_watertight and m.volume > 0, f"il modello di partenza è chiuso: {len(f)} triangoli")


class Finto:
    """Trova i tre bolli e, da dove stanno, tutti i 478 punti."""
    viste = 0

    def __call__(self, rgb):
        self.viste += 1
        c = []
        for t in TINTE:
            q = np.argwhere(np.abs(rgb.astype(float) / 255 - t).max(-1) < .25)
            if len(q) < 12:
                return []
            c.append(q.mean(0)[::-1] + .5)
        A = np.linalg.solve(np.c_[BOLLI, np.ones(3)], np.array(c))
        k = float(np.sqrt(abs(np.linalg.det(A[:2]))))
        return [np.c_[np.c_[p[:, :2], np.ones(478)] @ A, -(p[:, 2] - p[2, 2]) * k]]


tmp = Path(tempfile.mkdtemp())
scrivi_colorato(tmp / "colori.glb", v / 1000, f, col)
m.export(tmp / "grezzo.glb")
rosso = cv2.fillPoly(np.zeros((S, S), np.uint8), [np.round((np.r_[p[BORDO[1], :2], p[BORDO[-1][-2:0:-1], :2]] - o) / passo).astype(np.int32)], 1).ravel() > 0
col[:S * S][rosso] = [.60, .30, .29]
im = np.flipud((col[:S * S].reshape(S, S, 3) * 255).astype(np.uint8))
cv2.imwrite(str(tmp / "foto.png"), cv2.resize(im, (1320, 1320), interpolation=cv2.INTER_LINEAR)[..., ::-1])
visti = {}


def viso(pelle=True, foto=True, **parti):
    def g(m, T):
        det = Finto()
        c = viso_stampa.colori_su(m, tmp / "colori.glb" if pelle else None, T)
        visti["prima"] = m
        nuovo, nota, rap = viso_stampa.fondi({}, m, tmp / "foto.png" if foto else None, tmp / "viso", c, det=det, **parti)
        visti.update(rap=rap, nota=nota, viste=det.viste, dopo=nuovo)
        return (m if nuovo is None else nuovo), [nota]
    return g


def lati(m):
    return viso_stampa._lati_male(m.faces)


# ---- tutto, come lo fa il server: dal modello grezzo ai file, girato e in millimetri. Prima senza la fisionomia, che sposta un filo tutto il viso
r = post.finish(tmp, post.params(120, "altezza", "false", "0", "nessuna"), viso=viso(forma=False))
ok("naso, bocca, occhi (2)" in r["avvisi"][0], f"{r['avvisi'][0]} ({'; '.join(visti['rap'])})")
stl = trimesh.load(tmp / "modello.stl")
ok(r["chiusa"] and stl.is_watertight and trimesh.load(tmp / "modello.3mf", force="mesh").is_watertight, f"STL e 3MF riletti sono chiusi: {r['facce']} triangoli")
ok(stl.body_count == 1 and abs(stl.volume / visti["prima"].volume - 1) < .02 and np.allclose(stl.extents[[0, 2]], visti["prima"].extents[[0, 2]], atol=.05), f"un pezzo solo, stesse misure {stl.extents.round(1)}")
ok(visti["viste"] >= 9, f"i visi li ha chiesti di qui ({visti['viste']} immagini)")
# la forma è cambiata nel viso e da nessun'altra parte
from scipy.spatial import cKDTree  # noqa: E402
lontano = cKDTree(visti["dopo"].vertices).query(visti["prima"].vertices)[0] > .02
dove = visti["prima"].vertices[lontano]
ok(lontano.sum() > 1000 and dove[:, 1].max() < visti["prima"].bounds[1][1] - 5, f"{int(lontano.sum())} punti di prima sostituiti, tutti davanti")
# il taglio della base sposta il modello: i colori devono cadere lo stesso sul viso
r = post.finish(tmp, post.params(60, "altezza", "true", "2", "nessuna"), viso=viso(forma=False))
ok("naso, bocca, occhi (2)" in r["avvisi"][0] and r["chiusa"], f"a 60 mm con la base piana: {r['avvisi'][0]}")
r = post.finish(tmp, post.params(60, "altezza", "true", "2", "nessuna"), viso=viso())
stl = trimesh.load(tmp / "modello.stl")
ok("da stampare: fisionomia" in r["avvisi"][0] and "naso, bocca, occhi (2)" in r["avvisi"][0] and r["chiusa"] and stl.is_watertight and stl.body_count == 1, f"con la fisionomia: {r['avvisi'][0]} ({visti['rap'][0]})")
ok(np.allclose(stl.extents, visti["prima"].extents, rtol=.04, atol=2.5), f"e le misure restano quelle: {stl.extents.round(1)}")
r = post.finish(tmp, post.params(60, "altezza", "false", "0", "nessuna"), viso=viso(foto=False, occhi=False, bocca=False))
ok(r["avvisi"][0].endswith("naso") and r["chiusa"], f"solo il naso, senza foto: {r['avvisi'][0]}")


def chioma(im):
    """La rete finta dei capelli: la metà di sopra di quello che si vede."""
    chioma.viste += 1
    c = im.min(2) < 250
    y = np.flatnonzero(c.any(1))
    return c * (np.arange(len(c))[:, None] < y[0] + .4 * (y[-1] - y[0])).astype(float)


chioma.viste = 0
r = post.finish(tmp, post.params(120, "altezza", "false", "0", "nessuna"), viso=viso(forma=False, occhi=False, bocca=False, naso=False, orecchie=True, peli=True, rete=chioma))
stl = trimesh.load(tmp / "modello.stl")
ok("capelli in rilievo" in r["avvisi"][0] and chioma.viste == 7 and r["chiusa"] and stl.is_watertight and stl.body_count == 1, f"capelli a ciocche nella stampa: {r['avvisi'][0]} ({'; '.join(visti['rap'])})")
ok(sum("orecchio" in x for x in visti["rap"]) == 2, "e di tutte e due le orecchie dice com'è andata")
r = post.finish(tmp, post.params(60, "altezza", "false", "0", "nessuna"), viso=viso(pelle=False, foto=False))
ok("non c'è un viso da rifare" in r["avvisi"][0] and r["facce"] == len(visti["prima"].faces) and r["chiusa"], "senza un viso resta la forma di prima")
r = post.finish(tmp, post.params(60, "altezza", "false", "0", "nessuna"))
ok(r["facce"] == len(visti["prima"].faces), "spento non cambia niente")

print("TUTTO OK" if not errori else f"{len(errori)} ERRORI: {errori}")
sys.exit(bool(errori))
