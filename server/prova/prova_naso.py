"""Il naso vero (naso.py), senza motori e senza MediaPipe: la testa è quella dell'app col naso impastato, i punti del viso sono quelli dello stampo, la foto è
disegnata qui. python prova/prova_naso.py"""
import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2  # noqa: E402
import bocca as B  # noqa: E402
import naso as N  # noqa: E402
import occhi as O  # noqa: E402
import trimesh  # noqa: E402
BORDO = B.BORDO
from scipy.spatial import cKDTree  # noqa: E402

errori = []


def ok(c, m):
    print(("OK   " if c else "ERRORE ") + m, flush=True)
    if not c:
        errori.append(m)


# ---- lo stampo
s = N.stampo()
cp, F = s["campi"], s["F_fitta"]
lati = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 3]], F[:, [3, 0]]]), 1)
ok(abs(s["larga"] - 3.9) < .05 and np.unique(lati, axis=0, return_counts=True)[1].max() == 2, f"stampo: naso largo {s['larga']:.2f} cm, {len(F)} quadrilateri, nessun lato con più di due facce")
ok(cp["cavo"].max() > 1.8 and all((cp["cavo"] * (np.sign(cp["X"][:, 0]) == l)).max() > 1.8 for l in (-1, 1)), f"due narici profonde {cp['cavo'].max():.1f} cm")
ok(np.abs(cp["parete"][cp["cavo"] > .3]).min() >= 0 and cp["parete"][cp["cavo"] > 1].min() > .2, "nello stampo la narice sta dentro alla pelle")
meta = cKDTree(s["P"]).query(s["P"] * [-1, 1, 1])[0]
ok(meta.max() < .03, "lo stampo è simmetrico")

# ---- la testa dell'app, col naso dello stampo messo al posto del suo e poi impastato: punta tonda, narici tappate e dipinte
b = (Path(__file__).resolve().parents[2] / "app/src/main/assets/testa/testa.bin").read_bytes()
n = struct.unpack_from("<i", b, 4)[0]
h = json.loads(b[8:8 + n])
P = np.frombuffer(b, "<f4", h["n"] * 3, 8 + n).reshape(-1, 3).astype(float)
T = np.frombuffer(b, "<i4", h["t"] * 3, 8 + n + h["n"] * 12).reshape(-1, 3)
V = np.stack([P[:, 0], P[:, 2], -P[:, 1]], 1)
p = np.full((478, 3), np.nan)
for a, i, *_ in h["landmarks"]:
    p[a] = V[i]
L = float(np.linalg.norm(p[129, :2] - p[358, :2]))
cen = p[2].copy()
m = trimesh.Trimesh(V, T, process=False).subdivide().subdivide()
V, T = np.asarray(m.vertices).copy(), np.asarray(m.faces)
davanti = V[:, 2] > cen[2] - .45 * L
d = np.hypot((V[:, 0] - cen[0]) / (.62 * L), (V[:, 1] - cen[1] - .12 * L) / (.34 * L))
tappo = davanti & (d < 1)
V[tappo, 2] = np.maximum(V[tappo, 2], cen[2] + .05 * L + .20 * L * np.sqrt(1 - d[tappo] ** 2))                  # la fessura fra narici e labbro è piena
col = np.tile([.78, .58, .48], (len(V), 1))
for l in (-1, 1):
    col[np.hypot((V[:, 0] - cen[0] - l * .24 * L) / .13, (V[:, 1] - cen[1] - .10 * L) / .08) < L] = [.20, .10, .08]
dove = Path(tempfile.mkdtemp())
O.scrivi_colorato(dove / "testa.glb", V, T, col)
largo = float(np.ptp(p[[234, 454], 0]))
for i in range(468):                       # i punti che la testa non ha: MediaPipe li dà tutti
    if not np.isfinite(p[i, 0]):
        p[i] = [cen[0] + (i % 21 - 10) * .16 * L, cen[1] + (i // 21 - 11) * .16 * L, cen[2] - .5 * L]
        q = davanti & (np.hypot(V[:, 0] - p[i, 0], V[:, 1] - p[i, 1]) < .12 * L)
        if q.any():
            p[i, 2] = V[q, 2].max()
p[468:] = p[33]


def naso_di(storto=0., grande=1.):
    """I punti del naso dello stampo messi su quella testa: le ali larghe [grande], la punta spostata di [storto]."""
    q = p.copy()
    k = L / s["larga"]
    X = np.einsum("nk,nkc->nc", s["lm_w"], s["P"][s["lm_i"]].astype(float))
    c = X[list(s["lm"]).index(2)]
    for j, i in enumerate(s["lm"]):
        x = (X[j] - c) * k * [grande, 1, 1]
        q[i, :2] = cen[:2] + x[:2] + [storto * L * np.clip(x[2] / L, 0, 1), 0]
        v = davanti & (np.hypot(V[:, 0] - q[i, 0], V[:, 1] - q[i, 1]) < .05 * L)
        q[i, 2] = V[v, 2].max() if v.any() else cen[2] + x[2]
    return q


def foto_di(q, narice=(.24, .10, .115, .070), pelle=(199, 148, 122), sopra=None, alza=0., ombra=False):
    """Una foto disegnata: pelle, due narici scure (posto e semiassi in larghezze di naso), labbra. [sopra] = il colore di quello che copre il naso."""
    k = 1000 / largo
    f = np.stack([600 + (q[:, 0] - cen[0]) * k, 640 - (q[:, 1] - cen[1]) * k, -(q[:, 2] - cen[2]) * k], 1)
    im = np.full((1200, 1200, 3), pelle, np.uint8)
    cv2.fillPoly(im, [np.round(np.r_[f[BORDO[1], :2], f[BORDO[-1][-2:0:-1], :2]] * 16).astype(np.int32)], (150, 74, 72), cv2.LINE_AA, 4)
    for l in (-1, 1):
        x, y, a, c = np.array(narice) * L * k
        cv2.ellipse(im, (int(600 + l * x), int(640 - y - (alza * L * k if l > 0 else 0))), (int(a), int(c)), 0, 0, 360, (38, 16, 14), -1, cv2.LINE_AA)
    if ombra:                                                       # mezzo viso all'ombra, col bordo netto lungo il dorso, e più arancio
        im[:, 600:] = np.round(255 * O.schermo(O.lineare(im[:, 600:] / 255) * [.42, .26, .17]))
    if sopra:
        cv2.rectangle(im, (0, int(640 - .95 * L * k)), (1200, 1000), sopra, -1)
    dove.joinpath("foto.png").write_bytes(cv2.imencode(".png", im[..., ::-1])[1].tobytes())
    return f


class Finto:
    def __init__(self, f):
        self.f = f

    def cerca(self, *a):
        return [self.f] if self.f is not None else []
    __call__ = cerca


def rifai(q, foto=True, avanti=0., bocca=False, **k):
    O.visi_del_modello = lambda M, det: [(np.eye(3), q, largo, {"destro": 0., "sinistro": 0., "bocca": 0., "naso": avanti}, q)] if q is not None else []
    (dove / "esce.glb").unlink(missing_ok=True)
    f = foto_di(q, **k) if foto and q is not None else None
    r = O.rifai(dove / "testa.glb", dove / "esce.glb", dove / "foto.png" if f is not None else None, det=Finto(f), strati=False, con_bocca=bocca)
    return r, (O.Glb((dove / "esce.glb").read_bytes()) if (dove / "esce.glb").exists() else None)


def pezzi(g):
    return {mat.get("name"): (v, f, uv) for q, v, f, uv, mat in g.pezzi()}


# ---- i motori del telefono a volte fanno una rampa dal labbro alla punta del naso. Gli stessi numeri in RealNoseTest.kt
qr = np.full((478, 3), np.nan)
for i, x, y in ((129, -.5, .1), (358, .5, .1), (98, -.3, 0), (97, -.12, 0), (2, 0, 0), (326, .12, 0), (327, .3, 0)):
    qr[i] = [x, y, 0]
bordo_l = np.stack([(np.arange(9) - 4) * .2, np.full(9, -.5)], 1)
Xr, Yr = np.meshgrid(-1 + .02 * np.arange(101), -1 + .02 * np.arange(101))
piana = lambda pendenza: B.raddrizza_labbro(np.maximum(0, (Yr + .5) * pendenza), Xr, Yr, np.array([-1., -1.]), .02, bordo_l, qr)
zr = piana(1)
leggi_r = lambda x, y: float(zr[round((y + 1) / .02), round((x + 1) / .02)])
ok(abs(leggi_r(0, -.1) - .12) < .001 and abs(leggi_r(.5, -.1) - .2947) < .001, f"la rampa sotto al naso si raddrizza: {leggi_r(0, -.1):.3f}, ai lati si sfuma: {leggi_r(.5, -.1):.4f}")
ok(abs(leggi_r(.7, -.1) - .4) < 1e-6 and abs(leggi_r(0, .1) - .6) < 1e-6 and np.allclose(piana(.1), np.maximum(0, (Yr + .5) * .1)), "guancia, naso e labbro normale non si toccano")

# ---- il naso
q = naso_di()
(si, note, rap), g = rifai(q)
r = rap[1]["naso"]
ok(si and "Naso" in note[0] and r["narici"] == ["foto", "foto"], f"{note}, {r}")
x = pezzi(g)
v, f, uv = x["Naso"]
ok(np.isfinite(v).all() and uv.min() > -1e-6 and uv.max() < 1 + 1e-6, f"{len(f)} triangoli, nessun numero sbagliato")
ma = [y for y in g.j["materials"] if y.get("name") == "Naso"][0]
ok({"normalTexture", "occlusionTexture"} <= set(ma) and "metallicRoughnessTexture" in ma["pbrMetallicRoughness"], "colore, rilievo dei pori, umido e ombra dentro")
im = np.asarray(g.immagine(ma["pbrMetallicRoughness"]["baseColorTexture"]["index"]))


def tinta(c, r=.05):
    i = np.argsort(np.linalg.norm(v - c, axis=1))[:60]
    return np.median(im[(uv[i, 1] * im.shape[0]).astype(int).clip(0, im.shape[0] - 1), (uv[i, 0] * im.shape[1]).astype(int).clip(0, im.shape[1] - 1)], 0)


punta = v[np.argmax(v[:, 2] - 9 * (np.abs(v[:, 0] - cen[0]) > .1 * L))]
ok(np.abs(tinta(punta) - [199, 148, 122]).max() < 30, f"la punta ha il colore della pelle: {tinta(punta).astype(int).tolist()}")
# da sotto: due buchi veri, con la columella in mezzo
dentro = {}
for l in (-1, 1):
    k = (np.sign(v[:, 0] - cen[0]) == l) & (np.abs(v[:, 0] - cen[0]) < .42 * L) & (v[:, 1] > cen[1] + .18 * L) & (v[:, 1] < cen[1] + .55 * L) & (v[:, 2] < punta[2] - .35 * L)
    sopra = v[(np.abs(v[:, 0] - cen[0] - l * .25 * L) < .05 * L) & (np.abs(v[:, 1] - cen[1] - .30 * L) < .05 * L)]
    dentro[l] = len(sopra) and float(np.ptp(sopra[:, 2]) / L)
ok(min(dentro.values()) > .25, f"le narici sono cave: pelle fuori e parete dentro distano {dentro[-1]:.2f} e {dentro[1]:.2f} di naso")
buio = tinta([cen[0] - .25 * L, cen[1] + .30 * L, np.sort(v[(np.abs(v[:, 0] - cen[0] + .25 * L) < .05 * L) & (np.abs(v[:, 1] - cen[1] - .30 * L) < .05 * L), 2])[0]])
ok(buio.max() < 110 and buio[0] >= buio[2], f"in fondo è scuro e rosso: {buio.astype(int).tolist()}")

# ---- la toppa si raccorda, e sotto non resta la pelle vecchia
pel = trimesh.Trimesh(x["Pelle"][0], x["Pelle"][1], process=False)
lati = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
u, quante = np.unique(lati, axis=0, return_counts=True)
orlo = v[np.unique(u[quante == 1])]
vicino = cKDTree(V).query(orlo)[0]
ok(np.percentile(vicino, 95) < .07 * L, f"il bordo della toppa sta sulla pelle di prima (95%: {np.percentile(vicino, 95) / L:.3f} di naso)")
resta = pel.triangles_center
sotto = (np.abs(resta[:, 0] - cen[0]) < .40 * L) & (resta[:, 1] - cen[1] > 0) & (resta[:, 1] - cen[1] < .40 * L) & (resta[:, 2] > cen[2])
ok(sotto.sum() == 0, "le narici dipinte dal motore non ci sono più")

# ---- la foto comanda: ali più larghe, una narice più alta, la testa girata
larghezza = lambda q, **k: rifai(q, **k)[0][2][1]["naso"]["larga"] / L
a, c = larghezza(naso_di()), larghezza(naso_di(grande=1.15))
ok(1.10 < c / a < 1.20, f"un naso più largo del 15% viene più largo ({c / a:.2f})")


def altezze(g):
    v = pezzi(g)["Naso"]
    ma = [y for y in g.j["materials"] if y.get("name") == "Naso"][0]
    om = np.asarray(g.immagine(ma["occlusionTexture"]["index"]))[..., 0]
    o = om[(v[2][:, 1] * om.shape[0]).astype(int).clip(0, om.shape[0] - 1), (v[2][:, 0] * om.shape[1]).astype(int).clip(0, om.shape[1] - 1)]
    k = (o > 60) & (o < 190)                                       # appena dentro all'orlo
    return [float(v[0][k & (np.sign(v[0][:, 0] - cen[0]) == l), 1].mean()) for l in (-1, 1)]


(_, _, _), g0 = rifai(q)
(_, _, _), g1 = rifai(q, alza=.05)
s0, s1 = altezze(g0), altezze(g1)
ok((s1[1] - s0[1]) / L > .015 and abs(s1[0] - s0[0]) / L < .008, f"una narice più alta nella foto viene più alta ({(s1[1] - s0[1]) / L:.3f}, l'altra {(s1[0] - s0[0]) / L:.3f})")
g_ = np.radians(18)
Ry = np.array([[np.cos(g_), 0, np.sin(g_)], [0, 1, 0], [-np.sin(g_), 0, np.cos(g_)]])
Rx = np.array([[1, 0, 0], [0, np.cos(.12), -np.sin(.12)], [0, np.sin(.12), np.cos(.12)]])
X = (q - cen) @ (Rx @ Ry).T
Z = 9 * L                                                          # e da vicino: un selfie
fx = np.stack([600 + X[:, 0] * 1000 / largo / (1 - X[:, 2] / Z), 640 - X[:, 1] * 1000 / largo / (1 - X[:, 2] / Z), -X[:, 2] * 1000 / largo], 1)
cam = N.Camera(q, fx, L)
torna = cam.modello(fx[:468, :2], q[:468, 2])
err = np.linalg.norm(torna - q[:468, :2], axis=1)[s["lm"]] / L
verso = cen + Z * (Rx @ Ry)[2] - cam.c                             # dalla testa alla macchina
storta = float(np.degrees(np.arccos(np.clip(cam.v @ verso / np.linalg.norm(verso), -1, 1))))
ok(storta < 2.5 and np.percentile(err, 95) < .01, f"testa girata di 18 gradi e presa da vicino: il punto di vista si ritrova, a meno di {storta:.1f} gradi, i punti tornano a posto (95%: {np.percentile(err, 95):.4f} di naso)")

(_, _, rap), g2 = rifai(q, ombra=True)
v2 = pezzi(g2)["Naso"]
im2 = np.asarray(g2.immagine([y for y in g2.j["materials"] if y.get("name") == "Naso"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"])).astype(float)
di_qua, di_la = (np.median([im2[int(b * (im2.shape[0] - 1)), int(a * (im2.shape[1] - 1))] for a, b in v2[2][(np.abs(v2[0][:, 0] - cen[0] - l * .25 * L) < .06 * L) & (np.abs(v2[0][:, 1] - cen[1] - .55 * L) < .08 * L)]], 0) for l in (-1, 1))
ok(np.abs(di_qua - di_la).max() < 14 and np.abs(di_la - [199, 148, 122]).max() < 32, f"mezzo naso all'ombra nella foto: la pelle è una sola, {di_qua.astype(int).tolist()} e {di_la.astype(int).tolist()}")


def apertura(g):
    """Quanto è alta, vista di fronte, la bocca delle narici."""
    v = pezzi(g)["Naso"]
    om = np.asarray(g.immagine([y for y in g.j["materials"] if y.get("name") == "Naso"][0]["occlusionTexture"]["index"]))[..., 0]
    o = om[(v[2][:, 1] * om.shape[0]).astype(int).clip(0, om.shape[0] - 1), (v[2][:, 0] * om.shape[1]).astype(int).clip(0, om.shape[1] - 1)]
    return float(np.ptp(v[0][(o > 60) & (o < 190) & (v[0][:, 0] < cen[0]), 1])) / L


(_, _, rap), g3 = rifai(q, narice=(.24, .10, .001, .001))
ok(rap[1]["naso"]["narici"] == ["coperta", "coperta"] and apertura(g3) < .72 * apertura(g0), f"nella foto la punta copre le narici: si chiudono (da {apertura(g0):.2f} a {apertura(g3):.2f} di naso)")

# ---- i triangoli grandi della pelle vecchia si tagliano lungo il bordo della toppa
class Piatto:
    v, f = np.array([[-1., -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]), np.array([[0, 1, 2], [0, 2, 3]])
    n, uv, tinta, parti = np.tile([0., 0, 1], (4, 1)), v[:, :2], None, [({"attributes": {"TEXCOORD_0": 0}, "material": 3}, 0, 2)]


via = np.zeros(2, bool)
(vt, ft, uvt, nt, _, mt), = O.taglia(Piatto, np.eye(3), Piatto.v, via, [(lambda X: np.hypot(X[:, 0], X[:, 1]) / .5 * O.TAGLIO, np.arange(2), .1)])
area = float(np.abs(np.cross(vt[ft][:, 1] - vt[ft][:, 0], vt[ft][:, 2] - vt[ft][:, 0])[:, 2]).sum() / 2)
ok(via.all() and mt == 3 and abs(area - (4 - np.pi / 4)) < .02 and np.hypot(*vt[:, :2].T).min() > .49 and np.allclose(uvt, vt[:, :2]), f"un buco tondo in due triangoli grandi: resta {area:.3f} di {4 - np.pi / 4:.3f}")

# ---- quando non si deve
(si, note, rap), g = rifai(q, avanti=.5)
ok(not note and rap[1]["naso"] == "coperto", "una mascherina gonfia: resta com'era")
(si, note, rap), g = rifai(q, sopra=(150, 176, 205))
ok(not note and rap[1]["naso"] == "coperto nella foto", "una mascherina azzurra nella foto: resta com'era")
storto = q.copy()
storto[s["lm"], :2] = cen[:2] + np.random.default_rng(3).normal(0, .5 * L, (len(s["lm"]), 2))
(si, note, rap), g = rifai(storto, foto=False)
ok(not note and isinstance(rap[1]["naso"], str), f"un naso che non è di persona resta com'era: {rap[1]['naso']}")
(si, note, rap), g = rifai(q, foto=False)
ok(si and "Naso" in pezzi(g) and rap[1]["naso"]["narici"] == ["stampo", "stampo"], "senza foto si usa quello che si vede sul modello")

# ---- con la bocca: ognuno ha la sua pelle
(si, note, rap), g = rifai(q, bocca=True)
x = pezzi(g)
ok(len(note) == 2 and {"Naso", "Labbra"} <= set(x), f"naso e bocca insieme: {note}")
if "Labbra" in x:
    vn, vl = x["Naso"][0], x["Labbra"][0]
    sopra = lambda a, b: cKDTree(b[:, :2]).query(a[:, :2])
    dd, kk = sopra(vl, vn)
    pesta = (dd < .01 * L) & (vl[:, 2] > vn[kk, 2] + .02 * L)
    ok(pesta.mean() < .01, f"la pelle della bocca non passa sopra a quella del naso ({int(pesta.sum())} punti su {len(vl)})")

# ---- chi vuole una superficie sola ritrova il modello di prima
M = O.Modello(g, a_strati=False)
ok(len(M.f) == len(T) and np.allclose(np.sort(M.v[M.f].sum(1), 0), np.sort(V[T].sum(1), 0), atol=1e-2), "senza naso si ritrova il modello com'era")
ok(O.che_cosa((dove / "esce.glb").read_bytes())[:3] == (False, True, True), "si riconosce che cosa c'è già")
print("TUTTO OK" if not errori else f"{len(errori)} ERRORI")
sys.exit(bool(errori))
