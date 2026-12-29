"""La bocca vera (bocca.py), senza motori e senza MediaPipe: la testa è quella dell'app, i punti del viso sono i suoi, la foto è disegnata qui.
python prova/prova_bocca.py"""
import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bocca as B  # noqa: E402
import cv2  # noqa: E402
import occhi as O  # noqa: E402
import trimesh  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

errori = []


def ok(c, m):
    print(("OK   " if c else "ERRORE ") + m, flush=True)
    if not c:
        errori.append(m)


# ---- lo stampo
s = B.stampo()
ok(abs(s["larga"] - 5.07) < .02 and s["parte"].max() == 28, f"stampo: bocca larga {s['larga']:.2f} cm, 28 denti")
F = s["F_fitta"]
lati = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 3]], F[:, [3, 0]]]), 1)
ok(np.unique(lati, axis=0, return_counts=True)[1].max() == 2, f"suddivisa in {len(F)} quadrilateri, nessun lato con più di due facce")
labbra = np.unique(s["anelli"])
scarto = np.linalg.norm((s["fitta"] @ s["P"])[labbra] - s["P"][labbra], axis=1).max()
ok(scarto < .03, f"suddividendo, sulle labbra i punti si spostano al massimo di {scarto * 10:.2f} mm")

# ---- la testa dell'app con la bocca impastata: labbra appiattite e una fascia rosa dipinta
b = (Path(__file__).resolve().parents[2] / "app/src/main/assets/testa/testa.bin").read_bytes()
n = struct.unpack_from("<i", b, 4)[0]
h = json.loads(b[8:8 + n])
P = np.frombuffer(b, "<f4", h["n"] * 3, 8 + n).reshape(-1, 3).astype(float)
T = np.frombuffer(b, "<i4", h["t"] * 3, 8 + n + h["n"] * 12).reshape(-1, 3)
V = np.stack([P[:, 0], P[:, 2], -P[:, 1]], 1)
p = np.full((478, 3), np.nan)
for a, i, *_ in h["landmarks"]:
    p[a] = V[i]
cen = (p[61] + p[291]) / 2
W = float(np.linalg.norm(p[61, :2] - p[291, :2]))


def bocca_finta(p, luce):
    """I punti di una bocca chiusa o aperta di [luce] larghezze, attorno agli angoli della testa."""
    q = p.copy()
    x = np.linspace(-1, 1, 11)
    arco = np.sqrt(np.clip(1 - x ** 2, 0, None))
    cup = np.array([0, .42, .72, .93, 1, .90, 1, .93, .72, .42, 0])
    for t, y, l in ((B.BORDO[1], .17 * cup + luce / 2 * arco, .5), (B.BORDO[-1], -.19 * arco - luce / 2 * arco, .5), (B.RIMA[1], luce / 2 * arco, .44), (B.RIMA[-1], -luce / 2 * arco, .44)):
        for k, i in enumerate(t):
            q[i] = [cen[0] + x[k] * l * W, cen[1] + y[k] * W, cen[2] + .16 * W * arco[k]]
    return q


m = trimesh.Trimesh(V, T, process=False).subdivide().subdivide()
V, T = np.asarray(m.vertices), np.asarray(m.faces)
d = np.hypot((V[:, 0] - cen[0]) / (.62 * W), (V[:, 1] - cen[1]) / (.34 * W))
davanti = V[:, 2] > cen[2] - .35 * W
V = V.copy()
tappo = davanti & (d < 1)
V[tappo, 2] = np.maximum(V[tappo, 2], cen[2] + .10 * W * np.sqrt(1 - d[tappo] ** 2))
lastra = trimesh.creation.icosphere(4, 1.).apply_scale([.60 * W, .33 * W, .12 * W]).apply_translation([cen[0], cen[1], cen[2] - .02 * W])      # chiude la fessura dello stampo
V, T = np.r_[V, lastra.vertices], np.r_[T, lastra.faces + len(V)]
col = np.tile([.78, .58, .48], (len(V), 1))
col[(np.abs(V[:, 1] - cen[1]) < .12 * W) & (np.abs(V[:, 0] - cen[0]) < .45 * W) & (V[:, 2] > cen[2] - .3 * W)] = [.86, .52, .52]
dove = Path(tempfile.mkdtemp())
O.scrivi_colorato(dove / "testa.glb", V, T, col)
largo = float(np.ptp(p[[234, 454], 0]))


def foto_di(q, labbra=(150, 74, 72), denti=True):
    """Una foto disegnata: pelle, labbra di un colore preciso, denti avorio."""
    k = 1000 / largo
    f = np.stack([600 + (q[:, 0] - cen[0]) * k, 700 - (q[:, 1] - cen[1]) * k, -(q[:, 2] - cen[2]) * k], 1)
    im = np.full((1200, 1200, 3), (199, 148, 122), np.uint8)
    poly = lambda t: np.round(np.r_[f[t[1], :2], f[t[-1][-2:0:-1], :2]] * 16).astype(np.int32)
    cv2.fillPoly(im, [poly(B.BORDO)], labbra, cv2.LINE_AA, 4)
    if np.ptp(f[[13, 14], 1]) > 4:
        cv2.fillPoly(im, [poly(B.RIMA)], (236, 226, 204) if denti else (40, 12, 12), cv2.LINE_AA, 4)
    else:
        cv2.polylines(im, [np.round(f[B.RIMA[1], :2] * 16).astype(np.int32)], False, (70, 30, 30), 5, cv2.LINE_AA, 4)
    dove.joinpath("foto.png").write_bytes(cv2.imencode(".png", im[..., ::-1])[1].tobytes())
    return f


class Finto:
    def __init__(self, f):
        self.f = f

    def cerca(self, *a):
        return [self.f] if self.f is not None else []
    __call__ = cerca


def rifai(q, foto=True, avanti=0., **k):
    O.visi_del_modello = lambda M, det: [(np.eye(3), q, largo, {"destro": 9., "sinistro": 9., "bocca": avanti}, q)] if q is not None else []
    (dove / "esce.glb").unlink(missing_ok=True)
    f = foto_di(q, **k) if foto and q is not None else None
    r = O.rifai(dove / "testa.glb", dove / "esce.glb", dove / "foto.png" if f is not None else None, det=Finto(f), strati=False, con_naso=False)
    return r, (O.Glb((dove / "esce.glb").read_bytes()) if (dove / "esce.glb").exists() else None)


def pezzi(g):
    out = {}
    for q, v, f, uv, mat in g.pezzi():
        out[mat.get("name")] = (v, f, uv)
    return out


for q in (33, 263, 10, 152):
    assert np.isfinite(p[q]).all()
p[468:] = p[33]
for i in range(468):                       # i punti che la testa non ha: MediaPipe li dà tutti
    if not np.isfinite(p[i, 0]):
        p[i] = p[cKDTree(p[np.isfinite(p[:, 0])][:, :2]).query(cen[:2])[1]] * 0 + [cen[0] + (i % 21 - 10) * .11 * W, cen[1] + (i // 21 - 11) * .10 * W, cen[2] - .1 * W]

# ---- chiusa
q = bocca_finta(p, 0)
(si, note, rap), g = rifai(q)
ok(si and "Bocca" in note[0] and "denti" not in note[0], f"bocca chiusa: {note}")
x = pezzi(g)
ok(set(x) & {"Labbra", "Denti", "Lingua", "Gengive", "Fondo"} == {"Labbra"}, "da chiusa ci sono solo le labbra")
v, f, uv = x["Labbra"]
ok(np.isfinite(v).all() and uv.min() > -1e-6 and uv.max() < 1 + 1e-6, f"{len(f)} triangoli, nessun numero sbagliato")
im = np.asarray(g.immagine([m for m in g.j["materials"] if m.get("name") == "Labbra"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"]))
c = np.array([cen[0], cen[1] - .10 * W])
i = np.argsort(np.linalg.norm(v[:, :2] - c, axis=1) + (v[:, 2] < cen[2] - .05 * W) * 9e9)[:40]
t = np.median(im[(uv[i, 1] * im.shape[0]).astype(int).clip(0, im.shape[0] - 1), (uv[i, 0] * im.shape[1]).astype(int).clip(0, im.shape[1] - 1)], 0)
ok(np.abs(t - [150, 74, 72]).max() < 34, f"il labbro di sotto ha il colore della foto: {t.astype(int).tolist()}")
prof = v[(np.abs(v[:, 0] - cen[0]) < .02 * W) & (np.abs(v[:, 1] - cen[1]) < .16 * W)]
su, giu, mezzo = (prof[np.abs(prof[:, 1] - cen[1] - y * W) < .015 * W, 2].max() for y in (.08, -.09, 0))
ok(min(su, giu) > mezzo + .015 * W, f"di profilo ci sono due labbra e la rima in mezzo ({(su - mezzo) / W:.3f} e {(giu - mezzo) / W:.3f} di bocca)")

# ---- la toppa si raccorda, e sotto non resta la pelle vecchia
vv, vf = [], []
for q_, v2, f2, uv2, mat in g.pezzi():
    if mat.get("name") == "Pelle":
        pel = trimesh.Trimesh(v2, f2, process=False)
bordo = v[(np.hypot((v[:, 0] - cen[0]) / (.80 * W), (v[:, 1] - cen[1]) / (.42 * W)) > .92)]
vicino = cKDTree(V).query(bordo)[0]
ok(np.percentile(vicino, 95) < .06 * W, f"il bordo della toppa sta sulla pelle di prima (95%: {np.percentile(vicino, 95) / W:.3f} di bocca)")
resta = pel.triangles_center
sotto = (np.abs(resta[:, 0] - cen[0]) < .40 * W) & (np.abs(resta[:, 1] - cen[1]) < .12 * W) & (resta[:, 2] > cen[2])
ok(sotto.sum() == 0, "la bocca dipinta dal motore non c'è più")

# ---- aperta
q = bocca_finta(p, .30)
(si, note, rap), g = rifai(q)
x = pezzi(g)
ok({"Labbra", "Denti", "Gengive", "Lingua", "Fondo"} <= set(x) and "denti" in note[0], f"aperta: {note}")
d, lab = x["Denti"][0], x["Labbra"][0]
ap = (np.abs(d[:, 0] - cen[0]) < .34 * W) & (np.abs(d[:, 1] - cen[1]) < .13 * W)
ok(ap.sum() > 200, "dall'apertura si vedono i denti")
zl = cKDTree(lab[:, :2])
fuori = d[(np.abs(d[:, 0] - cen[0]) < .40 * W) & (np.abs(d[:, 1] - cen[1]) > .19 * W) & (np.abs(d[:, 1] - cen[1]) < .30 * W)]
dist, k = zl.query(fuori[:, :2], 12)
male = (fuori[:, 2] > lab[k, 2].max(1) - .002 * W) & (dist[:, 0] < .02 * W)
ok(male.mean() < .01, f"i denti non bucano le labbra ({int(male.sum())} punti su {len(fuori)})")
fo = x["Fondo"]
ok(np.unique(np.sort(np.concatenate([fo[1][:, [0, 1]], fo[1][:, [1, 2]], fo[1][:, [2, 0]]]), 1), axis=0, return_counts=True)[1].max() == 2 and (fo[0][:, 2] < cen[2] + .3 * W).all(), "dietro c'è il fondo, chiuso")
ok(rap[1]["bocca"]["denti"][0] > .5, "i denti della foto si riconoscono")
(_, _, rap), _ = rifai(q, denti=False)
ok(rap[1]["bocca"]["denti"][0] < .1, "una bocca aperta senza denti in vista non se li inventa bianchi")

# ---- il contorno si corregge: punti sbagliati del 3% tornano sul bordo vero
q = bocca_finta(p, 0)
f = foto_di(q)
im = cv2.imread(str(dove / "foto.png"))[..., ::-1]
storti = f.copy()
for t, dy in ((B.BORDO[1], 9), (B.BORDO[-1], 9)):
    storti[t[1:-1], 1] += dy
a = np.stack([storti[:, 0], -storti[:, 1], -storti[:, 2]], 1)
R = O.raddrizza(a)
(_, f2), _ = B.affina((a @ R.T, storti), im)
prima, dopo = (np.abs(x[B.BORDO[1][2:-2] + B.BORDO[-1][2:-2], 1] - f[B.BORDO[1][2:-2] + B.BORDO[-1][2:-2], 1]).mean() for x in (storti, f2))
ok(dopo < .45 * prima, f"contorno sbagliato di {prima:.1f} pixel, corretto a {dopo:.1f}")

# ---- quando non si deve
(si, note, rap), g = rifai(q, foto=False, avanti=.3)
ok(not note and rap[1]["bocca"] == "coperta", "una mano davanti: resta com'era")
(si, note, rap), g = rifai(q, avanti=.3)
ok(len(note) == 1, "bocca gonfia ma nella foto le labbra si vedono: si rifà")
(si, note, rap), g = rifai(q, avanti=.6)
ok(not note and rap[1]["bocca"] == "coperta", "troppo avanti: resta com'era")
(si, note, rap), g = rifai(q, labbra=(127, 160, 96), denti=False)
ok(not note and rap[1]["bocca"] == "coperta nella foto", "fiori davanti alla bocca nella foto: resta com'era")
# in due, uguali di forma: chi è chi lo dice il posto, e il terzo nella foto non c'è
f1 = foto_di(q)
f2 = f1 + [1500, 0, 0]
chi = O.abbina([(np.eye(3), q + [x, 0, 0], largo) for x in (1.5 * largo, 0, 9 * largo)], [f1, f2])
ok(chi[0][0][1] is f2 and chi[1][0][1] is f1 and chi[2] == (None, True), "in due ognuno prende il suo viso, e una macchia che somiglia a un viso si lascia stare")
# lei china la testa, lui è mezzo nascosto dai fiori (i suoi punti nella foto sono approssimati), e accanto c'è una macchia che somiglia alla foto più di lui, al
# posto giusto ma girata da un'altra parte. Gli stessi numeri in RealMouthTest.kt
gira = lambda g: np.array([[np.cos(g), np.sin(g), 0], [-np.sin(g), np.cos(g), 0], [0, 0, 1]])
volta = lambda g: np.array([[np.cos(g), 0, np.sin(g)], [0, 1, 0], [-np.sin(g), 0, np.cos(g)]])
medio = q[:468].mean(0)
onda = lambda x, y, n: x + np.c_[0 * y, 0 * y, .35 * n * np.sin(y / 60)]          # quanto sono approssimati, in pixel
viso = lambda R, c, n=0.: (R, onda((q - medio) * 1000 / largo, -(q - medio)[:, 1] * 1000 / largo, -1000 * n) * largo / 1000 + R @ np.array(c) * largo, largo)
lato = float(np.ptp(f1[:468, :2], axis=0).max())
lei = f1.copy()
c = f1[:468, :2].mean(0)
lei[:, :2] = (f1[:, :2] - c) @ gira(np.radians(50))[:2, :2] + c
lui = (onda(f1, f1[:, 1] - c[1], 1000) + [1.5 * lato, 0, 0]).astype(f1.dtype)
chi = O.abbina([viso(volta(np.radians(95)), [1.5, 0, 1.64], .5), viso(gira(np.radians(-50)), [0, 0, 0]), viso(np.eye(3), [1.5, 0, 0])], [lei, lui])
ok(chi[1][0] is not None and chi[1][0][1] is lei, "in due, lei con la testa china: è lei")
ok(chi[2][0] is not None and chi[2][0][1] is lui, "lui mezzo nascosto dai fiori: è lui")
ok(chi[0] == (None, True), "il viso finto non è nessuno")
ok(rifai(None)[0][2][-1]["esito"] == "nessun viso sul modello", "senza visi non si fa niente")
(si, note, _), g = rifai(q, foto=False)
ok(si and "Labbra" in pezzi(g), "senza foto si usa quello che si vede sul modello")

# ---- chi vuole una superficie sola ritrova il modello di prima
M = O.Modello(g, a_strati=False)
ok(len(M.f) == len(T) and np.allclose(np.sort(M.v[M.f].sum(1), 0), np.sort(V[T].sum(1), 0), atol=1e-2), "senza bocca si ritrova il modello com'era")
ok(O.che_cosa((dove / "esce.glb").read_bytes())[:3] == (False, True, False), "si riconosce che cosa c'è già")
print("TUTTO OK" if not errori else f"{len(errori)} ERRORI")
sys.exit(bool(errori))
