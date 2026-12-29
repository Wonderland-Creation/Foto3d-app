"""La fisionomia e i punti del viso (fisionomia.py), senza motori e senza MediaPipe: il modello è un viso medio impastato, la foto è un'altra persona di cui si sa
la forma. python prova/prova_fisionomia.py"""
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import fisionomia as F  # noqa: E402
import occhi as O  # noqa: E402
import trimesh  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

errori = []


def ok(c, m):
    print(("OK   " if c else "ERRORE ") + m, flush=True)
    if not c:
        errori.append(m)


# ---- lo stampo
s = F.stampo()
media, W = s["media"], s["larga"]
modi = s["modi_d"]
ok(len(media) > 900 and modi.shape[0] == 48 and 12 < W < 16, f"stampo: {len(media)} punti, {modi.shape[0]} modi, viso largo {W:.1f} cm")
pari = media[468:] * [-1, 1, 1]
ok(np.median(cKDTree(media[468:]).query(pari)[0]) < .5 and (np.diff([media[k, 1] for k in (152, 17, 0, 2, 4, 168, 9, 10)]) > 0).all(), "stampo: simmetrico, e dal mento alla fronte i punti sono in fila")
ok(set(sum(F.PUNTI.values(), ())) <= set(range(468)), f"{sum(map(len, F.PUNTI.values()))} punti anatomici")
copia = Path(__file__).resolve().parents[2] / "app/src/main/assets/viso/viso.bin"
ok(not copia.exists() or copia.read_bytes() == F.FILE.read_bytes(), "assets/viso/viso.bin è una copia di server/viso.bin")

# ---- il modello del motore: il viso medio, sfocato come fanno i motori, su una lastra chiusa. Gli stessi numeri in FaceShapeTest.kt
PASSO, NX, NY = .2, 101, 131
gx, gy = np.meshgrid((np.arange(NX) - 50) * PASSO, (np.arange(NY) - 65) * PASSO + 1)
g = np.stack([gx, gy], -1).reshape(-1, 2)
d2 = ((g[:, None] - media[None, :, :2]) ** 2).sum(2)
k = np.exp(-d2 / (2 * .35 ** 2)) + 1e-9 * np.exp(-d2 / 18)
z = (k * media[:, 2]).sum(1) / k.sum(1)
bordo = np.clip((np.sqrt(d2.min(1)) - .6) / 2, 0, 1)
z = z - 9 * bordo ** 2
V = np.r_[np.c_[g, z], np.c_[g, np.full(len(g), z.min() - 2)]]
c = np.arange(NX * NY).reshape(NY, NX)
q = np.stack([c[:-1, :-1], c[:-1, 1:], c[1:, 1:], c[1:, :-1]], -1).reshape(-1, 4)
N = NX * NY
giro = np.r_[c[0], c[1:, -1], c[-1, -2::-1], c[-2:0:-1, 0]]
g2 = np.roll(giro, -1)
T = np.r_[q[:, [0, 1, 2]], q[:, [0, 2, 3]], q[:, [2, 1, 0]] + N, q[:, [3, 2, 0]] + N, np.c_[giro, giro + N, g2], np.c_[g2, giro + N, g2 + N]]
K = np.array([int(np.argmin((g[:, 0] - a) ** 2 + (g[:, 1] - b) ** 2)) for a, b in media[:468, :2]])      # i 468 punti sono vertici: si ritrovano sempre
ok(trimesh.Trimesh(V, T, process=False).is_watertight, f"il modello di prova è chiuso ({len(T)} triangoli)")

# ---- la persona della foto: un'altra forma, girata, vista da vicino
VOGLIA = {0: 1.2, 1: -1.1, 2: .9, 3: 1.0, 5: -.8}


def persona(quanto=1.):
    return media + sum(quanto * a * modi[i] for i, a in VOGLIA.items())


def foto(X, gradi=(-6., 12., 4.), vicina=.2, S=1000):
    R = F.ruota(np.radians(gradi))
    w = (X - X.mean(0)) @ R.T
    k = 1 / (1 - w[:, 2] * vicina / W)
    return np.c_[S / 2 + w[:, 0] * k * .42 * S / W, S / 2 - w[:, 1] * k * .42 * S / W, -w[:, 2] * .42 * S / W]


VISTE = [0]


def finta(M, w, cam, f, det, S=900):
    VISTE[0] += 1
    return cam.vista(w[K]), None, None


F.come_nella_foto = finta


def lontani(v, X):
    """Quanto la superficie sta lontana dalla forma vera, in millimetri, tolta la posa."""
    k, R, t = F.sovrapponi(v[K][s["fermi"].astype(int)], X[s["fermi"].astype(int)])
    dentro = 468 + np.flatnonzero(s["interno"] > 150)
    P = k * v[:N] @ R.T + t
    q = T[T.max(1) < N]
    n = O.normali(P, q)
    vicino = cKDTree(P).query(X[dentro])[1]
    return 10 * float(np.abs(((X[dentro] - P[vicino]) * n[vicino]).sum(1)).mean())


class Finto:
    def __init__(self, f):
        self.f = f

    def cerca(self, *a):
        return [self.f] if self.f is not None else []
    __call__ = cerca


dove = Path(tempfile.mkdtemp())
col = np.tile([.78, .58, .48], (len(V), 1))
SC = .01                                        # il GLB è in metri
O.scrivi_colorato(dove / "viso.glb", V * SC, T, col)
Image.new("RGB", (1000, 1000), (199, 148, 122)).save(dove / "foto.png")
M = O.Modello(O.Glb((dove / "viso.glb").read_bytes()))
ok(np.allclose(M.v, V * SC, atol=1e-6), "il GLB si rilegge com'era")
Rt = F.ruota(np.radians([0, 3, 0]))              # la testa sul modello è girata di un filo

X = persona()
f = foto(X)
sf = F.forma(f)
e0, e1 = (float(np.linalg.norm((lambda k, R, t: k * a @ R.T + t)(*F.sovrapponi(a[s["fermi"].astype(int)], X[s["fermi"].astype(int)])) - X, axis=1).mean() * 10) for a in (media, sf))
ok(e1 < .5 * e0, f"dai punti della foto alla forma: {e1:.1f} mm dalla persona vera (il viso medio {e0:.1f})")
cam = F.Macchina(X[:468], f[:468])
ok(cam.resto < 1e-3 and np.abs(np.degrees(cam.p[:3]) - [-6, 12, 4]).max() < .6 and abs(cam.p[6] - .2) < .03, f"la macchina della foto si ritrova: {np.degrees(cam.p[:3]).round(1)} gradi, vicina {cam.p[6]:.2f}")
ok(np.allclose(cam.torna(cam.vista(X)), X, atol=1e-9), "andata e ritorno dalla macchina")

p = M.v[K] @ Rt.T
M2, rap, porta = F.correggi(M, Rt, p, f, None)
ok(M2 is not None and rap["profondita"] and rap["dopo"] < .55 * rap["prima"], f"i punti si avvicinano alla foto: {rap['prima']:.4f} -> {rap['dopo']:.4f} larghezze di viso")
a, b = lontani(M.v / SC, X), lontani(M2.v / SC, X)
ok(b < .72 * a, f"e la superficie alla persona vera: {a:.2f} -> {b:.2f} mm")
print("     ", {k: v for k, v in rap["misure"].items()})
print("     ", ", ".join(F.parole(rap["misure"], 6)))
meglio = [k for k, (x, y, t) in rap["misure"].items() if abs(y - t) < abs(x - t) + .004]
ok(len(meglio) >= 10, f"{len(meglio)} proporzioni su {len(rap['misure'])} più vicine alla foto (o già giuste)")
m2 = trimesh.Trimesh(M2.v, M2.f, process=False)
ok(M2.f is M.f and m2.is_watertight and m2.volume > 0 and F.rovesciati(M.v, M2.v, M.f) < .002, "stessi triangoli, chiuso, nessuna piega")
via = np.array([[0, -2 * W, 0], [0, 2.2 * W, 0], [2 * W, 0, 0], [0, 0, -5 * W]]) * SC
ok(np.array_equal(porta(via), (via @ Rt.T) @ Rt) and np.abs(M2.v - M.v).max() < .25 * W * SC, "lontano dal viso non si muove niente")
ok(np.allclose(porta(M.v[K]), M2.v[K], atol=1e-9), "un punto qualsiasi si porta dietro allo stesso modo")
no = np.linalg.norm(M2.n, axis=1)
n2 = O.normali(M2.v, M2.f)
ok(np.allclose(no, 1, atol=1e-6) and np.median((M2.n * n2).sum(1)) > .999, "le normali girano con la pelle")

# ---- stessa persona: non c'è niente da correggere
f0 = foto(V[K])
M3, r3, _ = F.correggi(M, Rt, p, np.r_[f0, f0[:10]], None)
ok(M3 is None or np.median(np.abs(M3.v - M.v)[:N].max(1)) < .01 * W * SC and np.abs(M3.v - M.v).max() < .08 * W * SC, f"un viso già giusto resta quasi com'è ({r3 if M3 is None else round(float(np.median(np.abs(M3.v - M.v)[:N].max(1)) / SC / W), 4)})")

# ---- un cartone: si va solo di lato
strano = X.copy()
occhi = [33, 133, 159, 145, 263, 362, 386, 374, 160, 158, 153, 144, 385, 387, 373, 380]
strano[:, 0] *= 1 + .5 * np.exp(-((strano[:, 1] - X[17, 1]) / 2) ** 2)
strano[:468, 1] += np.where(np.isin(np.arange(468), occhi), 2.6 * np.sign(X[:468, 1] - X[33, 1]), 0) - 2.5 * np.exp(-((X[:468, 1] - X[152, 1]) / 2.5) ** 2)
M4, r4, _ = F.correggi(M, Rt, p, foto(strano), None)
ok(M4 is None or r4["forma"] > F.STRANA and not r4["profondita"], f"un viso da cartone non detta la profondità ({r4 if M4 is None else {k: r4[k] for k in ('forma', 'profondita')}})")

# ---- quello che copre il viso non si schiaccia: una mano davanti alla bocca, nel modello
mano = M.v.copy()
mano[:N, 2] += 1.5 * SC * np.exp(-((np.linalg.norm(V[:N, :2] - X[13, :2], axis=1) / 2.2) ** 4))
Mm = F.spostato(M, mano)
giu = lambda av: (lambda m: float((mano[K[13]] - m.v[K[13]])[2] / SC))(F.correggi(Mm, Rt, mano[K] @ Rt.T, f, None, av)[0])
coperta, libera = giu(dict(bocca=.5)), giu({})
ok(coperta < .6 * libera and libera > .5, f"una mano sulla bocca resta dov'è: si sposta di {coperta:.2f} cm, se fosse pelle di {libera:.2f}")

# ---- i punti non si vedono, o non migliora: resta com'era
ok(F.correggi(M, Rt, np.where(np.arange(468)[:, None] % 2, p, np.nan), f, None)[0] is None, "con mezzo viso nascosto non si tocca niente")
F.come_nella_foto = lambda *a: None
ok(F.correggi(M, Rt, p, f, None)[1].startswith("dal lato della foto"), "se da lì non si vede un viso non si tocca niente")
F.come_nella_foto = finta

# ---- tutto il giro: il GLB con i punti e le misure
O.visi_del_modello = lambda M, det: [(Rt, np.r_[M.v[K] @ Rt.T, M.v[K[:10]] @ Rt.T], W * SC, {"destro": 0., "sinistro": 0., "bocca": 0., "naso": 0.}, np.r_[M.v[K] @ Rt.T, M.v[K[:10]] @ Rt.T])]
O.di_fronte = lambda M, det, R, c, w: O.visi_del_modello(M, det)[0]
f478 = np.r_[f[:468], f[:10]]


def uguali(a, b):                              # facce.py divide i vertici sugli spigoli vivi: si confrontano i triangoli
    return len(a.f) == len(b.f) and np.abs(a.v[a.f] - b.v[b.f]).max() < 3e-6


def rifai(entra="viso.glb", con=True, foto=True, occhi=False):
    (dove / "esce.glb").unlink(missing_ok=True)
    r = O.rifai(dove / entra, dove / "esce.glb", dove / "foto.png" if foto else None, det=Finto(f478), strati=occhi, con_bocca=False, con_naso=False, con_forma=con)
    return r, ((dove / "esce.glb").read_bytes() if (dove / "esce.glb").exists() else None)


(si, note, rap), dati = rifai()
g = O.Glb(dati)
x = g.j["scenes"][0]["extras"][F.SEGNO]
ok(si and note[0].startswith("Fisionomia corretta sui punti della foto"), note[0])
ok(len(x) == 1 and len(x[0]["punti"]) == sum(map(len, F.PUNTI.values())) and len(x[0]["misure"]) == len(F.MISURE) and set(x[0]["prima_dopo_foto"]) == set(F.MISURE), f"nel GLB: {len(x[0]['punti'])} punti e {len(x[0]['misure'])} misure")
M6 = O.Modello(g)
ok(max(np.abs(M6.v - v).max(1).min() for v in x[0]["punti"].values()) < 2e-6, "i punti stanno sulla pelle del modello scritto")
mt = trimesh.load(dove / "esce.glb", force="mesh")
mt.merge_vertices(merge_norm=True, merge_tex=True)
ok(mt.is_watertight and uguali(M6, M2), "il GLB nuovo è chiuso, con gli stessi triangoli")
ok(O.gia_fatti(dati), "una seconda volta non si rifà")

(si, note, _), dati = rifai(con=False)
ok(not any("Fisionomia" in n for n in note) and (dati is None or uguali(O.Modello(O.Glb(dati)), M)), "spenta: la forma resta quella del motore")
(si, note, _), dati = rifai(foto=False)
ok(not any("Fisionomia" in n for n in note), "senza foto anche")

# ---- quello che c'è davanti agli occhi si giudica prima della correzione: dopo stanno più avanti, e sembrerebbero dietro a un paio di occhiali
vista_dopo = O.di_fronte
O.di_fronte = lambda *a: (lambda v: (*v[:3], dict(v[3], sinistro=.3), v[4]))(vista_dopo(*a))
g = O.Glb((dove / "viso.glb").read_bytes())
Mg = O.Modello(g)
v0 = O.visi_del_modello(Mg, None)
_, v1, _, fatte = O.la_forma(g, Mg, v0, [((f478, f478), False)], None, lambda *a: None, True)
O.di_fronte = vista_dopo
ok(len(fatte) == 1 and v1[0][3]["sinistro"] == 0, "gli occhi venuti in avanti non diventano occhiali")

# ---- in due, uno accanto all'altro: ognuno prende la forma del suo viso nella foto, e l'ordine non conta
DUE = np.r_[V, V + [21, 0, 0]] * SC
O.scrivi_colorato(dove / "due.glb", DUE, np.r_[T, T + len(V)], np.r_[col, col])
KK = [K, K + len(V)]
di_chi = lambda c: int(c[0] > 10.5 * SC)
viso_di = lambda m, i: (np.eye(3), np.r_[m.v[KK[i]], m.v[KK[i][:10]]], W * SC, {"destro": 0., "sinistro": 0., "bocca": 0., "naso": 0.}, np.r_[m.v[KK[i]], m.v[KK[i][:10]]])
O.di_fronte = lambda m, det, R, c, w: viso_di(m, di_chi(c))
F.come_nella_foto = lambda M, w, cam, f, det, S=900: (cam.vista(w[KK[di_chi(cam.c)]]), None, None)
altra = foto(media + 1.2 * modi[0] - 1.1 * modi[1] + .9 * modi[2] - 1.0 * modi[3], (4., -9., 0.))
altra = np.r_[altra[:468], altra[:10]]
insieme = []
for o in ((0, 1), (1, 0)):
    g = O.Glb((dove / "due.glb").read_bytes())
    Mg = O.Modello(g)
    insieme.append(O.la_forma(g, Mg, [viso_di(Mg, i) for i in o], [(((f478, altra)[i],) * 2, False) for i in o], None, lambda *a: None, True))
O.di_fronte, F.come_nella_foto = vista_dopo, finta
v2, schede2 = insieme[0][0].v, insieme[0][2]
ok(all(x["prima_dopo_foto"] for x in schede2) and max(x["esito"]["dopo"] / x["esito"]["prima"] for x in schede2) < .6, "in due: " + ", ".join(f"{x['esito']['prima']:.4f} -> {x['esito']['dopo']:.4f}" for x in schede2))
ok(np.abs(insieme[1][0].v - v2).max() < .02 * W * SC and np.abs((v2[len(V):] - DUE[len(V):]) - (v2[:len(V)] - DUE[:len(V)])).max() > .01 * W * SC, "ognuno la sua forma, in qualunque ordine")

# ---- un pezzo girato e ingrandito nel file: il posto e le normali restano giusti
g = O.Glb((dove / "viso.glb").read_bytes())
G = F.ruota(np.radians([20, 0, 90]))
for n in g.j["nodes"]:
    n.pop("matrix", None)
    if "mesh" in n:
        A = np.eye(4)
        A[:3, :3] = 2 * G
        n["matrix"] = A.T.ravel().tolist()
q0 = g.j["meshes"][0]["primitives"][0]
q0["attributes"]["POSITION"] = g.accessorio((V * SC @ G / 2).astype("<f4"), "VEC3", 5126, 34962, True)
q0["attributes"]["NORMAL"] = g.accessorio((O.normali(V, T) @ G).astype("<f4"), "VEC3", 5126, 34962)
(dove / "girato.glb").write_bytes(g.dati())
(si, note, _), dati = rifai("girato.glb")
g = O.Glb(dati)
M7 = O.Modello(g)
q0 = g.j["meshes"][0]["primitives"][0]
nw = g.leggi(q0["attributes"]["NORMAL"]) @ G.T
ok(uguali(M7, M2) and np.median((nw * O.normali(M7.v, M7.f)).sum(1)) > .999, "un pezzo girato nel file si corregge allo stesso modo")

print(f"\n{len(errori)} errori" if errori else "\ntutto a posto")
sys.exit(1 if errori else 0)
