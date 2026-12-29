"""Orecchie vere (orecchie.py) e capelli, barba e baffi a ciocche (peli.py), senza motori: la testa è un ovale con due gobbe al posto delle orecchie, i punti del
viso sono quelli dello stampo, la rete dei capelli è finta. python prova/prova_peli.py"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import fisionomia as F  # noqa: E402
import occhi as O  # noqa: E402
import orecchie as E  # noqa: E402
import peli as C  # noqa: E402
import trimesh  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

errori = []


def ok(c, m):
    print(("OK   " if c else "ERRORE ") + m, flush=True)
    if not c:
        errori.append(m)


# ---- lo stampo
s = E.stampo()
lati = np.sort(np.concatenate([s["T"][:, [0, 1]], s["T"][:, [1, 2]], s["T"][:, [2, 0]]]), 1)
ok(np.unique(lati, axis=0, return_counts=True)[1].max() == 2, f"stampo: {len(s['T'])} triangoli, nessun lato con più di due")
ok(5 < np.ptp(s["P"][s["P"][:, 2] > .3, 1]) < 6.5 and 1.4 < s["P"][:, 2].max() < 2.2, "alto 5-6,5 cm, sporge 1,4-2,2 cm")
ok(s["ao"].min() < .35 and s["ao"][s["e"] > .5].mean() > .7, "la conca è in ombra, la pelle attorno no")

# ---- una testa: i punti del viso dello stampo, un ovale che ci passa vicino, due gobbe diverse
P = F.stampo()["media"][:468].copy()
m = trimesh.creation.icosphere(6)
V = np.asarray(m.vertices) * [7.45, 12., 9.6] + [0, 1.2, .3]
dove = {"destro": E.Posto((.3, -.2), .95, 1.05, .10), "sinistro": E.Posto((-.4, .3), 1.05, .92, -.08)}
for lato, segno in (("destro", -1), ("sinistro", 1)):
    X = np.c_[-V[:, 2], V[:, 1]] - s["cen"]
    q = dove[lato].torna(X)
    d, i = cKDTree(s["sagoma"][:, :2]).query(q)
    alto = np.where((d < .5) & (V[:, 0] * segno > 3), s["sagoma"][i, 2], 0)
    V[:, 0] += segno * alto
pelle, nero = np.array([.80, .58, .47]), np.array([.13, .09, .07])
su = (V[:, 1] > 6.5 - .55 * np.clip(-V[:, 2], 0, 9)) & (V[:, 2] < 8.6)
barba = (V[:, 1] < -3.2) & (V[:, 2] > 2)
baffi = (V[:, 1] < -1.0) & (V[:, 2] > 5) & (np.abs(V[:, 0]) < 3.4)
righe = 1 + .35 * np.sin(V[:, 0] * 9)[:, None]
col = np.where((su | barba | baffi)[:, None], nero * righe, pelle)
cart = Path(tempfile.mkdtemp())
Fa = np.asarray(m.faces)
O.scrivi_colorato(cart / "testa.glb", V, Fa, np.clip(col, 0, 1))
av = V[V[:, 2] > 1]
p = av[cKDTree(av).query(P + [0, 0, 1.5])[1]]                # i punti del viso, sulla superficie


def rete(im):
    """Capelli = quello che è scuro nella metà di sopra di quello che si vede."""
    c = (im.mean(2) < 90).astype(float)
    j = np.flatnonzero((im.mean(2) < 254).any(1))
    c[int(j[0] + .42 * np.ptp(j)):] = 0
    return c


g = O.Glb((cart / "testa.glb").read_bytes())
M = O.Modello(g)
R = np.eye(3)
T = C.Testa(M, M.v, p, rete)
via, zone = np.zeros(len(M.f), bool), []
fatte = E.tutte(g, M, M.v, R, p, "", lambda P: T.capello(P, "H"))
for lato, (r, tolti, taglio, di) in fatte.items():
    ok(tolti is not None, f"orecchio {lato}: {r}")
    if tolti is None:
        continue
    via[tolti] = True
    zone.append(di)
    vero = dove[lato]
    n = next(n for n in g.j["nodes"] if n["name"] == f"Orecchio {lato}")
    W = g.leggi(g.j["meshes"][n["mesh"]]["primitives"][0]["attributes"]["POSITION"]).astype(float)
    segno = -1 if lato == "destro" else 1
    alto = W[W[:, 0] * segno > np.percentile(W[:, 0] * segno, 80)]
    c = np.c_[-alto[:, 2], alto[:, 1]].mean(0) - s["cen"]
    a = s["P"][s["P"][:, 2] > np.percentile(s["P"][:, 2], 80)]
    ok(np.linalg.norm(c - vero.va(a).mean(0)) < .6, f"{lato}: sta sulla gobba (scarto {np.linalg.norm(c - vero.va(a).mean(0)):.2f} cm)")
    x = alto[:, 1].std() / vero.va(a)[:, 1].std()
    ok(abs(x - 1) < .15 and abs(r["gradi"] - np.degrees(vero.a)) < 12, f"{lato}: altezza e inclinazione sono quelle della gobba ({x:.2f}, {r['gradi']:.0f} gradi)")
    t = W[g.leggi(g.j["meshes"][n["mesh"]]["primitives"][0]["indices"]).astype(int).reshape(-1, 3)]
    ok((np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, 0] * segno).sum() > 0, f"{lato}: guarda in fuori")
rap = C.metti(g, T, R, "", zone)
ok("capelli" in rap and rap["capelli"]["ciocche"] > 900 and not rap["capelli"]["lunghi"], f"capelli corti a ciocche: {rap.get('capelli')}")
ok("barba" in rap and "baffi" in rap, f"barba e baffi, pezzi a parte: {rap.get('barba')} {rap.get('baffi')}")
for nome in ("Capelli", "Barba", "Baffi"):
    n = next((n for n in g.j["nodes"] if n["name"] == nome), None)
    if n is None:
        continue
    q = g.j["meshes"][n["mesh"]]["primitives"][0]["attributes"]
    W, N = g.leggi(q["POSITION"]).astype(float), g.leggi(q["NORMAL"]).copy()
    d = cKDTree(V).query(W)[0]
    ok(np.isfinite(W).all() and np.percentile(d, 99) < 1.3, f"{nome}: attaccati alla testa (99% entro {np.percentile(d, 99):.2f} cm)")
    if nome == "Capelli":
        ok((W[:, 1] < p[152, 1]).mean() < .01, "niente capelli sotto il mento")
        G = W.reshape(-1, 2 * 8, 3)
        ok((G[:, -1, 1] < G[:, 0, 1]).mean() > .7, "i capelli scendono dal vortice")
    else:
        ok((T.fuori_labbra(W[::12]) > .02).mean() > .97, f"{nome}: le labbra restano libere")
# ---- la foto decide se la barba c'è: guance lisce e mento liscio = rasato
f = np.c_[P[:, 0] * 30 + 300, 300 - P[:, 1] * 30, np.zeros(468)]
im = np.full((640, 640, 3), 190, np.uint8)
im[...] = (np.random.default_rng(0).normal(0, 5, (640, 640, 1)) + [200, 150, 125]).clip(0, 255)
liscio = C.barba_nella_foto(f, im)
im[400:] = (np.random.default_rng(0).normal(0, 55, (240, 640, 1)) + 110).clip(0, 255)
ruvido = C.barba_nella_foto(f, im)
ok(liscio[0] < C.RASATO < ruvido[0], f"la foto distingue un mento rasato da uno con la barba ({liscio[0]:.1f}, {ruvido[0]:.1f})")
T.nella_foto = liscio
ok(not {"barba", "baffi"} & set(C.metti(g, T, R, " 2", zone)), "rasato nella foto: niente barba, anche se il modello è scuro")
ok(C.naturale(np.array([[.6, .02, .02], [.02, .4, .05], [.35, .10, .03], [.02, .015, .012], [.8, .78, .75]])).round().tolist() == [0, 0, 1, 1, 1], "cappello rosso e verde no; rosso naturale, nero e bianco sì")
g.togli(M.parti[0][0], via, Fa)
(cart / "esce.glb").write_bytes(g.dati())
ok(O.che_cosa((cart / "esce.glb").read_bytes()) == (False, False, False, True, True), "si riconosce che cosa c'è già")
ok(len(O.Modello(O.Glb((cart / "esce.glb").read_bytes()), a_strati=False).f) == len(Fa), "senza i pezzi nuovi torna il modello di prima, intero")
print("TUTTO BENE" if not errori else f"{len(errori)} ERRORI: " + "; ".join(errori))
sys.exit(bool(errori))
