"""Occhi a strati, ciglia e sopracciglia (occhi.py) e normali sbagliate (facce.py), senza motori e senza MediaPipe: la testa è quella dell'app, i punti del
viso sono i suoi. python prova/prova_occhi.py"""
import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import facce  # noqa: E402
import occhi as O  # noqa: E402
import trimesh  # noqa: E402

errori = []


def ok(c, m):
    print(("OK   " if c else "ERRORE ") + m, flush=True)
    if not c:
        errori.append(m)


# ---- la testa dell'app, con gli occhi impastati (due sfere) e le sopracciglia dipinte
b = (Path(__file__).resolve().parents[2] / "app/src/main/assets/testa/testa.bin").read_bytes()
n = struct.unpack_from("<i", b, 4)[0]
h = json.loads(b[8:8 + n])
P = np.frombuffer(b, "<f4", h["n"] * 3, 8 + n).reshape(-1, 3).astype(float)
F = np.frombuffer(b, "<i4", h["t"] * 3, 8 + n + h["n"] * 12).reshape(-1, 3)
V = np.stack([P[:, 0], P[:, 2], -P[:, 1]], 1)
p = np.full((478, 3), np.nan)
for a, i, *_ in h["landmarks"]:
    p[a] = V[i]
for tav in (O.SU, O.GIU, O.CIGLIO, O.SOTTO):          # il lato sinistro ha meno punti: si specchia; quelli che mancano stanno a metà fra i vicini
    for x, y in zip(tav["destro"], tav["sinistro"]):
        if np.isfinite(p[x, 0]):
            p[y] = p[x] * [-1, 1, 1]
    for l in tav:
        q = p[list(tav[l])]
        k = np.isfinite(q[:, 0])
        p[list(tav[l])] = np.stack([np.interp(np.arange(len(q)), np.arange(len(q))[k], q[k, c]) for c in range(3)], 1)
centri = {}
for l, i in O.IRIDE.items():
    c = (p[O.SU[l]].mean(0) + p[O.GIU[l]].mean(0)) / 2
    centri[l] = c
    p[i] = c
    p[i + 1:i + 5] = c + 5.6 * np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]])
m = trimesh.Trimesh(V, F, process=False).subdivide().subdivide()
m = trimesh.util.concatenate([m] + [trimesh.creation.icosphere(4, 12.3).apply_translation([c[0], c[1], 126.5]) for c in centri.values()])
V, F = np.asarray(m.vertices), np.asarray(m.faces)
col = np.tile([.78, .58, .48], (len(V), 1))
from scipy.spatial import cKDTree  # noqa: E402
for l in O.CIGLIO:
    asse = (p[list(O.CIGLIO[l])] + p[list(O.SOTTO[l])]) / 2
    asse = np.stack([np.interp(np.linspace(0, 4, 60), range(5), asse[:, c]) for c in range(3)], 1)
    col[(cKDTree(asse[:, :2]).query(V[:, :2])[0] < 4.5) & (V[:, 2] > 60)] = [.16, .11, .08]
dove = Path(tempfile.mkdtemp())
O.scrivi_colorato(dove / "testa.glb", V, F, col)
largo = float(np.ptp(p[[234, 454], 0]))
visi = [(np.eye(3), p, largo, {"destro": 0., "sinistro": 0.}, p)]


class Finto:
    def cerca(self, *a):
        return []
    __call__ = cerca


def rifai(v, da="testa.glb", **k):
    O.visi_del_modello = lambda M, det: v
    (dove / "esce.glb").unlink(missing_ok=True)
    return O.rifai(dove / da, dove / "esce.glb", det=Finto(), con_bocca=False, con_naso=False, **k)


# ---- il giro normale
si, note, rap = rifai(visi)
ok(si and "2" in note[0] and "sopracciglia" in note[0], f"due occhi rifatti: {note}")
dati = (dove / "esce.glb").read_bytes()
g = O.Glb(dati)
nomi = {k["name"] for k in g.j["nodes"]}
ok({f"{x} {l}" for l in O.SU for x in ("Palpebre", "Occhio", "Pupilla", "Cornea", "Lacrima", "Ciglia", "Sopracciglio")} <= nomi, "ci sono tutti i pezzi")
M = O.Modello(g)
ok(np.isfinite(M.v).all() and M.f.max() < len(M.v), "nessun numero sbagliato")
per = {k["name"]: k for k in g.j["nodes"]}
pz = {}
for q, v, f, uv, mat in g.pezzi():
    pz.setdefault(mat["name"], []).append((v, f))
for l, c in centri.items():
    L = np.linalg.norm(p[O.SU[l][0], :2] - p[O.SU[l][-1], :2])
    bulbo = min((v for v, _ in pz["Bulbo"]), key=lambda v: abs(v[:, 0].mean() - c[0]))
    pelle = min(pz["Pelle occhi"], key=lambda x: abs(x[0][:, 0].mean() - c[0]))
    r = trimesh.Trimesh(*pelle, process=False)
    # il bulbo sta dietro la pelle dappertutto tranne che nell'apertura
    d, i = cKDTree(pelle[0][:, :2]).query(bulbo[:, :2])
    fuori = (d < .02 * L) & (bulbo[:, 2] > pelle[0][i, 2] + .002 * L)
    C = O.contorno(p[O.SU[l], :2], p[O.GIU[l], :2])
    male = fuori & ~O.dentro_a(C, bulbo[:, 0], bulbo[:, 1]) & (cKDTree(C).query(bulbo[:, :2])[0] > .03 * L)
    ok(fuori.sum() > 50 and not male.any(), f"occhio {l}: il bulbo si vede solo dall'apertura ({int(fuori.sum())} punti)")
    so = min((v for v, _ in pz["Sopracciglia"]), key=lambda v: abs(v[:, 0].mean() - c[0]))
    ok(not O.dentro_a(C, so[:, 0], so[:, 1]).any() and so[:, 1].mean() > c[1] + .25 * L, f"sopracciglio {l}: sta sopra l'occhio ({len(so) // 28} peli)")

# ---- chi vuole una superficie sola ritrova il modello di prima
def saldato(v, f):
    """Coi vertici nello stesso punto uniti."""
    u, i = np.unique(np.round(v, 3), axis=0, return_inverse=True)
    return trimesh.Trimesh(u, i.reshape(-1)[f], process=False)


def stessa_forma(M, v, f):
    """[M] è la superficie (v, f): ne ha tutti i vertici, la stessa area, e non è scucita da nessuna parte. Attorno agli occhi i triangoli sono di più."""
    a, b, aperti = saldato(M.v, M.f), saldato(v, f), lambda m: len(trimesh.grouping.group_rows(np.sort(m.edges, 1), 1))
    return cKDTree(M.v).query(v[np.unique(f)])[0].max() < 2e-3 and abs(a.area / b.area - 1) < 2e-3 and aperti(a) <= aperti(b)


def colori_davanti(M, x, y):
    """Il colore della superficie davanti nei punti (x, y)."""
    z, t, pe = O.davanti(M, M.v, np.flatnonzero(np.abs(M.v[M.f].mean(1)[:, :2] - [np.mean(x), np.mean(y)]).max(1) < 40), np.array([np.min(x), np.min(y)]), .5, 41)
    i, j = ((np.asarray(x) - np.min(x)) / .5).round().astype(int), ((np.asarray(y) - np.min(y)) / .5).round().astype(int)
    return M.colore(t[j, i], pe[j, i])


q = O.Modello(O.Glb(dati), a_strati=False)
ok(stessa_forma(q, V, F), f"senza occhi a strati si ritrova la forma del motore ({len(F)} triangoli, ora {len(q.f)})")
k = q.v[:, 1] < min(c[1] for c in centri.values()) - 40
ok(np.abs(q.colori_vertici()[k] - [.78, .58, .48]).max() < .01, "e lontano dagli occhi i suoi colori")

# ---- il motore a volte dipinge un occhio bianco, senza iride: chi ha una superficie sola (l'anteprima del telefono, Clean Studio, OBJ e PLY) deve vedere quelli rifatti
bianco = col.copy()
bianco[len(m.vertices) - 2 * len(trimesh.creation.icosphere(4, 1).vertices):] = [.10, .08, .07]
bianco[np.hypot(V[:, 0] - centri["destro"][0], V[:, 1] - centri["destro"][1]) < 13] = [.95, .95, .97]
O.scrivi_colorato(dove / "bianco.glb", V, F, bianco)
si, *_ = rifai(visi, "bianco.glb")
prima, q = O.Modello(O.Glb((dove / "bianco.glb").read_bytes())), O.Modello(O.Glb((dove / "esce.glb").read_bytes()), a_strati=False)
c = np.arange(-1, 1.1, .5)
occhio = {l: [colori_davanti(M, centri[l][0] + c * 4, np.full(5, centri[l][1])).mean() for M in (prima, q)] for l in centri}
ok(occhio["destro"][0] > .9 and all(b < .35 for _, b in occhio.values()) and abs(occhio["destro"][1] - occhio["sinistro"][1]) < .06,
   "un occhio bianco del motore non resta: iride e pupilla in tutti e due " + str({l: [round(float(x), 2) for x in v] for l, v in occhio.items()}))
Lo = np.linalg.norm(p[33, :2] - p[133, :2])
lati = {l: colori_davanti(q, centri[l][0] + np.array([-.33, .33]) * Lo, np.full(2, centri[l][1])).mean() for l in centri}
ok(all(b > occhio[l][1] + .25 for l, b in lati.items()), f"col bianco solo ai lati: { {l: round(float(x), 2) for l, x in lati.items()} }")

# ---- se la fisionomia ha spostato il viso, il modello da stampare no: per i suoi colori l'occhio c'è anche dov'era, ma non è una superficie in più
vera = O.la_forma


def spostata(g, M, visi, *a):
    import copy
    N = copy.copy(M)
    N.v = M.v + [0, 0, 3.]
    g.sposta(M.parti[0][0], N.v, N.n)
    return N, [(R, x + [0, 0, 3.], la, av, at + [0, 0, 3.]) for R, x, la, av, at in visi], [{"esito": "prova"}], []


O.la_forma = spostata
rifai(visi)
O.la_forma = vera
g = O.Glb((dove / "esce.glb").read_bytes())
solo = [x for x in g.j["meshes"] if (x.get("extras") or {}).get("solo") == "colori"]
ok(stessa_forma(O.Modello(g, a_strati=False), V + [0, 0, 3.], F), "col viso spostato la superficie sola è quella spostata, senza doppioni")
v = np.concatenate([g.leggi(x["attributes"]["POSITION"]) for x in solo[0]["primitives"]])
ok(len(solo) == 1 and cKDTree(V).query(v)[0].max() < 1.5 < cKDTree(V + [0, 0, 3.]).query(v)[0].max(), "e i colori degli occhi ci sono anche dov'erano prima")

# ---- il modello da stampare: triangoli fitti solo attorno agli occhi, stessa forma
rap = rifai(visi)[2]
quali = [rap[1][l]["dove"] for l in O.SU]
ok(all(np.linalg.norm(np.array(x[:3]) - centri[l]) < .35 * Lo and abs(x[3] / Lo - 1) < .1 for x, l in zip(quali, O.SU)), f"il rapporto dice dove sono gli occhi: {quali}")
T = np.array([[2, 0, 0, 5], [0, 0, -2, 7], [0, 2, 0, 9], [0, 0, 0, 1.]])
u = saldato(V, F)
u = trimesh.Trimesh(u.vertices @ T[:3, :3].T + T[:3, 3], u.faces, process=False)
n = O.occhi_fitti(u, quali, T)
ok(len(n.faces) > len(u.faces) + 2000 and n.is_watertight == u.is_watertight and np.array_equal(n.vertices[:len(u.vertices)], u.vertices) and abs(n.area / u.area - 1) < 2e-3,
   f"modello da stampare: {len(u.faces)} triangoli, {len(n.faces)} con gli occhi fitti, chiuso com'era")
s_ = trimesh.creation.icosphere(3)
X, Q = O.infittisci(np.c_[s_.vertices, s_.vertex_normals], s_.faces, lambda q, l: (l > .02) & (q[..., 2] > .7))
X = trimesh.Trimesh(X[:, :3], Q, process=False)
ok(X.is_watertight and X.is_winding_consistent and abs(np.linalg.norm(X.vertices, axis=1) - 1).max() < .004, "una sfera infittita resta chiusa e tonda")
rifai(visi)
(dove / "testa2.glb").write_bytes(dati)
ok(O.gia_fatti(dati) and not O.rifai(dove / "testa2.glb", dove / "no.glb")[0], "su un modello già fatto non si ripete")

usati = {x["bufferView"] for x in O.Glb(dati).j["accessors"]} | {x["bufferView"] for x in O.Glb(dati).j["images"]}
ok(usati == set(range(len(O.Glb(dati).j["bufferViews"]))), "nel file non restano dati morti")

# ---- gli occhiali: lastre nere staccate dal viso (sotto c'è la pelle) o tutt'uno col viso (sotto non c'è niente)
via_occhi = {"destro": .24, "sinistro": .21}
Ld = np.linalg.norm(p[33, :2] - p[133, :2])
lastra = lambda x, y, c: c[2] + .42 * Ld - .10 * Ld * (((x - c[0]) / Ld) ** 2 + ((y - c[1]) / Ld) ** 2)
testa_nuda = len(m.vertices) - 2 * len(trimesh.creation.icosphere(4, 1).vertices)
staccati, tinte = [m], [col]
for c in centri.values():
    s = trimesh.creation.icosphere(5)
    v = np.asarray(s.vertices).copy()
    d = np.sign(v[:, 2]) * (1 - np.hypot(v[:, 0], v[:, 1]) ** 6)
    v[:, 0], v[:, 1] = c[0] + v[:, 0] * .84 * Ld, c[1] - .12 * Ld + v[:, 1] * .74 * Ld
    v[:, 2] = lastra(v[:, 0], v[:, 1], c) - .015 * Ld + .015 * Ld * d
    staccati.append(trimesh.Trimesh(v, s.faces, process=False))
    tinte.append(np.tile([.02, .02, .02], (len(v), 1)))
x = trimesh.util.concatenate(staccati)
O.scrivi_colorato(dove / "staccati.glb", x.vertices, x.faces, np.concatenate(tinte))
fv, fc = m.vertices.copy(), col.copy()
for c in centri.values():
    r = np.hypot((fv[:, 0] - c[0]) / (.84 * Ld), (fv[:, 1] - c[1] + .12 * Ld) / (.74 * Ld))
    q = (r < 1) & (fv[:, 2] > 60)
    fv[q, 2] = lastra(fv[q, 0], fv[q, 1], c)
    fc[q] = .02
O.scrivi_colorato(dove / "pieni.glb", fv, m.faces[(m.faces < testa_nuda).all(1)], fc)
for nome, sotto in (("staccati", "del motore"), ("pieni", "rifatta")):
    si, note, rap = rifai([(np.eye(3), p, largo, via_occhi, p)], f"{nome}.glb")
    ok(si and "lenti sono di vetro" in note[0] and "2" in note[0] and rap[1]["lente destro"]["pelle"] == sotto, f"occhiali {nome}: {rap[1]}")
    g = O.Glb((dove / "esce.glb").read_bytes())
    pz = {}
    for q, v, f, uv, mat in g.pezzi():
        pz.setdefault(mat["name"], []).append(v[np.unique(f)])
    ok(all(len(pz.get(k, ())) == 2 for k in ("Vetro degli occhiali", "Cerchio", "Bulbo", "Ciglia")), "lenti, cerchi, occhi e ciglia ci sono tutti e due")
    for c in centri.values():
        le = lambda k: min(pz[k], key=lambda v: abs(v[:, 0].mean() - c[0]))
        ok(le("Vetro degli occhiali")[:, 2].min() > le("Cornea")[:, 2].max(), "l'occhio sta dietro la lente senza toccarla")
        # niente di nero e opaco davanti all'occhio
        v = np.concatenate([v for v in pz["Pelle"]])
        davanti_ = (np.hypot(v[:, 0] - c[0], v[:, 1] - c[1]) < .35 * Ld) & (v[:, 2] > le("Cornea")[:, 2].max() + .02 * Ld)
        ok(not davanti_.any(), "la lastra opaca non c'è più")
    q = O.Modello(g, a_strati=False)
    pr = O.Modello(O.Glb((dove / f"{nome}.glb").read_bytes()))
    ok(stessa_forma(q, pr.v, pr.f), "e la forma del motore si ritrova com'era")

# ---- Clean Studio lascia forellini nella lente: dietro si vede la pelle, ma la lente è una sola e intera
bucati = [m]
for l, c in zip(centri.values(), staccati[1:]):
    d = (c.triangles_center[:, :2] - l[:2]) / Ld
    d = np.hypot(*(d - np.round(d / .24) * .24).T)
    bucati.append(trimesh.Trimesh(c.vertices, c.faces[d > .03], process=False))
    assert len(bucati[-1].faces) < len(c.faces) - 60
x = trimesh.util.concatenate(bucati)
O.scrivi_colorato(dove / "bucati.glb", x.vertices, x.faces, np.concatenate(tinte))
si, note, rap = rifai([(np.eye(3), p, largo, via_occhi, p)], "bucati.glb")
ok(si and "lenti sono di vetro" in note[0] and "2" in note[0], f"lenti coi forellini: {rap[1]}")

# ---- dietro agli occhiali il motore a volte fa un bozzo color pelle: se la foto dice che lì c'è un occhio, l'occhio si rifà. Non è una lente
tutti = p.copy()
for i in range(478):                       # i punti che la testa non ha: MediaPipe li dà tutti
    if not np.isfinite(p[i, 0]):
        tutti[i] = [(i % 21 - 10) * .16 * Ld, centri["destro"][1] - 1.4 * Ld + (i // 21 - 11) * .10 * Ld, centri["destro"][2]]


def foto_occhi(riflesso):
    """Una foto disegnata: pelle e due occhi aperti; [riflesso] = al posto di quello destro il bianco di una lente che riflette."""
    k = 1000 / largo
    f = np.stack([600 + tutti[:, 0] * k, 640 - (tutti[:, 1] - centri["destro"][1]) * k, -(tutti[:, 2] - centri["destro"][2]) * k], 1)
    Y, X = np.mgrid[:1200, :1200]
    im = np.full((1200, 1200, 3), (199, 148, 122), np.uint8)
    for l in O.SU:
        den = O.dentro_a(np.r_[f[O.SU[l], :2], f[O.GIU[l], :2][::-1][1:-1]], X, Y)
        d = np.hypot(X - f[O.IRIDE[l], 0], Y - f[O.IRIDE[l], 1]) / k
        im[den] = (154, 146, 142)
        q = den & (d < 5.6)
        im[q] = np.array([90, 58, 34]) + ((X * 7 + Y * 13) % 17)[q][:, None]
        im[den & (d < 2.2)] = (12, 10, 10)
        if riflesso and l == "destro":
            im[den] = (244, 244, 246)
    Image.fromarray(im).save(dove / "foto.png")
    return f


gonfio = fc.copy()
gonfio[(np.abs(fc - .02) < 1e-6).all(1)] = [.78, .58, .48]
O.scrivi_colorato(dove / "gonfi.glb", fv, m.faces[(m.faces < testa_nuda).all(1)], gonfio)
nero = gonfio.copy()
for c in centri.values():
    nero[np.hypot(fv[:, 0] - c[0], fv[:, 1] - c[1]) < 1.1 * Ld] = .05
O.scrivi_colorato(dove / "neri.glb", m.vertices, m.faces[(m.faces < testa_nuda).all(1)], nero)
sporge = lambda a: [(np.eye(3), tutti, largo, {"destro": a, "sinistro": a}, tutti)]
ok(not rifai(sporge(.24), "gonfi.glb")[1], "occhio gonfio color pelle, senza foto: resta com'era")
for riflesso in (False, True):
    Finto.cerca = Finto.__call__ = lambda self, *a, f=foto_occhi(riflesso): [f]
    r = rifai(sporge(.24), "gonfi.glb", foto=dove / "foto.png")
    ok(r[1] and "(2)" in r[1][0] and "vetro" not in r[1][0], f"occhio gonfio color pelle, nella foto {'un riflesso' if riflesso else 'si vede'}: si rifà ({r[1]})")
ok(not rifai(sporge(.45), "gonfi.glb", foto=dove / "foto.png")[1], "troppo avanti: resta com'era")
r = rifai(sporge(.24), "neri.glb", foto=dove / "foto.png")
ok(not r[1], f"nero al posto dell'occhio: un riflesso non basta a dire che lì c'è pelle ({r[1]})")
Finto.cerca = Finto.__call__ = lambda self, *a: []

# ---- quando non si deve
r = rifai([(np.eye(3), p, largo, {"destro": .24, "sinistro": .21}, p)])
ok(not r[1] and r[2][1]["destro"].startswith("coperto"), "coperti da qualcosa che non è una lente: restano com'erano")
chiusi = p.copy()
for l in O.SU:
    c = (p[O.SU[l]] + p[O.GIU[l]]) / 2
    chiusi[O.SU[l]], chiusi[O.GIU[l]] = c + (p[O.SU[l]] - c) * .25, c + (p[O.GIU[l]] - c) * .25
r = rifai([(np.eye(3), chiusi, largo, visi[0][3], chiusi)])
ok(not r[1] and r[2][1]["sinistro"] == "chiuso", "gli occhi chiusi restano chiusi")
ok(not rifai([])[1] and rifai([])[2][-1]["esito"] == "nessun viso sul modello", "senza visi non si fa niente")
ok(not rifai(visi, strati=False)[1], "si può spegnere")

# ---- le normali sbagliate dove due pareti si toccano
s = trimesh.creation.icosphere(5)
v, f = np.asarray(s.vertices), np.asarray(s.faces)
N = v / np.linalg.norm(v, axis=1, keepdims=True)
ok(not facce.angoli_storti(v, f, N)[0].any(), "su una pelle sana non cambia niente")
G = np.random.default_rng(0)
rotte = G.random(len(v)) < .05
N2 = np.where(rotte[:, None], -N, N)
male, giuste = facce.angoli_storti(v, f, N2)
ok(male.sum() == rotte[f].sum() and ((giuste * N[f.ravel()[male]]).sum(1) > .99).all(), f"{int(male.sum())} normali girate ritrovate e rifatte")
O.scrivi_colorato(dove / "s.glb", v, f, None)
g = O.Glb((dove / "s.glb").read_bytes())
x = g.j["meshes"][0]["primitives"][0]
x["attributes"]["NORMAL"] = g.accessorio(N2.astype("<f4"), "VEC3", 5126, 34962)
ok(facce.nel_glb(g) == male.sum(), "anche dentro a un GLB")
_, v3, f3, _, _ = next(g.pezzi())
ok(np.allclose(v3[f3], v[f], atol=1e-6), "e la forma non si sposta")
# ---- il colore dell'iride non è quello della lampadina
import cv2  # noqa: E402
k = 10.
ff = np.stack([400 + (p[:, 0] - centri["destro"][0]) * k, 300 - (p[:, 1] - centri["destro"][1]) * k], 1)
quadro = np.full((600, 800, 3), (199, 148, 122), np.uint8)
cv2.fillPoly(quadro, [np.round(np.r_[ff[O.SU["destro"]], ff[O.GIU["destro"]][::-1]]).astype(np.int32)], (222, 216, 207))
occhio = cv2.circle(cv2.circle(quadro.copy(), (400, 300), 56, (112, 128, 116), -1), (400, 300), 18, (8, 8, 8), -1)
quadro = np.where(O.dentro_a(np.r_[ff[O.SU["destro"]], ff[O.GIU["destro"]][::-1][1:-1]], *np.meshgrid(np.arange(800) + .5, np.arange(600) + .5))[..., None], occhio, quadro)
quadro = np.clip(quadro + np.random.default_rng(1).normal(0, 4, quadro.shape), 0, 255)
bianca, calda = (O.tinte(np.round(quadro * np.array(c)).astype(np.uint8), ff, "destro")[0] for c in ((1, 1, 1), (1, .84, .66)))
ok(bianca[1] > bianca[0] and calda[1] > calda[0] - .01 and np.abs(calda / calda.mean() - bianca / bianca.mean()).max() < .10, f"un occhio grigio-verde sotto una luce calda resta grigio-verde: {np.round(bianca, 2).tolist()} e {np.round(calda, 2).tolist()}")

print("TUTTO OK" if not errori else f"{len(errori)} ERRORI")
sys.exit(bool(errori))
