"""Gli attrezzi dell'app sul PC (officina.py + pc/rifinitura.jar, serve Java): python prova/prova_officina.py
Una figura con davanti, dietro e lati di colori diversi, «fotografata» da quattro lati: si controlla che i colori tornino al posto giusto,
poi pulizia, statua, confronto con la foto e pezzo meccanico."""
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import officina  # noqa: E402

tmp, male = Path(tempfile.mkdtemp()), []


def ok(nome, v, extra=""):
    print("OK  " if v else "MALE", nome, extra, flush=True)
    if not v:
        male.append(nome)


def scatta(v, f, col, gradi, S=700):
    """Foto RGBA del modello (Z in alto, davanti −Y) girando attorno: 0 davanti, 90 il lato sinistro del soggetto (+X), 180 dietro."""
    a = np.radians(gradi)
    R = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
    p = v @ R.T
    r = np.random.default_rng(0)
    k = r.choice(len(f), 3_000_000, p=(q := trimesh.triangles.area(v[f])) / q.sum())
    u = r.random((len(k), 2))
    s = u.sum(1) > 1
    u[s] = 1 - u[s]
    w = np.c_[1 - u.sum(1), u][..., None]
    P, C = (p[f[k]] * w).sum(1), (col[f[k]] * w).sum(1)
    x, y = ((P[:, 0] + 1.15) / 2.3 * S).astype(int), ((1.15 - P[:, 2]) / 2.3 * S).astype(int)
    o = np.argsort(-P[:, 1])
    im = np.zeros((S, S, 4), np.uint8)
    im[y[o], x[o]] = np.c_[C[o] * 255, np.full(len(o), 255)]
    return Image.fromarray(im)


# una figura senza simmetrie: busto ovale, testa, un braccio solo (alla sua sinistra, +X), un piede in avanti
pezzi = [trimesh.creation.icosphere(5).apply_scale((.45, .3, .6)).apply_translation((0, 0, -.2)), trimesh.creation.icosphere(5, .26).apply_translation((0, -.05, .6)),
         trimesh.creation.icosphere(4).apply_scale((.45, .12, .12)).apply_translation((.55, 0, .1)), trimesh.creation.icosphere(4).apply_scale((.15, .4, .12)).apply_translation((-.15, -.25, -.78))]
m = trimesh.boolean.union(pezzi, engine="manifold")
m = trimesh.Trimesh(*trimesh.remesh.subdivide_to_size(m.vertices, m.faces, .03))
m.merge_vertices()
n = m.vertex_normals
ROSSO, VERDE, BLU, GIALLO = np.eye(3)[0] * .9, np.array([.1, .75, .1]), np.array([.1, .2, .9]), np.array([.9, .8, .1])   # davanti, sinistra, destra, dietro
TINTE = np.array([ROSSO, VERDE, BLU, GIALLO])
lato = np.where(np.abs(n[:, 1]) >= np.abs(n[:, 0]), np.where(n[:, 1] < 0, 0, 3), np.where(n[:, 0] > 0, 1, 2))
col = TINTE[lato]
v, f = np.asarray(m.vertices), np.asarray(m.faces)
foto = []
for k, g in enumerate((0, 90, -90, 180)):
    scatta(v, f, col, g).save(tmp / f"f{k}.png")
    foto.append(tmp / f"f{k}.png")
trimesh.Trimesh(officina.su_y(v) * 3 + 5, f, process=False).export(tmp / "grezzo.glb")     # Y in alto, altra misura e altro posto


def giusti(glb, quali):
    g = trimesh.load(glb, force="mesh", process=False)
    c, p, nn = officina.colori(g), officina.su_z((np.asarray(g.vertices) - 5) / 3), officina.su_z(np.asarray(g.vertex_normals))
    out = {}
    for q, asse in quali.items():
        k = (nn @ np.array(asse) > .93) & (np.abs(p[:, 2] + .2) < .35)
        out[q] = float((np.abs(c[k] - TINTE[q]).max(1) < .25).mean()) if k.sum() > 20 else -1
    return g, out


t = time.time()
r = officina.colora({}, tmp / "c4", tmp / "grezzo.glb", "y", foto, [0, 1, 2, 3], tmp / "c4.glb")
g, q = giusti(tmp / "c4.glb", {0: (0, -1, 0), 1: (1, 0, 0), 2: (-1, 0, 0), 3: (0, 1, 0)})
ok("quattro foto, ognuna al suo lato", r["usate"] == 4 and min(q.values()) > .85, f"{q} {time.time() - t:.1f} s")
ok("le misure non cambiano", np.allclose(np.sort(g.extents), np.sort(np.ptp(v, axis=0) * 3), rtol=.02))
r = officina.colora({}, tmp / "c1", tmp / "grezzo.glb", "y", foto[:1], [0], tmp / "c1.glb")
g, q = giusti(tmp / "c1.glb", {0: (0, -1, 0)})
c = officina.colori(g)
ok("una foto sola: davanti giusto, e il resto non resta grigio", q[0] > .85 and float((np.ptp(c, axis=1) < .1).mean()) < .05, str(q))
trimesh.Trimesh(officina.su_y(v) * 3 + 5, f, process=False, vertex_colors=np.c_[np.full((len(v), 3), 128), np.full(len(v), 255)].astype(np.uint8) + np.uint8([0, 0, 40, 0])).export(tmp / "gia.glb")
try:
    officina.colora({}, tmp / "cx", tmp / "grezzo.glb", "y", [foto[0], foto[3]], [0, 3], tmp / "cx.glb")
    ok("davanti e dietro soli", giusti(tmp / "cx.glb", {3: (0, 1, 0)})[1][3] > .85)
except RuntimeError as e:
    ok("davanti e dietro soli", False, str(e))

# sfondo chiuso fra le braccia su tinta unita
im = np.full((300, 300, 4), 255, np.uint8)
im[60:240, 60:240, :3] = (200, 30, 30)
im[140:150, 100:140, :3] = 255
im[..., 3] = 0
im[60:240, 60:240, 3] = 255
a = np.asarray(officina.senza_buchi_di_fondo(Image.fromarray(im)))
ok("lo sfondo rimasto dentro si toglie", a[145, 120, 3] == 0 and a[100, 100, 3] == 255)

B = officina.Banchi({}, {}, tmp / "banchi")


def fai(b):
    while b["stato"] == "lavora":
        time.sleep(.1)
    return b


rotta = trimesh.Trimesh(v, np.delete(f, np.arange(0, 60), axis=0), process=False)
b = B.nuovo("figura.stl", rotta.export(file_type="stl"))
ok("diagnosi: vede i buchi", not b["diagnosi"]["chiusa"] and b["misure"][2] > 99, str(b["misure"]))
fai(B.modifica(b, "pulisci", rifai=0, buchi=2))
ok("ripara: chiusa", not b["errore"] and b["fatto"]["chiusa"], b["errore"] or "")
fai(B.modifica(b, "pulisci", rifai=1, res=128, triangoli=20000))
ok("rifà la superficie coi triangoli chiesti", not b["errore"] and b["fatto"]["chiusa"] and abs(b["fatto"]["triangoli"] - 20000) < 600, b["errore"] or str(b["fatto"]["triangoli"]))
fai(B.modifica(b, "statua", res=128, fine=1))
ok("statua", not b["errore"] and b["fatto"]["chiusa"] and B.tremf(b, "dettaglio").exists(), b["errore"] or "")
fai(B.confronta(b, (tmp / "f0.png").read_bytes(), "f0.png"))
ok("confronto con la foto", not b["errore"] and b["confronto"]["combacia"] > .9, b["errore"] or str(b["confronto"]["combacia"]))
try:
    B.nuovo("nota.txt", b"ciao")
    ok("formato sbagliato rifiutato", False)
except RuntimeError as e:
    ok("formato sbagliato rifiutato", "non supportato" in str(e))

# i punti che nessun triangolo usa (nei GLB con occhi e bocca ce ne sono) non devono dare il loro colore alla pelle
palla = trimesh.creation.icosphere(3, 20)
officina.scrivi_bin(tmp / "orfani.bin", np.r_[palla.vertices, palla.vertices], palla.faces + len(palla.vertices), np.r_[np.zeros((len(palla.vertices), 3)), np.ones((len(palla.vertices), 3))])
officina.sana(tmp / "orfani.bin")
ok("i punti senza triangoli non sporcano i colori", officina.leggi_bin(tmp / "orfani.bin")[2].min() == 1)

# Componi: due corpi che si toccano diventano un pezzo solo, coi loro colori; un pezzo aperto resta com'è e lo si dice
import struct  # noqa: E402


def dell_app(parti):
    m = trimesh.util.concatenate([p for p, _ in parti])
    c = np.concatenate([np.tile(np.float32(k), (len(p.vertices), 1)) for p, k in parti])
    return struct.pack("<4i", 0x4D334446, len(m.vertices), len(m.faces), 1) + np.asarray(m.vertices, "<f4").tobytes() + np.asarray(m.faces, "<i4").tobytes() + c.astype("<f4").tobytes()


palla, cubo = trimesh.creation.icosphere(3, 20), trimesh.creation.box((20, 20, 20))
cubo.apply_translation((0, 0, 24))
b = B.nuovo("insieme.bin", dell_app([(palla, (1, 0, 0)), (cubo, (0, 0, 1))]), fondi=True)
vv, tt, cc = officina.leggi_bin(tmp / "banchi" / b["id"] / "prima.bin")
uno = trimesh.Trimesh(vv, tt, process=False)
ok("parti fuse in un pezzo solo", uno.is_watertight and uno.body_count == 1 and not b["separati"] and uno.volume < palla.volume + cubo.volume - 100, f"{uno.body_count} pezzi")
ok("coi loro colori", cc[vv[:, 2] < 25][:, 0].mean() > .95 and cc[vv[:, 2] > 50][:, 2].mean() > .95)
aperta = trimesh.Trimesh([[0, 0, 15], [30, 0, 15], [30, 0, 40], [0, 0, 40]], [[0, 1, 2], [0, 2, 3]], process=False)
b = B.nuovo("aperto.bin", dell_app([(palla, (1, 0, 0)), (aperta, (0, 0, 1))]), fondi=True)
ok("parte aperta: resta separata e lo dice", b["separati"] and "aperta" in b["note_apertura"][0])

# una vite vista di lato: testa e gambo
s = np.zeros((900, 500, 4), np.uint8)
s[60:160, 150:350] = (120, 120, 120, 255)
s[160:840, 200:300] = (120, 120, 120, 255)
(tmp / "mec").mkdir()
officina.scrivi_argb(tmp / "mec" / "foto_0.argb", Image.fromarray(s))
r = officina.esegui({}, tmp / "mec", "meccanico", mm=78, asse="altezza")
vv = officina.leggi_bin(tmp / "mec" / "dopo.bin")[0]
ok("pezzo meccanico in misura", r["chiusa"] and abs(np.ptp(vv, axis=0).max() - 78) < 1, str(np.ptp(vv, axis=0).round(1)))
print("TUTTO OK" if not male else "FALLITE: " + ", ".join(male))
sys.exit(bool(male))
