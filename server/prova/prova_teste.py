"""Prova delle teste a parte senza motori e senza MediaPipe: sovrapposizione della sagoma, similitudine, innesto fra solidi.
python prova/prova_teste.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import teste as T  # noqa: E402
import trimesh  # noqa: E402

errori = []


def ok(c, m):
    print(("OK   " if c else "ERRORE ") + m, flush=True)
    if not c:
        errori.append(m)


# figura asimmetrica: corpo, testa, un braccio alzato
corpo = trimesh.creation.capsule(height=1.0, radius=.3, count=[32, 32])
corpo.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
testa = trimesh.creation.icosphere(4, radius=.2)
testa.apply_translation([0, .95, 0])
collo = trimesh.creation.cylinder(radius=.1, height=.4, sections=32)
collo.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
collo.apply_translation([0, .8, 0])
braccio = trimesh.creation.cylinder(radius=.07, height=.9, sections=24)
braccio.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 3, [0, 1, 0]))
braccio.apply_translation([.5, .3, .1])
import manifold3d as M  # noqa: E402
fig = T.solido(corpo.vertices, corpo.faces)
for x in (testa, collo, braccio):
    fig = fig + T.solido(x.vertices, x.faces)
me = fig.to_mesh()
v, f = np.asarray(me.vert_properties, float)[:, :3], np.asarray(me.tri_verts, np.int64)

# la sagoma da 40° rispetto al davanti: si ritrovano angolo, scala e posto
G = 40
w = v @ T.gira(G).T
P = T.punti(w, f, 400_000)[0]
H, W, k = 900, 700, 300.0
al = np.zeros((H, W), np.uint8)
al[(H - 150 - (P[:, 1] + .8) * k).astype(int), (300 + P[:, 0] * k).astype(int)] = 255
import cv2  # noqa: E402
al = cv2.morphologyEx(al, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
r = T.sovrapponi(al, v, f, 0)
ok(r and r[0] > .9 and abs(r[1] - G) < 12, f"sagoma ritrovata: accordo {r[0]:.2f}, {r[1]:.0f}° (veri {G}°)")
c = np.array([300 + 0 * k, -(H - 150 - (.95 + .8) * k)]) * r[2] + r[3]
ok(np.hypot(*(c - [0, .95])) < .05, f"la testa cade al suo posto: {c.round(3)}")

# similitudine con qualche punto sbagliato
g = np.random.default_rng(1)
a = g.normal(size=(200, 3))
R = trimesh.transformations.euler_matrix(.3, -.2, .5)[:3, :3]
b = 1.7 * a @ R.T + [1, 2, 3]
b[:8] += 5
s, R2, t = T.simile(a, b)
ok(abs(s - 1.7) < .01 and np.allclose(R, R2, atol=.01) and np.allclose(t, [1, 2, 3], atol=.05), "similitudine senza i punti sbagliati")

# innesto: una testa più grande al posto di quella vecchia, il corpo resta uguale, tutto chiuso
nuova = trimesh.creation.icosphere(4, radius=.24)
nuova.apply_translation([0, .97, .02])
collo2 = trimesh.creation.cylinder(radius=.11, height=.5, sections=32)
collo2.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
collo2.apply_translation([0, .75, 0])
n = T.solido(nuova.vertices, nuova.faces) + T.solido(collo2.vertices, collo2.faces)
me = n.to_mesh()
p3 = np.zeros((478, 3))
o = np.linspace(0, 2 * np.pi, 36, endpoint=False)
for i, q in enumerate(T.OVALE):
    p3[q] = [.15 * np.sin(o[i]), .97 + .19 * np.cos(o[i]), .15]
V, F = T.innesta(v, f, np.asarray(me.vert_properties, float)[:, :3], np.asarray(me.tri_verts, np.int64), p3, .3)
m = trimesh.Trimesh(V, F, process=False)
ok(m.is_watertight and m.volume > 0, "dopo l'innesto la superficie è chiusa")
ok(len(m.split(only_watertight=False)) == 1, "un pezzo solo")
ok(abs(V[:, 1].max() - 1.21) < .01, f"c'è la testa nuova (cima {V[:, 1].max():.3f})")
giu = lambda x: x[x[:, 1] < .5]
ok(np.allclose(giu(V).min(0), giu(v).min(0), atol=1e-4) and np.allclose(giu(V).max(0)[[0, 2]], giu(v).max(0)[[0, 2]], atol=1e-4), "il corpo non si tocca")

# un colletto alto e largo non è una testa vuota: niente guscio dietro. Una maschera sì
su = np.array([0., 1.])
colletto = trimesh.creation.box([1.2, .3, .3])
colletto.apply_translation([0, .78, 0])
piena = T.solido(nuova.vertices, nuova.faces) + T.solido(colletto.vertices, colletto.faces)
t2, quanto = T.dietro(piena, su, .78, .3, 0.)
ok(quanto > T.PIENA and abs(t2.volume() - piena.volume()) < 1e-6, f"testa con il colletto alto lasciata com'è (piena {quanto:.2f})")
dentro = trimesh.creation.icosphere(4, radius=.22)
dentro.apply_translation([0, .97, -.06])
t2, quanto = T.dietro(T.solido(nuova.vertices, nuova.faces) - T.solido(dentro.vertices, dentro.faces) -
                      T.solido(*(lambda b: (b.vertices + [0, .97, -.35], b.faces))(trimesh.creation.box([1, 1, .6]))), su, .78, .3, 0.)
ok(quanto < T.PIENA, f"testa vuota dietro riempita (piena {quanto:.2f})")

# un oggetto accanto al viso (28/12/2026: elfo con cappello, megafono e cartellina) non deve portare il guscio davanti al viso
S = lambda r, s, t: M.Manifold.sphere(r, 96).scale(s).translate(t)
capo = S(1, (.52, .72, .62), (0, .62, 0)) - S(1, (.44, .64, .54), (0, .62, 0)) + S(.09, (1, 1.4, 1), (0, .55, .62))
capo += M.Manifold.cylinder(.8, .3, .3, 48).rotate((90, 0, 0)).translate((0, .2, -.05)) + S(1, (.62, .45, .68), (0, 1.35, -.05))
capo += M.Manifold.cylinder(.9, .13, .3, 48).rotate((0, -50, 0)).translate((-.5, .35, .75)) + M.Manifold.cube((.5, .7, .08), True).rotate((0, 25, 0)).translate((.72, .1, .75))
p4 = np.zeros((478, 3))
for i, q in enumerate(T.OVALE):
    p4[q] = [.42 * np.sin(o[i]), .62 + .55 * np.cos(o[i]), .3]
come = lambda s: (np.asarray(s.to_mesh().vert_properties, float)[:, :3], np.asarray(s.to_mesh().tri_verts, np.int64))
t2, quanto = T.dietro(capo, su, 0., 1., 0.)
ok(quanto < T.PIENA and t2.volume() > 1.2 * capo.volume(), f"testa cava con oggetti accanto: riempita (piena {quanto:.2f})")
c = T.coperto(come(capo), come(t2), come(capo), p4, 1.)
ok(c < .01, f"il riempimento resta dietro al viso (coperto {c:.1%})")
c = T.coperto(come(capo), come(capo + capo.hull()), come(capo), p4, 1.)
ok(c > T.MAX_COPERTO, f"un involucro davanti al viso si riconosce e la testa si scarta (coperto {c:.0%})")

# il ritaglio della testa lascia fuori gli oggetti accostati al viso, e resta largo dove di fianco c'è lo sfondo
pv = np.zeros((478, 3))
for i, q in enumerate(T.OVALE):
    pv[q] = [500 + 50 * np.sin(o[i]), 400 - 62 * np.cos(o[i]), 0]
alfa = np.zeros((1000, 1000), np.uint8)
cv2.ellipse(alfa, (500, 390), (58, 85), 0, 0, 360, 255, -1)
libero = T.Sagoma(pv, 1000, 1000, [], [], alfa)
alfa[350:600, 565:800] = 255       # una cartellina alla destra dell'immagine
con = T.Sagoma(pv, 1000, 1000, [], [], alfa)
senza = T.Sagoma(pv, 1000, 1000, [], [], np.full((1000, 1000), 255, np.uint8))
ok(libero.sx == libero.dx == 1. and sorted((con.sx, con.dx)) == [.6, 1.] and senza.sx == senza.dx == 1., "il ritaglio si stringe solo dal lato dell'oggetto")
ok(con.taglia(np.array([590.]), np.array([400.]))[0] < 0 < con.taglia(np.array([410.]), np.array([400.]))[0], "la cartellina resta fuori dalla testa")
ok(con.taglia(np.array([585.]), np.array([310.]))[0] > 0 and con.via(np.array([590.]), np.array([310.]))[0], "sopra la fronte il ritaglio resta largo: il cappello non si spacca")

# la testa rimessa non deve uscire dalla sagoma
niente = lambda x, y: np.zeros(np.shape(x), bool)
sacco = fig + T.solido(*(lambda b: (b.vertices + [-.35, .95, -.2], b.faces))(trimesh.creation.icosphere(4, radius=.2)))
me = sacco.to_mesh()
g = (np.asarray(me.vert_properties, float)[:, :3], np.asarray(me.tri_verts, np.int64))
ok(T.fuori((v, f), (v, f), niente, .3) < .02 and T.fuori((v, f), g, niente, .3) > .3, "un sacco accanto alla testa si vede dalla sagoma")

tutto = lambda x, y: np.ones(np.shape(x), bool)
ok(T.perso(g, (v, f), tutto, .3) > T.MAX_PERSO and T.perso((v, f), (v, f), tutto, .3) < .01 and T.perso(g, (v, f), niente, .3) == 0, "un pezzo di figura che sparisce si vede, un avanzo del motore no")

# si tiene la testa nuova?
ok(T.accetta(.049, .038) and T.accetta(.036, np.inf) and T.accetta(.075, .09), "teste buone tenute")
ok(not T.accetta(.058, .03) and not T.accetta(.08, .085) and not T.accetta(.12, np.inf), "teste peggiori scartate")
print("TUTTO OK" if not errori else f"{len(errori)} ERRORI")
sys.exit(1 if errori else 0)
