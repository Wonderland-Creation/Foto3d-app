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

# la testa rimessa non deve uscire dalla sagoma
niente = lambda x, y: np.zeros(np.shape(x), bool)
sacco = fig + T.solido(*(lambda b: (b.vertices + [-.35, .95, -.2], b.faces))(trimesh.creation.icosphere(4, radius=.2)))
me = sacco.to_mesh()
g = (np.asarray(me.vert_properties, float)[:, :3], np.asarray(me.tri_verts, np.int64))
ok(T.fuori((v, f), (v, f), niente, .3) < .02 and T.fuori((v, f), g, niente, .3) > .3, "un sacco accanto alla testa si vede dalla sagoma")

# si tiene la testa nuova?
ok(T.accetta(.049, .038) and T.accetta(.036, np.inf) and T.accetta(.075, .09), "teste buone tenute")
ok(not T.accetta(.058, .03) and not T.accetta(.08, .085) and not T.accetta(.12, np.inf), "teste peggiori scartate")
print("TUTTO OK" if not errori else f"{len(errori)} ERRORI")
sys.exit(1 if errori else 0)
