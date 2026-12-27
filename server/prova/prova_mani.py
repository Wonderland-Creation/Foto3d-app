"""Mani a parte (mani.py) senza motori: python prova/prova_mani.py. Una figura con le braccia aperte e le dita vere fa da «foto»; il corpo ha le
mani a moffola; il motore finto restituisce la mano vera ritagliata. Serve hand_landmarker.task (FOTO3D_VISI = il file dei visi, stessa cartella)."""
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from skimage.measure import marching_cubes

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mani  # noqa: E402
import teste  # noqa: E402

tmp, male = Path(tempfile.mkdtemp()), []


def ok(nome, v, extra=""):
    print("OK  " if v else "MALE", nome, extra, flush=True)
    if not v:
        male.append(nome)


def capsule(P, a, b, r0, r1=None):
    a, b, r1 = np.array(a, float), np.array(b, float), r0 if r1 is None else r1
    d = b - a
    t = np.clip(((P - a) @ d) / (d @ d), 0, 1)
    return np.linalg.norm(P - a - t[..., None] * d, axis=-1) - (r0 + (r1 - r0) * t)


def fondi(d, k):
    m = d[0]
    for x in d[1:]:
        h = np.clip(.5 + .5 * (x - m) / k, 0, 1)
        m = x * (1 - h) + m * h - k * h * (1 - h)
    return m


def mano(P, polso, lato):
    """Mano aperta col palmo verso chi guarda (−Y), dita in fuori; lato = +1 / −1. Misure in metri, palmo largo 9 cm."""
    X = np.array([lato, 0, 0.])
    Z = np.array([0, 0, 1.])
    q = lambda a, b, c=0.: polso + X * a + Z * b + np.array([0, c, 0])   # noqa: E731
    palmo = [capsule(P, q(.0, z * .6), q(.085, z), .017, .015) for z in (-.032, -.011, .011, .032)]
    dita = [capsule(P, q(.085, z), q(.085 + l, z * 1.9), .0095, .0075) for z, l in ((.033, .070), (.011, .080), (-.011, .074), (-.032, .058))]
    pollice = [capsule(P, q(.02, .03), q(.055, .072, -.012), .013, .011), capsule(P, q(.055, .072, -.012), q(.085, .088, -.016), .011, .009)]
    return np.minimum(fondi(palmo, .012), np.minimum(fondi(dita, .002), fondi(pollice, .006)))


def griglia(f, lo, hi, passo):
    assi = [np.arange(a, b + passo, passo) for a, b in zip(lo, hi)]
    G = np.stack(np.meshgrid(*assi, indexing="ij"), -1)
    v = np.concatenate([f(G[i:i + 8]) for i in range(0, len(G), 8)])
    V, F, _, _ = marching_cubes(v, 0., spacing=(passo,) * 3)
    m = trimesh.Trimesh(V + lo, F)
    if m.volume < 0:
        m.invert()
    return m


SPALLA, POLSO = (.17, 0, .30), (.50, 0, .34)


def corpo(P, dita):
    d = [capsule(P, (0, 0, -.35), (0, 0, .2), .15), capsule(P, (0, 0, .25), (0, 0, .42), .05), np.linalg.norm(P - np.array([0, 0, .52]), axis=-1) - .115]
    for s in (-1, 1):
        d.append(capsule(P, (s * SPALLA[0], 0, SPALLA[2]), (s * POLSO[0], 0, POLSO[2]), .045, .027))
    b = fondi(d, .02)
    for s in (-1, 1):
        w = np.array([s * POLSO[0], 0, POLSO[2]])
        b = np.minimum(b, mano(P, w, s) if dita else capsule(P, w, w + [s * .13, 0, .005], .045, .04))
    return b


passo = .0022
vero = griglia(lambda P: corpo(P, True), (-.72, -.2, -.55), (.72, .2, .68), .004)
fine = {s: griglia(lambda P, s=s: np.minimum(mano(P, np.array([s * POLSO[0], 0, POLSO[2]]), s), capsule(P, (s * .40, 0, .3279), (s * POLSO[0], 0, POLSO[2]), .034, .027)),
                   np.array([min(s * .34, s * .70), -.06, .24]), np.array([max(s * .34, s * .70), .06, .46]), passo) for s in (-1, 1)}
moffola = griglia(lambda P: corpo(P, False), (-.72, -.2, -.55), (.72, .2, .68), .006)

# la foto: la figura vera, color pelle, dritta davanti
S, scala = 1500, 1500 / 1.5


def foto(ms, S=S, pelle=(225, 172, 145)):
    im, z = np.zeros((S, S, 4), np.uint8), np.full((S, S), 1e9)
    for m in ms:
        P, N = teste.punti(np.asarray(m.vertices), np.asarray(m.faces), 9_000_000)
        k = N[:, 1] < .05
        P, N = P[k], N[k]
        x, y = (P[:, 0] * scala + S / 2).astype(int), (S / 2 - (P[:, 2] - .06) * scala).astype(int)
        o = np.argsort(-P[:, 1])
        o = o[P[o, 1] < z[y[o], x[o]]]
        lu = np.clip(N[o] @ (np.array([-.35, -.8, .5]) / 1.006), 0, 1) * .6 + .45
        im[y[o], x[o]] = np.c_[np.clip(np.array(pelle) * lu[:, None], 0, 255), np.full(len(o), 255)]
        z[y[o], x[o]] = P[o, 1]
    import cv2
    im[..., 3] = cv2.morphologyEx(im[..., 3], cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return Image.fromarray(np.dstack([cv2.medianBlur(im[..., :3].copy(), 3), im[..., 3]]))


f = foto([vero, *fine.values()])
f.save(tmp / "foto.png")
trovate = mani.cerca(teste.su_bianco(np.asarray(f)))
ok("MediaPipe riconosce le mani della figura", len(trovate) == 2, f"trovate {len(trovate)}")
y = lambda v: np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1)   # noqa: E731  Z in alto → Y in alto
trimesh.Trimesh(y(np.asarray(moffola.vertices)) * 2.3 + .4, moffola.faces, process=False).export(tmp / "corpo.glb")
chieste = []


def genera(png, nome):
    """Il «motore»: la mano vera di quel lato, in un'altra misura."""
    a = np.asarray(Image.open(png))
    xs = np.nonzero(a[..., 3] > 127)[1]
    sinistra_foto = (a[:, :a.shape[1] // 2, 3] > 127).sum(0).mean(), (a[:, a.shape[1] // 2:, 3] > 127).sum(0).mean()
    lato = 1 if sinistra_foto[0] < sinistra_foto[1] else -1        # le dita, più larghe dell'avambraccio, dicono da che parte sta
    chieste.append((nome, lato, len(xs)))
    m = fine[lato]
    v = y(np.asarray(m.vertices))
    v = (v - (v.min(0) + v.max(0)) / 2) / np.ptp(v, axis=0).max()
    p = tmp / f"{nome}.glb"
    trimesh.Trimesh(v, m.faces, process=False).export(p)
    return p


esce, avvisi, rap = mani.rifai(tmp / "foto.png", tmp / "corpo.glb", "y", tmp, genera)
print("   ", rap, avvisi, chieste)
ok("due mani rifatte", bool(esce) and sum(r.get("esito") == "rifatta" for r in rap) == 2)
if esce:
    n = trimesh.load(esce, force="mesh")
    ok("il modello resta un solido solo", n.is_watertight and n.body_count == 1, f"{n.is_watertight} {n.body_count}")
    ok("la misura del corpo non cambia", abs(np.ptp(n.vertices[:, 1]) - np.ptp(y(np.asarray(moffola.vertices))[:, 1]) * 2.3) < .02)

    def dita(m, s):      # quante dita taglia un piano a metà delle falangi
        v = (np.asarray(m.vertices) - .4) / 2.3
        sez = trimesh.Trimesh(v, m.faces, process=False).section(plane_origin=(s * (POLSO[0] + .115), 0, 0), plane_normal=(1, 0, 0))
        return 0 if sez is None else len([e for e in sez.discrete if np.linalg.norm(np.diff(e, axis=0), axis=1).sum() > .02])
    ok("si contano quattro dita per mano", dita(n, 1) == 4 and dita(n, -1) == 4, f"{dita(n, 1)} e {dita(n, -1)}; prima {dita(trimesh.load(tmp / 'corpo.glb', force='mesh'), 1)}")
    for nome, m in (("prima", trimesh.load(tmp / "corpo.glb", force="mesh")), ("dopo", n)):
        v = (np.asarray(m.vertices) - .4) / 2.3
        foto([trimesh.Trimesh(np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1), m.faces, process=False)], pelle=(200, 200, 200)).save(tmp / f"{nome}.png")
print(tmp)
print("TUTTO OK" if not male else "FALLITE: " + ", ".join(male))
sys.exit(bool(male))
