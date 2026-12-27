"""Preparazione alla stampa (stampa.py) senza motori: python prova/prova_stampa.py. Un omino di sfere e cilindri: taglio al collo, perno, 3MF."""
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import stampa  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")      # la console di GitHub su Windows non ha le frecce

male, tmp = [], Path(tempfile.mkdtemp(prefix="stampa_"))


def ok(nome, v, extra=""):
    print("OK  " if v else "MALE", nome, extra, flush=True)
    if not v:
        male.append(nome)


def omino(vuoto=False):
    import manifold3d as M
    s = M.Manifold.sphere(16., 96).translate((0., 0., 84.)) + M.Manifold.cylinder(24., 6., 6., 64).translate((0., 0., 52.)) + M.Manifold.sphere(1., 96).scale((22., 14., 30.)).translate((0., 0., 30.))
    if vuoto:
        s = s - M.Manifold.sphere(14., 96).translate((0., 0., 84.)) - M.Manifold.cylinder(26., 5., 5., 64).translate((0., 0., 50.))
    m = s.to_mesh()
    return np.asarray(m.vert_properties, float)[:, :3], np.asarray(m.tri_verts)


def solido(p):
    t = trimesh.Trimesh(p[1], p[2], process=False)
    return t.is_watertight and t.volume > 0


v, t = omino()
for nome, (a, b) in {"piena": (v, t), "vuota": omino(True)}.items():
    pz, note = stampa.stacca_teste(a, b)
    ok(f"figura {nome}: testa staccata al collo", [p[0] for p in pz] == ["corpo", "testa"] and all(solido(p) for p in pz), " ".join(note)[-120:])
    ok(f"figura {nome}: perno e foro", any("perno da" in x for x in note))
    corpo, testa = pz[0][1], pz[1][1]
    ok(f"figura {nome}: tutto appoggiato e affiancato", abs(corpo[:, 2].min()) < 1e-6 and abs(testa[:, 2].min()) < 1e-6 and testa[:, 0].min() > corpo[:, 0].max() + 7)
# il perno del corpo sta nel foro della testa, col gioco, e al suo posto i pezzi non si compenetrano
pz, _ = stampa.stacca_teste(v, t)
import teste  # noqa: E402
a, b = teste.solido(pz[0][3], pz[0][2]), teste.solido(pz[1][3], pz[1][2])
ok("rimessi a posto non si toccano", (a ^ b).volume() < .05, f"{(a ^ b).volume():.3f} mm³")
tutto = trimesh.Trimesh(v, t).volume
ok("non si perde materiale", abs(a.volume() + b.volume() - tutto) < .03 * tutto, f"{a.volume() + b.volume():.0f} di {tutto:.0f}")
pz, note = stampa.taglia_a(v, t, .3)
ok("taglio a un'altezza", len(pz) == 2 and all(solido(p) for p in pz) and any("perno" in x for x in note))
try:
    stampa.taglia_a(np.array([[0, 0, 0], [9, 0, 0], [0, 9, 0.]]), np.array([[0, 1, 2]]), .5)
    ok("una superficie aperta si rifiuta con parole chiare", False)
except RuntimeError as e:
    ok("una superficie aperta si rifiuta con parole chiare", "rovinata" in str(e))
pz, note = stampa.mini(v, t, quanto=1.7)
q = pz[0][1]
cima = lambda x: np.ptp(x[x[:, 2] > .7 * x[:, 2].max()][:, 0])
ok("mini figura: testa più grande, stessa altezza", cima(q) > 1.2 * cima(v) and abs(np.ptp(q[:, 2]) - np.ptp(v[:, 2])) < .1, f"{cima(v):.0f} → {cima(q):.0f} mm")

due = np.zeros(len(pz[0][2]), bool)
due[:7] = True
pezzi = [("corpo <1>", pz[0][1], pz[0][2], due), ("cubo", *(lambda c: (c.vertices, c.faces))(trimesh.creation.box((5, 5, 5))), None)]
stampa.scrivi_3mf(tmp / "a.3mf", pezzi, "dettaglio")
s = trimesh.load(tmp / "a.3mf")
z = zipfile.ZipFile(tmp / "a.3mf")
x = z.read("3D/3dmodel.model").decode()
ok("3MF: un oggetto per pezzo", len(s.geometry) == 2 and x.count("<item ") == 2 and "corpo 1" in x)
ok("3MF: secondo filamento", x.count('paint_color="8"') == 7)
ok("3MF: profilo", b'layer_height" value="0.12' in z.read("Metadata/model_settings.config"))
stampa.scrivi_3mf(tmp / "b.3mf", pezzi)
ok("3MF: senza profilo decide il programma", not any("Metadata" in n for n in zipfile.ZipFile(tmp / "b.3mf").namelist()))
print("TUTTO OK" if not male else "FALLITE: " + ", ".join(male))
sys.exit(bool(male))
