"""
Parti umane per la libreria di Foto3D, da MakeHuman (corpo base e forme «target», licenza CC0: vanno bene anche
per l'app pubblica e per vendere le stampe), più capi, capelli e accessori generati qui in modo parametrico sul
corpo MakeHuman.

  python export_parts.py DATA OUT     DATA = cartella makehuman/data del repository makehumancommunity/makehuman

Scrive OUT/parti/*.npz (pos in mm, Z su, davanti −Y come la libreria; idx; facoltativo col) e OUT/parti.json con
le voci da aggiungere al piano della libreria (kind «mh»), più OUT/testa.bin: il modello di testa con le sue forme
e i punti che corrispondono a quelli del viso di MediaPipe, che il telefono adatta alla foto (HeadFit.kt).

Parti generate
  teste       forme del cranio (ovale, tonda, quadrata, …) × uomo/donna giovane/anziano
  nasi        nasi singoli (aquilino, greco, all'insù, largo, …), tagliati dietro la base del naso
  orecchie    orecchie singole (a punta, tonde, a sventola, lobo grande, …), tagliate sul piano della tempia
  bocche      labbra (carnose, sottili, arco di cupido marcato, …)
  mani        mani aperte (dita lunghe/corte/sottili/grosse)
  corpi       corpi interi uomo/donna/bambino, magro/medio/robusto
  capelli     rasati, corti, medi, voluminosi, caschetto, coda, chignon
  vestiti     maglietta, maglia, canottiera, giacca, pantaloni, pantaloncini, gonna, collant, scarpe
  accessori   occhiali tondi e squadrati, berretto, cappello con tesa, anello, bracciale, orologio, collana
"""
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

UNIT = 100.0          # MakeHuman: 1 unità = 1 dm → mm
AUTHOR = "MakeHuman (Data Collection AB, Joel Palmius, Jonas Hauquier, Manuel Bastioni e comunità)"
URL = "https://github.com/makehumancommunity/makehuman"


# ====================================================================== lettura MakeHuman
class Base:
    def __init__(self, data):
        self.data = Path(data)
        V, F, G = [], [], []
        g = None
        for l in open(self.data / "3dobjs" / "base.obj"):
            if l.startswith("v "):
                V.append([float(x) for x in l.split()[1:4]])
            elif l.startswith("g "):
                g = l.split()[1]
            elif l.startswith("f "):
                F.append([int(x.split("/")[0]) - 1 for x in l.split()[1:]]); G.append(g)
        self.V = np.array(V, np.float64)
        self.quads = np.array(F, np.int64)
        self.groups = np.array(G)
        self.cache = {}

    def faces(self, group="body"):
        q = self.quads[self.groups == group]
        return np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])

    def target(self, name):
        if name not in self.cache:
            d = np.zeros_like(self.V)
            for l in open(self.data / "targets" / name):
                if not l.strip() or l.startswith("#"):
                    continue
                p = l.split()
                d[int(p[0])] = [float(p[1]), float(p[2]), float(p[3])]
            self.cache[name] = d
        return self.cache[name]

    def shaped(self, weights):
        V = self.V.copy()
        for n, w in weights.items():
            V += w * self.target(n)
        return V

    def joint(self, V, name):
        q = self.quads[self.groups == "joint-" + name]
        return V[np.unique(q)].mean(0)


def macro(gen, age, weight="averageweight"):
    """
    Genere ed età come li combina MakeHuman: i tre target «etnici» dello stesso genere ed età a 1/3 ciascuno (cioè
    nessuna etnia in particolare), più il target universale di muscoli e peso.
    """
    w = {f"macrodetails/{r}-{gen}-{age}.target": 1 / 3 for r in ("african", "asian", "caucasian")}
    w[f"macrodetails/universal-{gen}-{age}-averagemuscle-{weight}.target"] = 1.0
    return w


def to_app(P):
    """MakeHuman (Y su, davanti +Z, dm) → libreria (Z su, davanti −Y, mm)."""
    return np.stack([P[:, 0], -P[:, 2], P[:, 1]], 1) * UNIT


def compact(V, F):
    used = np.unique(F)
    remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(used))
    return V[used], remap[F]


def vertex_normals(V, F):
    n = np.zeros_like(V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    return n / np.maximum(1e-12, np.linalg.norm(n, axis=1, keepdims=True))


def region(V, F, mask):
    """Triangoli con tutti i vertici nella maschera, compattati."""
    keep = mask[F].all(1)
    return compact(V, F[keep])


def part(V, F, mask, max_pieces=2):
    """
    Una parte tagliata dal corpo: si tengono i pezzi più grandi (es. le due labbra), e ogni bordo del taglio si chiude
    a ventaglio dal suo centro, col verso giusto: la parte esce chiusa, pronta da stampare o da unire a un modello.
    """
    P, Fr = region(V, F, mask)
    if len(Fr) == 0:
        return P, Fr
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.concatenate([Fr[:, [0, 1]], Fr[:, [1, 2]], Fr[:, [2, 0]]])
    nc, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(P), len(P))), directed=False)
    size = np.bincount(lab[Fr[:, 0]], minlength=nc)
    keep_c = np.argsort(size)[::-1][:max_pieces]
    keep_c = [c for c in keep_c if size[c] >= 0.15 * size.max()]
    Fr = Fr[np.isin(lab[Fr[:, 0]], keep_c)]
    P, Fr = compact(P, Fr)
    # bordi: anelli percorsi al contrario, chiusi dal centro
    e = np.concatenate([Fr[:, [0, 1]], Fr[:, [1, 2]], Fr[:, [2, 0]]])
    _, inv, cnt = np.unique(np.sort(e, 1), axis=0, return_inverse=True, return_counts=True)
    bnd = e[cnt[inv.reshape(-1)] == 1]
    nxt = {int(b): int(a) for a, b in bnd}
    seen = set(); newP = []; newF = []
    for s0 in list(nxt):
        if s0 in seen:
            continue
        loop = [s0]; v = s0; ok = True
        while True:
            seen.add(v); w = nxt.get(v)
            if w is None:
                ok = False; break
            if w == s0:
                break
            if w in seen:
                ok = False; break
            loop.append(w); v = w
        if not ok or len(loop) < 3:
            continue
        c = len(P) + len(newP); newP.append(P[loop].mean(0))
        for k in range(len(loop)):
            newF.append([loop[k], loop[(k + 1) % len(loop)], c])
    if newP:
        P = np.concatenate([P, np.array(newP)]); Fr = np.concatenate([Fr, np.array(newF, np.int64)])
    return P, Fr


# ====================================================================== solidificazione (capelli, vestiti)
def solidify(V, F, normals, outer, inner):
    """
    Guscio chiuso da una regione di superficie: faccia esterna spostata di «outer» (per vertice) lungo la normale,
    faccia interna di −inner, pareti lungo il bordo. Orientato verso l'esterno.
    """
    Vr, Fr = compact(V, F)
    used = np.unique(F)
    N = normals[used]
    o = outer[used] if np.ndim(outer) else np.full(len(used), outer)
    i = inner[used] if np.ndim(inner) else np.full(len(used), inner)
    n = len(Vr)
    P = np.concatenate([Vr + N * o[:, None], Vr - N * i[:, None]])
    Fo = Fr; Fi = Fr[:, ::-1] + n
    e = np.concatenate([Fr[:, [0, 1]], Fr[:, [1, 2]], Fr[:, [2, 0]]])
    key = np.sort(e, 1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    b = e[cnt[inv.reshape(-1)] == 1]            # bordi nel verso dei triangoli esterni
    W = np.concatenate([np.stack([b[:, 1], b[:, 0], b[:, 0] + n], 1), np.stack([b[:, 1], b[:, 0] + n, b[:, 1] + n], 1)])
    return P, np.concatenate([Fo, Fi, W])


# ====================================================================== forme semplici (accessori)
def tube(path, r, seg=16, closed=False):
    """Tubo di raggio r lungo una polilinea (N × 3), tappi alle estremità se non chiuso."""
    path = np.asarray(path, np.float64)
    m = len(path)
    T = np.gradient(path, axis=0) if not closed else (np.roll(path, -1, 0) - np.roll(path, 1, 0))
    T /= np.maximum(1e-12, np.linalg.norm(T, axis=1, keepdims=True))
    up = np.array([0, 0, 1.0]) if abs(T[0, 2]) < 0.9 else np.array([1.0, 0, 0])
    P, F = [], []
    nrm = np.cross(T[0], up); nrm /= np.linalg.norm(nrm)
    for k in range(m):
        nrm = nrm - T[k] * (nrm @ T[k]); nrm /= np.linalg.norm(nrm)
        bi = np.cross(T[k], nrm)
        for s in range(seg):
            a = 2 * math.pi * s / seg
            P.append(path[k] + r * (math.cos(a) * nrm + math.sin(a) * bi))
    rings = m if closed else m - 1
    for k in range(rings):
        k2 = (k + 1) % m
        for s in range(seg):
            a, b = k * seg + s, k * seg + (s + 1) % seg
            c, d = k2 * seg + s, k2 * seg + (s + 1) % seg
            F += [[a, b, d], [a, d, c]]
    if not closed:
        P.append(path[0]); P.append(path[-1]); c0, c1 = len(P) - 2, len(P) - 1
        for s in range(seg):
            F.append([c0, (s + 1) % seg, s]); F.append([c1, (m - 1) * seg + s, (m - 1) * seg + (s + 1) % seg])
    return np.array(P), np.array(F, np.int64)


def lathe(profile, seg=48):
    """Solido di rivoluzione attorno a Z da [(r, z), …] (chiuso sopra e sotto)."""
    P, F = [], []
    for r, z in profile:
        for s in range(seg):
            t = 2 * math.pi * s / seg
            P.append([r * math.cos(t), r * math.sin(t), z])
    nr = len(profile)
    for k in range(nr - 1):
        for s in range(seg):
            a = k * seg + s; b = k * seg + (s + 1) % seg; c = (k + 1) * seg + s; d = (k + 1) * seg + (s + 1) % seg
            F += [[a, b, d], [a, d, c]]
    P.append([0, 0, profile[0][1]]); P.append([0, 0, profile[-1][1]])
    bot, top = len(P) - 2, len(P) - 1
    for s in range(seg):
        F.append([bot, (s + 1) % seg, s]); F.append([top, (nr - 1) * seg + s, (nr - 1) * seg + (s + 1) % seg])
    return np.array(P, np.float64), np.array(F, np.int64)


def merge(*ms):
    P, F, b = [], [], 0
    for p, f in ms:
        P.append(p); F.append(f + b); b += len(p)
    return np.concatenate(P), np.concatenate(F)


def rounded_rect(w, h, rad, n=10):
    pts = []
    for cx, cy, a0 in ((w / 2 - rad, h / 2 - rad, 0), (-w / 2 + rad, h / 2 - rad, 90), (-w / 2 + rad, -h / 2 + rad, 180), (w / 2 - rad, -h / 2 + rad, 270)):
        for k in range(n):
            a = math.radians(a0 + 90 * k / (n - 1))
            pts.append([cx + rad * math.cos(a), cy + rad * math.sin(a)])
    return np.array(pts)


# ====================================================================== scheletro semplice (per i vestiti)
BONES = [("pelvis", "spine-3", "busto1"), ("spine-3", "spine-1", "busto2"), ("spine-1", "neck", "busto3"),
         ("neck", "head", "collo"),
         ("l-shoulder", "l-elbow", "braccio-s"), ("r-shoulder", "r-elbow", "braccio-d"),
         ("l-elbow", "l-hand", "avambraccio-s"), ("r-elbow", "r-hand", "avambraccio-d"),
         ("l-upper-leg", "l-knee", "coscia-s"), ("r-upper-leg", "r-knee", "coscia-d"),
         ("l-knee", "l-ankle", "gamba-s"), ("r-knee", "r-ankle", "gamba-d"),
         ("l-ankle", "l-foot-2", "piede-s"), ("r-ankle", "r-foot-2", "piede-d"),
         ("l-hand", "l-finger-3-1", "mano-s"), ("r-hand", "r-finger-3-1", "mano-d"),
         ("l-clavicle", "l-shoulder", "spalla-s"), ("r-clavicle", "r-shoulder", "spalla-d")]


def bone_labels(base, V, idx):
    """Per ogni vertice: osso più vicino e posizione lungo l'osso (0 = inizio, 1 = fine)."""
    P = V[idx]
    best = np.full(len(P), np.inf); lab = np.empty(len(P), object); tt = np.zeros(len(P))
    for a, b, name in BONES:
        A = base.joint(V, a); B = base.joint(V, b)
        ab = B - A; t = np.clip(((P - A) @ ab) / max(1e-12, ab @ ab), 0, 1)
        d = np.linalg.norm(P - (A + t[:, None] * ab), axis=1)
        m = d < best
        best[m] = d[m]; lab[m] = name; tt[m] = t[m]
    return lab, tt


# ====================================================================== generatori
def item(name, key, sub, family, text, P, F, col=None):
    return {"name": name, "key": "makehuman/" + key, "sub": sub, "family": family, "text": text,
            "pos": to_app(P) if P is not None else None, "idx": F, "col": col}


def heads(base):
    out = []
    F = base.faces()
    macros = {"uomo": macro("male", "young"), "donna": macro("female", "young"),
              "uomo anziano": macro("male", "old"), "donna anziana": macro("female", "old")}
    shapes = {"ovale": "head-oval.target", "tonda": "head-round.target", "quadrata": "head-square.target",
              "triangolare": "head-triangular.target", "rettangolare": "head-rectangular.target",
              "a diamante": "head-diamond.target", "a triangolo rovesciato": "head-invertedtriangular.target"}
    for mn, mw in macros.items():
        for sn, st in shapes.items():
            V = base.shaped({**mw, "head/" + st: 1.0})
            ny = base.joint(V, "neck")[1] + 0.15
            P, Fh = part(V, F, V[:, 1] > ny)
            out.append(item(f"Testa {sn} ({mn})", f"testa-{sn}-{mn}".replace(" ", "-"), "parti-viso", "Umano",
                            f"head human face bust testa {sn}", P, Fh))
    return out


def target_zone(base, folder, prefix="", core=0.25):
    """
    La zona che MakeHuman stesso considera «naso», «bocca», «orecchio»: i vertici che i target di quella cartella
    muovono davvero (più di «core» volte lo spostamento tipico), così il taglio segue la parte e non un riquadro.
    """
    tot = np.zeros(len(base.V))
    for f in sorted((base.data / "targets" / folder).glob(prefix + "*.target")):
        tot += np.linalg.norm(base.target(f"{folder}/{f.name}"), axis=1)
    nz = tot[tot > 0]
    return tot > core * np.median(nz) if len(nz) else tot > 0


def face_part(base, kind):
    F = base.faces()
    V0 = base.V
    out = []
    zone = {"nasi": target_zone(base, "nose"), "orecchie": target_zone(base, "ears", "l-ear"),
            "bocche": target_zone(base, "mouth")}[kind]
    if kind == "nasi":
        var = {"dritto": {}, "aquilino": {"nose/nose-hump-incr.target": 1, "nose/nose-curve-convex.target": 0.6},
               "greco": {"nose/nose-greek-incr.target": 1}, "all'insù": {"nose/nose-point-up.target": 1, "nose/nose-curve-concave.target": 0.7},
               "largo": {"nose/nose-scale-horiz-incr.target": 1, "nose/nose-flaring-incr.target": 0.8},
               "stretto": {"nose/nose-scale-horiz-decr.target": 1, "nose/nose-nostrils-width-decr.target": 0.7},
               "lungo": {"nose/nose-scale-vert-incr.target": 1, "nose/nose-point-down.target": 0.5},
               "corto": {"nose/nose-scale-vert-decr.target": 1}, "prominente": {"nose/nose-scale-depth-incr.target": 1},
               "piatto": {"nose/nose-scale-depth-decr.target": 1, "nose/nose-flaring-incr.target": 0.5},
               "a patata": {"nose/nose-volume-incr.target": 1, "nose/nose-point-width-incr.target": 1},
               "sottile": {"nose/nose-volume-decr.target": 1, "nose/nose-point-width-decr.target": 1}}
        for n, w in var.items():
            V = base.shaped(w)
            body = np.unique(F)
            # punta del naso: il vertice più avanti al centro, fra gli occhi e la bocca
            eye = base.joint(V, "l-eye")
            cand = body[(np.abs(V[body, 0]) < 0.05) & (V[body, 1] < eye[1]) & (V[body, 1] > eye[1] - 0.7)]
            tip = V[cand[np.argmax(V[cand, 2])]]
            # base del naso: il punto del profilo più arretrato subito sotto la punta
            sub = cand[(V[cand, 1] < tip[1]) & (V[cand, 1] > tip[1] - 0.3)]
            sn = V[sub[np.argmin(V[sub, 2])]] if len(sub) else tip - np.array([0, 0.15, 0.15])
            zc = sn[2] - 0.03
            m = zone & (V[:, 2] > zc - 0.1)
            P, Fp = part(V, F, m, max_pieces=1)
            out.append(item(f"Naso {n}", f"naso-{n}".replace("'", "").replace(" ", "-"), "parti-viso", "Umano", f"nose face naso {n}", P, Fp))
    elif kind == "orecchie":
        var = {"normale": {}, "a punta": {"ears/l-ear-shape-pointed.target": 1}, "tondo": {"ears/l-ear-shape-round.target": 1},
               "quadrato": {"ears/l-ear-shape-square.target": 1}, "triangolare": {"ears/l-ear-shape-triangle.target": 1},
               "a sventola": {"ears/l-ear-wing-incr.target": 1}, "aderente": {"ears/l-ear-wing-decr.target": 1},
               "lobo grande": {"ears/l-ear-lobe-incr.target": 1}, "lobo piccolo": {"ears/l-ear-lobe-decr.target": 1},
               "grande": {"ears/l-ear-scale-incr.target": 1}, "piccolo": {"ears/l-ear-scale-decr.target": 1},
               "elfico": {"ears/l-ear-shape-pointed.target": 1, "ears/l-ear-scale-vert-incr.target": 1, "ears/l-ear-rot-backward.target": 0.5}}
        for n, w in var.items():
            V = base.shaped(w)
            head = base.joint(V, "head"); eye = base.joint(V, "l-eye")
            hv = np.unique(F); hv = hv[V[hv, 1] > base.joint(V, "neck")[1] + 0.2]
            side = hv[(V[hv, 0] > 0)]
            # piano della tempia: un po' dentro rispetto al punto più esterno della testa all'altezza dell'orecchio
            band = side[np.abs(V[side, 1] - eye[1] + 0.15) < 0.35]
            xmax = V[band, 0].max()
            xc = xmax - 0.32
            m = zone & (V[:, 0] > xc - 0.1)
            P, Fp = part(V, F, m)
            out.append(item(f"Orecchio {n} (sinistro)", f"orecchio-{n}".replace(" ", "-"), "parti-viso", "Umano", f"ear orecchio {n}", P, Fp))
    elif kind == "bocche":
        var = {"normale": {}, "carnosa": {"mouth/mouth-upperlip-volume-incr.target": 1, "mouth/mouth-lowerlip-volume-incr.target": 1},
               "sottile": {"mouth/mouth-upperlip-volume-decr.target": 1, "mouth/mouth-lowerlip-volume-decr.target": 1},
               "larga": {"mouth/mouth-scale-horiz-incr.target": 1}, "piccola": {"mouth/mouth-scale-horiz-decr.target": 1},
               "arco di cupido marcato": {"mouth/mouth-cupidsbow-incr.target": 1},
               "sorridente": {"mouth/mouth-angles-up.target": 1}, "imbronciata": {"mouth/mouth-angles-down.target": 1, "mouth/mouth-lowerlip-volume-incr.target": 0.5}}
        for n, w in var.items():
            V = base.shaped(w)
            eye = base.joint(V, "l-eye")
            body = np.unique(F)
            cand = body[(np.abs(V[body, 0]) < 0.05) & (V[body, 1] < eye[1] - 0.75) & (V[body, 1] > eye[1] - 1.3)]
            # labbra: i due punti più avanti del profilo sotto il naso; il taglio passa appena dietro gli angoli della bocca
            ztop = V[cand, 2].max()
            ylo = V[cand[np.argmax(V[cand, 2])], 1]
            m = zone & (V[:, 2] > ztop - 0.2)
            P, Fp = part(V, F, m)
            out.append(item(f"Bocca {n}", f"bocca-{n}".replace(" ", "-"), "parti-viso", "Umano", f"mouth lips bocca {n}", P, Fp))
    return out


def hands(base):
    F = base.faces(); out = []
    var = {"aperta": {}, "dita lunghe": {"armslegs/l-hand-fingers-length-incr.target": 1},
           "dita corte": {"armslegs/l-hand-fingers-length-decr.target": 1},
           "dita sottili": {"armslegs/l-hand-fingers-diameter-decr.target": 1},
           "dita grosse": {"armslegs/l-hand-fingers-diameter-incr.target": 1},
           "grande": {"armslegs/l-hand-scale-incr.target": 1}, "piccola": {"armslegs/l-hand-scale-decr.target": 1}}
    for n, w in var.items():
        V = base.shaped(w)
        wr = base.joint(V, "l-hand"); el = base.joint(V, "l-elbow")
        d = (wr - el) / np.linalg.norm(wr - el)
        m = ((V - (wr - d * 0.15)) @ d > 0) & (V[:, 0] > 0) & (np.linalg.norm(V - wr, axis=1) < 2.6)
        P, Fp = part(V, F, m)
        out.append(item(f"Mano {n} (sinistra)", f"mano-{n}".replace(" ", "-"), "parti-corpo", "Umano", f"hand mano {n}", P, Fp))
    return out


def bodies(base):
    F = base.faces(); out = []
    for gen, gn in (("male", "uomo"), ("female", "donna")):
        for age, an in (("young", ""), ("old", " anziano" if gen == "male" else " anziana"), ("child", " (bambino)" if gen == "male" else " (bambina)")):
            for wt, wn in (("minweight", "magro"), ("averageweight", "medio"), ("maxweight", "robusto")):
                if gen == "female":
                    wn = {"magro": "magra", "medio": "media", "robusto": "robusta"}[wn]
                V = base.shaped(macro(gen, age, wt))
                P, Fb = compact(V, F)
                out.append(item(f"Corpo {gn}{an} {wn}", f"corpo-{gen}-{age}-{wt}", "parti-corpo", "Umano",
                                f"person human body {'man' if gen == 'male' else 'woman'} corpo", P, Fb))
    return out


def busts(base):
    """
    Busti (testa, collo, spalle e petto, braccia tagliate alla spalla): la forma di un selfie o di una foto a mezzo
    busto, che i corpi interi e le teste da sole non coprono. Uomo/donna, giovane/anziano, magro/medio/robusto,
    con il taglio sotto al petto o a metà petto.
    """
    F = base.faces(); out = []
    for gen, gn in (("male", "uomo"), ("female", "donna")):
        for age, an in (("young", ""), ("old", " anziano" if gen == "male" else " anziana")):
            for wt, wn in (("minweight", "magro"), ("averageweight", "medio"), ("maxweight", "robusto")):
                if gen == "female":
                    wn = {"magro": "magra", "medio": "media", "robusto": "robusta"}[wn]
                V = base.shaped(macro(gen, age, wt))
                sh = abs(base.joint(V, "l-shoulder")[0] - base.joint(V, "r-shoulder")[0]) / 2
                cx = (base.joint(V, "l-shoulder")[0] + base.joint(V, "r-shoulder")[0]) / 2
                for cut, cn in (("spine-2", "sotto il petto"), ("spine-1", "a metà petto")):
                    y0 = base.joint(V, cut)[1]
                    # braccia via poco oltre il giunto della spalla (la posa di MakeHuman le tiene aperte)
                    mask = (V[:, 1] > y0) & (np.abs(V[:, 0] - cx) < sh * 1.18)
                    P, Fb = part(V, F, mask, max_pieces=1)
                    if len(Fb) == 0:
                        continue
                    out.append(item(f"Busto {gn}{an} {wn} ({cn})", f"busto-{gen}-{age}-{wt}-{cut}", "parti-corpo", "Umano",
                                    f"bust portrait selfie head shoulders chest {'man' if gen == 'male' else 'woman'} busto ritratto",
                                    P, Fb))
    return out


def feet(base):
    """Piede sinistro dalla caviglia in giù (un po' di gamba per il raccordo), in 6 varianti."""
    F = base.faces(); out = []
    var = {"normale": {}, "lungo": {"armslegs/l-foot-scale-depth-incr.target": 1},
           "corto": {"armslegs/l-foot-scale-depth-decr.target": 1}, "largo": {"armslegs/l-foot-scale-horiz-incr.target": 1},
           "stretto": {"armslegs/l-foot-scale-horiz-decr.target": 1}, "grande": {"armslegs/l-foot-scale-incr.target": 1}}
    for n, w in var.items():
        V = base.shaped(w)
        an = base.joint(V, "l-ankle"); kn = base.joint(V, "l-knee")
        m = (V[:, 1] < an[1] + 0.25 * (kn[1] - an[1])) & (V[:, 0] > 0)
        P, Fp = part(V, F, m)
        out.append(item(f"Piede {n} (sinistro)", f"piede-{n}", "parti-corpo", "Umano", f"foot piede {n}", P, Fp))
    return out


def eyes(base):
    """Bulbo dell'occhio (24 mm, la misura media adulta): liscio, e con la cornea in rilievo davanti (−Y)."""
    out = []
    P, Fs = lathe([(0.001, -1.0)] + [(math.sin(math.pi * k / 16), -math.cos(math.pi * k / 16)) for k in range(1, 16)] + [(0.001, 1.0)], 32)
    P = P[:, [0, 2, 1]] * 12.0                       # asse dei poli lungo Y, raggio 12 mm
    Fs = Fs[:, [0, 2, 1]]                            # lo scambio di assi inverte il verso: si rimette
    for n, bulge in (("Occhio", 0.0), ("Occhio con cornea", 1.5)):
        Q = P.copy()
        front = Q[:, 1] < -12.0 * 0.8
        Q[front, 1] -= bulge * ((-Q[front, 1] / 12.0 - 0.8) / 0.2)
        out.append({"pos": Q.astype(np.float32), "idx": Fs.astype(np.int32), "name": n, "key": "makehuman/" + n.lower().replace(" ", "-"),
                    "sub": "parti-viso", "family": "Umano", "text": "eye eyeball occhio"})
    return out


def hair(base):
    out = []
    F = base.faces()
    for gen, gn in (("male", "uomo"), ("female", "donna")):
        V = base.shaped(macro(gen, "young"))
        N = vertex_normals(V, F)
        head = base.joint(V, "head"); neck = base.joint(V, "neck"); eye = base.joint(V, "l-eye")
        brow = eye[1] + 0.25
        rel = V - head
        phi = np.degrees(np.arctan2(rel[:, 0], rel[:, 2]))     # 0 = davanti, ±180 = dietro
        aphi = np.abs(phi)
        headv = V[:, 1] > neck[1] + 0.1

        def hairline(front, temple, ear, back):
            return np.interp(aphi, [0, 45, 95, 180], [front, temple, ear, back])

        def make(name, line, thick, extra=None, sub="capelli", text="hair capelli"):
            m = headv & (V[:, 1] > line)
            Fr = F[m[F].all(1)]
            if len(Fr) < 10:
                return
            P, Fs = solidify(V, Fr, N, thick, 0.01)
            if extra is not None:
                P, Fs = merge((P, Fs), extra)
            out.append(item(f"Capelli {name.lower()} ({gn})" if sub == "capelli" else f"{name} ({gn})", f"capelli-{name}-{gen}".replace(" ", "-").lower(), sub, "Umano", text + " " + name.lower(), P, Fs))

        top = (V[:, 1] - brow).clip(0, None)
        line_std = hairline(brow + 0.45, brow + 0.3, eye[1] + 0.05, neck[1] + 0.45)
        make("Rasati", line_std, 0.03)
        make("Corti", line_std, 0.1 + 0.05 * (top > 0.6))
        back = (aphi > 100).astype(float)
        make("Medi", line_std, 0.2 + 0.12 * back)
        make("Voluminosi", line_std, 0.45 + 0.1 * (top > 0.5))
        mouth_y = eye[1] - 0.95
        line_bob = np.where(aphi > 70, np.interp(aphi, [70, 110, 180], [eye[1], mouth_y, mouth_y - 0.1]), line_std)
        make("Caschetto", line_bob, 0.22)
        # coda: tubo che scende dalla nuca
        nape = head + np.array([0, 0.75, -0.95])
        path = np.array([nape + np.array([0, -k * 0.25, -0.15 * math.sin(k / 3)]) for k in range(11)])
        make("Coda", line_std, 0.12, tube(path, 0.24, 20))
        bun_c = head + np.array([0, 1.05, -0.85])
        P, Fb = lathe([(0.001, -0.3), (0.25, -0.25), (0.33, 0), (0.25, 0.25), (0.001, 0.3)], 32)
        P = P[:, [0, 2, 1]] + bun_c
        make("Chignon", line_std, 0.12, (P, Fb))
    return out


def clothes(base):
    out = []
    F = base.faces()
    for gen, gn in (("male", "uomo"), ("female", "donna")):
        V = base.shaped(macro(gen, "young"))
        N = vertex_normals(V, F)
        allv = np.arange(len(V))
        lab, tt = bone_labels(base, V, allv)
        lab = np.array([x if x is not None else "" for x in lab])

        def sel(spec):
            m = np.zeros(len(V), bool)
            for part, lo, hi in spec:
                for side in (("-s", "-d") if not part.endswith(("-s", "-d")) and not part.startswith(("busto", "collo")) else ("",)):
                    m |= (lab == part + side) & (tt >= lo) & (tt <= hi)
            return m

        def make(name, spec, gap, thick, text, sub="abbigliamento"):
            m = sel(spec)
            Fr = F[m[F].all(1)]
            if len(Fr) < 20:
                return
            P, Fs = solidify(V, Fr, N, gap + thick, -gap)
            out.append(item(f"{name} ({gn})", f"vestito-{name}-{gen}".replace(" ", "-").lower(), sub, "Oggetti", text, P, Fs))

        torso = [("busto1", 0.15, 1.0), ("busto2", 0, 1), ("busto3", 0, 1), ("spalla", 0, 1)]
        make("Maglietta", torso + [("braccio", 0, 0.42)], 0.03, 0.03, "shirt t-shirt clothing maglietta")
        make("Maglia a maniche lunghe", torso + [("braccio", 0, 1), ("avambraccio", 0, 0.95)], 0.04, 0.04, "sweater shirt clothing maglia")
        make("Canottiera", [("busto1", 0.15, 1), ("busto2", 0, 1), ("busto3", 0, 0.75)], 0.02, 0.025, "vest tank top clothing canottiera")
        make("Giacca", [("busto1", 0, 1), ("busto2", 0, 1), ("busto3", 0, 1), ("spalla", 0, 1), ("braccio", 0, 1),
                        ("avambraccio", 0, 0.95), ("coscia", 0, 0.18)], 0.12, 0.08, "jacket coat clothing giacca")
        make("Pantaloni", [("busto1", 0.0, 0.45), ("coscia", 0, 1), ("gamba", 0, 0.92)], 0.04, 0.035, "trousers pants clothing pantaloni")
        make("Pantaloncini", [("busto1", 0.0, 0.45), ("coscia", 0, 0.5)], 0.04, 0.035, "shorts clothing pantaloncini")
        make("Scarpe", [("piede", 0, 1), ("gamba", 0.93, 1)], 0.06, 0.1, "shoe sneaker scarpe")
        for grp, name, text, g, t in (("helper-skirt", "Gonna", "skirt clothing gonna", 0.02, 0.03),
                                      ("helper-tights", "Collant", "tights clothing collant", 0.005, 0.01)):
            Fh = base.faces(grp)
            if len(Fh) == 0 or gen == "male":   # gonna e collant: solo sul corpo femminile
                continue
            Nh = vertex_normals(V, np.concatenate([F, Fh]))
            P, Fs = solidify(V, Fh, Nh, g + t, -g)
            out.append(item(f"{name} ({gn})", f"vestito-{name}-{gen}".lower(), "abbigliamento", "Oggetti", text, P, Fs))
    return out


def accessories(base):
    """In mm direttamente (pos già in coordinate della libreria): occhiali, cappelli, gioielli, orologio."""
    out = []

    def acc(name, key, sub, text, P, F):
        out.append({"name": name, "key": "makehuman/" + key, "sub": sub, "family": "Oggetti", "text": text, "pos": P, "idx": F, "col": None})

    for shape, fr in (("tondi", lambda: np.array([[24 * math.cos(a), 22 * math.sin(a)] for a in np.linspace(0, 2 * math.pi, 40, endpoint=False)])),
                      ("squadrati", lambda: rounded_rect(52, 40, 7))):
        parts = []
        for sx in (-1, 1):
            ring = fr(); ring[:, 0] += sx * 32
            parts.append(tube(np.stack([ring[:, 0], np.zeros(len(ring)), ring[:, 1]], 1), 1.6, 10, closed=True))
        parts.append(tube(np.array([[-8, 0, 6], [0, -2, 9], [8, 0, 6]]), 1.4, 10))
        for sx in (-1, 1):
            parts.append(tube(np.array([[sx * 58, 0, 4], [sx * 66, 40, 6], [sx * 68, 110, 4], [sx * 64, 135, -18]]), 1.4, 10))
        P, F = merge(*parts)
        acc(f"Occhiali {shape}", f"occhiali-{shape}", "accessori", "glasses sunglasses occhiali", P, F)
    P, F = lathe([(0.01, 0), (95, 0), (95, 30), (88, 70), (70, 105), (40, 125), (0.01, 130)], 48)
    P2, F2 = lathe([(95, -2), (100, -2), (100, 8), (95, 8)], 48)
    acc("Berretto", "berretto", "accessori", "hat cap beanie berretto", *merge((P, F), (P2, F2)))
    P, F = lathe([(0.01, 0), (175, 0), (175, 6), (100, 6), (98, 90), (90, 120), (0.01, 122)], 64)
    acc("Cappello con tesa", "cappello-tesa", "accessori", "hat cappello", P, F)
    def circle(R, n=96):
        return np.array([[R * math.cos(a), 0, R * math.sin(a)] for a in np.linspace(0, 2 * math.pi, n, endpoint=False)])
    acc("Anello", "anello", "accessori", "ring anello", *tube(circle(10), 1.3, 12, closed=True))
    acc("Bracciale", "bracciale", "accessori", "bracelet bracciale", *tube(circle(32), 3.0, 14, closed=True))
    case, cf = lathe([(0.01, 0), (20, 0), (20, 9), (17, 12), (0.01, 12)], 48)
    case = case[:, [0, 2, 1]] * np.array([1, -1, 1]) + np.array([0, -30, 0])   # quadrante verso −Y, sul cinturino
    acc("Orologio", "orologio", "accessori", "watch orologio", *merge(tube(circle(31), 4.0, 14, closed=True), (case, cf)))
    path = np.array([[110 * math.cos(a), 85 * math.sin(a), -55 * max(0.0, -math.sin(a)) ** 2] for a in np.linspace(0, 2 * math.pi, 120, endpoint=False)])
    P, F = tube(path, 2.0, 10, closed=True)
    pend, pf = lathe([(0.01, -16), (7, -12), (9, -6), (6, 0), (0.01, 2)], 24)
    acc("Collana con ciondolo", "collana", "accessori", "necklace collana", *merge((P, F), (pend + np.array([0, -85, -57]), pf)))
    return out


# ====================================================================== modello di testa per HeadFit
# punti di MediaPipe Face Mesh (478) usati per adattare la testa: indice → come trovare il vertice MakeHuman
LM = {
    1: "punta del naso", 168: "radice del naso", 152: "mento", 10: "fronte",
    33: "angolo esterno occhio destro", 133: "angolo interno occhio destro",
    362: "angolo interno occhio sinistro", 263: "angolo esterno occhio sinistro",
    61: "angolo destro della bocca", 291: "angolo sinistro della bocca", 13: "labbro superiore", 14: "labbro inferiore",
    234: "guancia destra (davanti all'orecchio)", 454: "guancia sinistra (davanti all'orecchio)",
    2: "base del naso", 98: "ala destra del naso", 327: "ala sinistra del naso",
    172: "mascella destra", 397: "mascella sinistra", 105: "sopracciglio destro", 334: "sopracciglio sinistro",
}
HEAD_TARGETS = ["head/head-oval.target", "head/head-round.target", "head/head-square.target", "head/head-triangular.target",
                "head/head-scale-depth-incr.target", "head/head-scale-depth-decr.target", "head/head-scale-horiz-incr.target",
                "head/head-scale-horiz-decr.target", "head/head-scale-vert-incr.target", "head/head-scale-vert-decr.target",
                "head/head-back-scale-depth-incr.target", "head/head-back-scale-depth-decr.target", "head/head-fat-incr.target",
                "nose/nose-scale-depth-incr.target", "nose/nose-scale-depth-decr.target", "nose/nose-scale-horiz-incr.target",
                "nose/nose-scale-vert-incr.target", "nose/nose-trans-up.target", "nose/nose-trans-down.target",
                "mouth/mouth-scale-horiz-incr.target", "mouth/mouth-scale-horiz-decr.target", "mouth/mouth-trans-up.target",
                "mouth/mouth-trans-down.target", "chin/chin-height-incr.target", "chin/chin-height-decr.target",
                "chin/chin-width-incr.target", "chin/chin-width-decr.target", "chin/chin-prominent-incr.target",
                "eyes/l-eye-trans-up.target", "eyes/r-eye-trans-up.target", "eyes/l-eye-trans-in.target", "eyes/r-eye-trans-in.target",
                "ears/l-ear-wing-incr.target", "ears/r-ear-wing-incr.target", "donna", "uomo", "anziano"]
COMPOSITE = {"donna": macro("female", "young"), "uomo": macro("male", "young"), "anziano": macro("male", "old")}


def head_landmarks(base, V, hv):
    """Vertici MakeHuman (fra quelli della testa) che corrispondono ai punti di MediaPipe: regole geometriche."""
    P = V[hv]
    eyeL = base.joint(V, "l-eye"); eyeR = base.joint(V, "r-eye")
    mid = np.abs(P[:, 0]) < 0.03

    def front_most(m):
        k = np.flatnonzero(m); return hv[k[np.argmax(P[k, 2])]]

    def nearest(pt, m=None):
        d = np.linalg.norm(P - pt, axis=1)
        if m is not None:
            d = np.where(m, d, np.inf)
        return hv[np.argmin(d)]

    tip = front_most(mid & (P[:, 1] < eyeL[1]) & (P[:, 1] > eyeL[1] - 0.7))
    ty = V[tip, 1]
    # profilo centrale davanti: per ogni altezza il vertice più avanti
    # profilo = superficie esterna: un vertice resta solo se nessun vertice centrale alla stessa altezza
    # (±0,03) sta più avanti di 0,02 (esclude narici, interno della bocca, occhi)
    cand = np.flatnonzero(mid & (P[:, 2] > eyeL[2] - 0.6))
    cy = P[cand, 1]; cz = P[cand, 2]
    keep = [k for k, y, z in zip(cand, cy, cz) if z >= cz[np.abs(cy - y) < 0.03].max() - 0.02]
    prof = np.array(keep)
    def at_height(y):
        k = prof[np.argmin(np.abs(P[prof, 1] - y))]; return hv[k]
    # punti sul profilo centrale: radice del naso (il più indietro fra gli occhi e la punta), base del naso,
    # labbra (i due più avanti sotto il naso), mento (il più in basso davanti)
    sel = prof[(P[prof, 1] > ty) & (P[prof, 1] < eyeL[1] + 0.1)]
    nasion = hv[sel[np.argmin(P[sel, 2])]]
    sel = prof[(P[prof, 1] < ty) & (P[prof, 1] > ty - 0.25)]
    subn = hv[sel[np.argmin(P[sel, 2])]]
    sel = prof[(P[prof, 1] < ty - 0.2) & (P[prof, 1] > ty - 0.45)]
    upl = hv[sel[np.argmax(P[sel, 2])]]
    sel = prof[(P[prof, 1] < V[upl, 1] - 0.08) & (P[prof, 1] > V[upl, 1] - 0.3)]
    lol = hv[sel[np.argmax(P[sel, 2])]]
    # mento (menton): il punto più basso del profilo ancora davanti (non sotto il mento verso il collo)
    sel = prof[(P[prof, 1] < V[lol, 1] - 0.2) & (P[prof, 2] > V[lol, 2] - 0.3)]
    chin = hv[sel[np.argmin(P[sel, 1])]] if len(sel) else at_height(V[lol, 1] - 0.6)
    forehead = at_height(eyeL[1] + 0.75)
    out = {1: tip, 168: nasion, 2: subn, 13: upl, 14: lol, 152: chin, 10: forehead}
    # occhi: angoli sulla superficie, a ±0,16 dal centro del bulbo in X, sull'altezza del bulbo
    for e, (inner, outer) in ((eyeR, (133, 33)), (eyeL, (362, 263))):
        s = np.sign(e[0])
        out[inner] = nearest(e + np.array([-s * 0.15, 0, 0.05]))
        out[outer] = nearest(e + np.array([s * 0.17, -0.01, -0.02]))
    # bocca: angoli = punti davanti più laterali all'altezza fra le labbra
    my = (V[upl, 1] + V[lol, 1]) / 2
    for s, k in ((-1, 61), (1, 291)):
        m = (np.abs(P[:, 1] - my) < 0.04) & (np.sign(P[:, 0]) == s) & (P[:, 2] > V[upl, 2] - 0.3) & (np.abs(P[:, 0]) < 0.35)
        cand = np.flatnonzero(m)
        # l'angolo è dove la superficie piega all'indietro: il più laterale con z ancora alta
        out[k] = hv[cand[np.argmax(np.abs(P[cand, 0]) + 0.3 * P[cand, 2])]] if len(cand) else nearest(np.array([s * 0.25, my, V[upl, 2] - 0.1]))
    for s, k in ((-1, 98), (1, 327)):
        out[k] = nearest(np.array([s * 0.17, ty - 0.12, V[tip, 2] - 0.2]))
    for s, k in ((-1, 105), (1, 334)):
        e = eyeR if s < 0 else eyeL
        out[k] = front_most((np.abs(P[:, 0] - e[0]) < 0.04) & (np.abs(P[:, 1] - (e[1] + 0.22)) < 0.06))
    # contorno: guancia all'altezza degli occhi un po' sotto, il punto più laterale davanti all'orecchio
    for s, k in ((-1, 234), (1, 454)):
        m = (np.abs(P[:, 1] - (eyeL[1] - 0.15)) < 0.06) & (np.sign(P[:, 0]) == s) & (P[:, 2] > eyeL[2] - 0.55)
        cand = np.flatnonzero(m); out[k] = hv[cand[np.argmax(np.abs(P[cand, 0]))]]
    for s, k in ((-1, 172), (1, 397)):
        m = (np.abs(P[:, 1] - (V[chin, 1] + 0.35)) < 0.06) & (np.sign(P[:, 0]) == s) & (P[:, 2] > eyeL[2] - 0.6)
        cand = np.flatnonzero(m); out[k] = hv[cand[np.argmax(np.abs(P[cand, 0]))]]
    return out


def head_model(base, out):
    """testa.bin: vertici della testa (mm, Z su), triangoli, forme (int16 in 1/100 mm), punti ↔ MediaPipe."""
    F = base.faces()
    V = base.V
    ny = base.joint(V, "neck")[1] + 0.05
    hm = V[:, 1] > ny
    keep = hm[F].all(1)
    hv = np.unique(F[keep])
    remap = -np.ones(len(V), np.int64); remap[hv] = np.arange(len(hv))
    Fh = remap[F[keep]]
    lm = head_landmarks(base, V, hv)
    P0 = to_app(V[hv]).astype(np.float32)
    # «anziano» rispetto a giovane: differenza fra i due (così è un'età, non un genere)
    
    def delta(t):
        if t in COMPOSITE:
            return sum(w * base.target(n) for n, w in COMPOSITE[t].items())
        return base.target(t)
    deltas = [to_app(delta(t)[hv]) for t in HEAD_TARGETS]
    D = np.stack(deltas)                                       # K × n × 3, mm
    Dq = np.round(D * 100).clip(-32767, 32767).astype("<i2")   # 1/100 mm
    lmk = sorted(lm)
    head = {"version": 1, "n": int(len(hv)), "t": int(len(Fh)), "k": len(HEAD_TARGETS), "targets": HEAD_TARGETS,
            "landmarks": [[int(k), int(remap[lm[k]])] for k in lmk], "names": {str(k): LM[k] for k in lmk},
            "license": "CC0 (MakeHuman)", "units": "mm, Z su, davanti -Y"}
    js = json.dumps(head, ensure_ascii=False).encode("utf-8")
    with open(out / "testa.bin", "wb") as f:
        f.write(struct.pack("<4sI", b"FD3H", len(js))); f.write(js)
        f.write(P0.astype("<f4").tobytes()); f.write(Fh.astype("<i4").tobytes()); f.write(Dq.tobytes())
    return head, P0, Fh, D, lm, hv


# ====================================================================== tutto
def build(data, out):
    out = Path(out); (out / "parti").mkdir(parents=True, exist_ok=True)
    base = Base(data)
    items = []
    for gen in (heads(base), face_part(base, "nasi"), face_part(base, "orecchie"), face_part(base, "bocche"),
                hands(base), feet(base), eyes(base), bodies(base), busts(base), hair(base), clothes(base), accessories(base)):
        items.extend(gen)
    plan = []
    for k, it in enumerate(items):
        fn = f"parti/{k:03d}.npz"
        np.savez_compressed(out / fn, pos=np.asarray(it["pos"], np.float32), idx=np.asarray(it["idx"], np.int32))
        plan.append({"kind": "mh", "key": it["key"], "name": it["name"], "text": it["text"], "license": "CC0",
                     "author": AUTHOR, "url": URL, "file": fn, "metric": True, "family_force": it["family"], "sub_force": it["sub"]})
    head_model(base, out)
    (out / "parti.json").write_text(json.dumps(plan, ensure_ascii=False))
    return plan


if __name__ == "__main__":
    p = build(sys.argv[1], sys.argv[2])
    from collections import Counter
    print(len(p), "parti:", dict(Counter(x["sub_force"] for x in p)))
