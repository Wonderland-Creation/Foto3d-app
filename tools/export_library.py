"""
Libreria pronta per Foto3D, formato 2: modelli 3D veri con licenza libera, controllati, messi in posa standard e
«descritti» come fa l'app, da pubblicare nella release «libreria-v2».

Standard d'ingresso (ogni modello deve passarli, altrimenti è scartato):
  - mesh pulita: vertici uniti, triangoli degeneri e doppi tolti, frammenti volanti minuscoli tolti; si misurano
    bordi aperti, spigoli non-manifold e pezzi separati (scheda «q»);
  - posa canonica: Z in su, piano di simmetria verticale (se c'è) portato su X = 0, così il davanti è ±Y;
    simmetria di rotazione riconosciuta (vasi, tazze, ruote) → scheda «sym»;
  - misura reale: oggetti scansionati in mm veri; gli altri portati alla misura tipica della loro categoria
    (tabella REAL_MM) o, se ignota, a 100 mm → scheda «real», «sizeSrc»;
  - famiglia con pesi (gli ibridi, es. robot = Umano + Duri), sottofamiglia (duri, morbidi, veicoli, astronavi,
    architettura, parti del corpo…) e licenza obbligatoria (solo CC0, CC-BY, CC-BY-SA);
  - con CLIP (facoltativo, se installato) la famiglia si decide anche guardando il modello, e si scartano scene,
    stanze e quadri piatti che non servono come riferimento.

Impronte (formato 2): 24 viste = 8 azimut (ogni 45°) × 3 alzi (ELS); per ogni vista sagoma 96×96, rapporto
larghezza/altezza, mappa di profondità 32×32 e, se c'è TripoSG, impronta DINOv2 da 1024 valori.

Fonti
  - Google Scanned Objects (Google Research, CC-BY 4.0): ~1000 oggetti di casa scansionati, in metri, Z su
  - Objaverse 1.0 / LVIS (Allen AI): modelli Sketchfab per categoria, SOLO licenze CC0, CC-BY, CC-BY-SA

Tre fasi (lanciate da GitHub, vedi .github/workflows/apk.yml):
  python export_library.py piano   OUT        → OUT/piano.json (elenco dei modelli da preparare)
  python export_library.py pezzo   OUT i n    → prepara i modelli i, i+n, i+2n… in OUT/pezzo_i/
  python export_library.py unisci  OUT        → OUT/libreria/: index.json, sil.bin, aspect.bin, depth.bin, dino.bin,
                                                dscale.bin, anteprime.bin, modelli_K.bin, ATTRIBUZIONI.txt
  python export_library.py prova   OUT        → controlli interni (render, sagome, simmetrie, formati) senza internet

Formati (little endian), N modelli, V = 24 viste, vista v = alzo·8 + azimut (azimut = 45°·(v % 8), alzo = ELS[v / 8]):
  sil.bin      N·V·1152 byte: sagoma 96×96 a bit (bit k = pixel k = riga·96 + colonna, 64 bit per «long»)
  aspect.bin   N·V float32: larghezza/altezza della sagoma
  depth.bin    N·V·1024 int8: profondità 32×32 nello stesso riquadro della sagoma; −128 = vuoto; altrimenti
               (profondità − media) / lato del riquadro · 127 (positivo = più vicino alla camera)
  dino.bin     N·V·1024 int8: impronta normalizzata, valore = q · scala
  dscale.bin   N·V float32: scala di ogni impronta
  anteprime.bin JPEG 96×96 uno dopo l'altro (posizione in index.json), vista THUMB_VIEW
  modelli_K.bin mesh dell'app (Mesh.save) compressa gzip, una dopo l'altra (file, posizione e lunghezza in index.json)
Il render, la sagoma, la profondità e la preparazione dell'immagine sono copiati da Library.kt, LibMatch.kt e
TripoSgEngine.kt: le impronte calcolate qui e quelle calcolate dal telefono sono confrontabili.
"""
import gzip
import io
import json
import math
import os
import shutil
import struct
import sys
import tempfile
import time
import traceback
import urllib.parse
import zipfile
from pathlib import Path

import numpy as np

try:
    from numba import njit
except Exception:  # senza numba (prove locali): stesso codice, più lento
    def njit(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f

FORMAT = 2                  # viste, sagome e profondità (LibMatch.Format)
PACK = 3                    # file della release: 3 = sil/depth/dino compressi (.gz) e impronte ridotte (PCA)
PCA_DIM = 256               # impronte da 1024 a 256 numeri: errore medio sul coseno ~0,007 (misurato sulla v2)
AZ = 8                      # azimut ogni 45°
ELS = (5.0, 22.0, 45.0)     # alzi della camera (gradi): quasi di fronte, da foto a mano, dall'alto
VIEWS = AZ * len(ELS)
THUMB_VIEW = 1 * AZ + 1     # alzo 22°, azimut 45°
SIL, DEPTH, DIM = 96, 32, 1024
RENDER = 256
FACES_MAX = 40000           # triangoli per modello (base da adattare: più dettaglio del formato 1)
OBJ_PER_CAT = 5             # Objaverse: modelli per categoria LVIS (alcuni verranno scartati dal controllo)
OBJ_PER_CAT_HUMAN = 32      # categorie umane: l'Umano era il dominio più povero (299 modelli nella v2)
HUMAN_CATS = set(("person man woman boy girl child baby statue bust figurine doll mannequin head hand skull "
                  "soldier knight robot warrior human face foot sculpture").split())
OBJ_MAX = 6500
GLB_MAX_BYTES = 25_000_000
PART_MAX = 1_500_000_000    # byte per file modelli_K.bin (limite GitHub: 2 GB per file)
LICENSES = {"cc0": "CC0", "by": "CC-BY 4.0", "by-sa": "CC-BY-SA 4.0"}
FUEL = "https://fuel.gazebosim.org/1.0"
GSO_COLLECTION = "Scanned Objects by Google Research"

# Simmetria: l'errore dello specchio (distanza media fra la superficie specchiata e quella vera, in frazione della
# diagonale) si confronta col «rumore» del campionamento, cioè l'errore fra due campionamenti diversi dello stesso modello
SYM_PLANE_K, SYM_PLANE_ADD = 1.6, 0.003
SYM_ROT_K, SYM_ROT_ADD = 1.4, 0.002
FRAG_AREA = 0.002           # pezzi separati più piccoli di questa frazione della superficie: via


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def view_angles(v):
    return (v % AZ) * 45.0, ELS[v // AZ]


# ====================================================================== render (copia di Library.render)
@njit(cache=True)
def _render(pos, idx, col, has_col, az, el, size):
    a = math.radians(az); e = math.radians(el)
    rx = np.float32(math.cos(a)); ry = np.float32(math.sin(a))
    dx = np.float32(-math.sin(a) * math.cos(e)); dy = np.float32(math.cos(a) * math.cos(e)); dz = np.float32(-math.sin(e))
    ux = np.float32(-math.sin(a) * math.sin(e)); uy = np.float32(math.cos(a) * math.sin(e)); uz = np.float32(math.cos(e))
    n = pos.shape[0]
    sx = np.empty(n, np.float32); sy = np.empty(n, np.float32); sd = np.empty(n, np.float32)
    scale = np.float32(size * 0.42)
    half = np.float32(size / 2.0)
    for i in range(n):
        x = pos[i, 0]; y = pos[i, 1]; z = pos[i, 2]
        sx[i] = half + (x * rx + y * ry) * scale
        sy[i] = half - (x * ux + y * uy + z * uz) * scale
        sd[i] = -(x * dx + y * dy + z * dz)
    zb = np.full(size * size, -3.4e38, np.float32)
    rgb = np.zeros(size * size * 3, np.float32); al = np.zeros(size * size, np.float32)
    lx = -dx * np.float32(0.6) + ux * np.float32(0.6) + rx * np.float32(0.3)
    ly = -dy * np.float32(0.6) + uy * np.float32(0.6) + ry * np.float32(0.3)
    lz = -dz * np.float32(0.6) + uz * np.float32(0.6)
    ll = math.sqrt(lx * lx + ly * ly + lz * lz)
    for t in range(idx.shape[0]):
        i0 = idx[t, 0]; i1 = idx[t, 1]; i2 = idx[t, 2]
        ax = pos[i1, 0] - pos[i0, 0]; ay = pos[i1, 1] - pos[i0, 1]; az2 = pos[i1, 2] - pos[i0, 2]
        bx = pos[i2, 0] - pos[i0, 0]; by = pos[i2, 1] - pos[i0, 1]; bz = pos[i2, 2] - pos[i0, 2]
        nx = ay * bz - az2 * by; ny = az2 * bx - ax * bz; nz = ax * by - ay * bx
        nl = math.sqrt(nx * nx + ny * ny + nz * nz)
        if nl < 1e-12:
            continue
        nx /= nl; ny /= nl; nz /= nl
        shade = 0.35 + 0.65 * abs(nx * lx + ny * ly + nz * lz) / ll
        x0 = min(max(int(min(sx[i0], sx[i1], sx[i2])), 0), size - 1); x1 = min(max(int(max(sx[i0], sx[i1], sx[i2])), 0), size - 1)
        y0 = min(max(int(min(sy[i0], sy[i1], sy[i2])), 0), size - 1); y1 = min(max(int(max(sy[i0], sy[i1], sy[i2])), 0), size - 1)
        den = (sy[i1] - sy[i2]) * (sx[i0] - sx[i2]) + (sx[i2] - sx[i1]) * (sy[i0] - sy[i2])
        if abs(den) < 1e-9:
            continue
        for py in range(y0, y1 + 1):
            for pxx in range(x0, x1 + 1):
                fx = pxx + 0.5; fy = py + 0.5
                w0 = ((sy[i1] - sy[i2]) * (fx - sx[i2]) + (sx[i2] - sx[i1]) * (fy - sy[i2])) / den
                w1 = ((sy[i2] - sy[i0]) * (fx - sx[i2]) + (sx[i0] - sx[i2]) * (fy - sy[i2])) / den
                w2 = 1 - w0 - w1
                if w0 < 0 or w1 < 0 or w2 < 0:
                    continue
                d = w0 * sd[i0] + w1 * sd[i1] + w2 * sd[i2]
                q = py * size + pxx
                if d <= zb[q]:
                    continue
                zb[q] = d; al[q] = 1.0
                for ch in range(3):
                    base = (w0 * col[i0, ch] + w1 * col[i1, ch] + w2 * col[i2, ch]) if has_col else 0.78
                    rgb[q * 3 + ch] = min(max(base * shade, 0.0), 1.0)
    return rgb, al, zb


def normalized(pos):
    mn = pos.min(0); mx = pos.max(0)
    c = (mn + mx) / 2
    s = 2.0 / max(1e-6, float((mx - mn).max()))
    return ((pos - c) * s).astype(np.float32)


def render(pos, idx, col, az, el, size=RENDER):
    has = col is not None
    c = col.astype(np.float32) if has else np.zeros((1, 3), np.float32)
    return _render(pos.astype(np.float32), idx.astype(np.int64), c, has, float(az), float(el), size)


def crop_box(alpha, w, h):
    """Riquadro quadrato attorno al soggetto (come LibMatch.cropBox): x0, y0 dell'angolo, lato, rapporto l/a."""
    a = alpha.reshape(h, w) > 0.5
    ys, xs = np.nonzero(a)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    bw = x1 - x0 + 1; bh = y1 - y0 + 1
    side = float(max(bw, bh))
    return (np.float32(x0 - (side - bw) / 2.0), np.float32(y0 - (side - bh) / 2.0), np.float32(side), bw / bh)


def silhouette(alpha, w, h, res=SIL):
    """Copia di LibMatch.silhouette: sagoma res×res (0/1) e larghezza/altezza."""
    a = alpha.reshape(h, w) > 0.5
    out = np.zeros(res * res, np.uint8)
    box = crop_box(alpha, w, h)
    if box is None:
        return out, 1.0
    bx, by, side, asp = box
    for gy in range(res):
        y = int(np.float32(by + (gy + 0.5) * side / res))
        if not 0 <= y < h:
            continue
        for gx in range(res):
            x = int(np.float32(bx + (gx + 0.5) * side / res))
            if 0 <= x < w and a[y, x]:
                out[gy * res + gx] = 1
    return out, float(asp)


def depth_map(zb, alpha, w, h, size=RENDER, res=DEPTH):
    """Copia di LibMatch.depthMap: profondità res×res nel riquadro della sagoma, relativa e in scala col riquadro."""
    out = np.full(res * res, -128, np.int8)
    box = crop_box(alpha, w, h)
    if box is None:
        return out
    bx, by, side, _ = box
    a = alpha.reshape(h, w) > 0.5
    z = zb.reshape(h, w)
    vals = np.full(res * res, np.nan, np.float64)
    step = side / res
    for gy in range(res):
        ya = int(math.floor(by + gy * step)); yb = int(math.floor(by + (gy + 1) * step))
        ya = max(ya, 0); yb = min(max(yb, ya + 1), h)
        for gx in range(res):
            xa = int(math.floor(bx + gx * step)); xb = int(math.floor(bx + (gx + 1) * step))
            xa = max(xa, 0); xb = min(max(xb, xa + 1), w)
            if xa >= w or ya >= h:
                continue
            m = a[ya:yb, xa:xb]
            n = (yb - ya) * (xb - xa)
            c = int(m.sum())
            if c * 4 >= n and c > 0:
                vals[gy * res + gx] = float(z[ya:yb, xa:xb][m].max())
    ok = ~np.isnan(vals)
    if not ok.any():
        return out
    mean = vals[ok].mean()
    side_units = float(side) / (size * 0.42)  # lato del riquadro in unità del modello normalizzato
    q = np.round((vals[ok] - mean) / max(1e-6, side_units) * 127.0).clip(-127, 127)
    out[ok] = q.astype(np.int8)
    return out


def white_rgb(rgb, al):
    a = np.repeat(al, 3)
    return rgb * a + (1 - a)


class Encoder:
    """Lettore d'immagine di TripoSG (lo stesso file ONNX che scarica il telefono) + preparazione di TripoSgEngine.pixels."""

    def __init__(self, d):
        import onnxruntime as ort
        meta = json.loads((Path(d) / "meta.json").read_text())
        im = meta.get("image", {})
        self.crop = int((im.get("size") or [224])[0])
        self.mean = np.array(im.get("mean") or [0.485, 0.456, 0.406], np.float32)
        self.std = np.array(im.get("std") or [0.229, 0.224, 0.225], np.float32)
        so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.ses = ort.InferenceSession(str(Path(d) / "image_encoder.onnx"), so, providers=["CPUExecutionProvider"])
        self.tag = encoder_tag(meta)

    def embed(self, rgb_white, size=RENDER):
        img = rgb_white.reshape(size, size, 3)
        off = (size - self.crop) // 2
        c = img[off:off + self.crop, off:off + self.crop]
        x = ((c - self.mean) / self.std).transpose(2, 0, 1)[None].astype(np.float32)
        o = self.ses.run(None, {"pixel_values": x})[0]
        e = o.reshape(-1)[:o.shape[-1]].astype(np.float64)
        return (e / max(1e-6, float(np.linalg.norm(e)))).astype(np.float32)


def encoder_tag(meta):
    """Identità del lettore d'immagine: se cambia, le impronte vanno rifatte (stessa regola di Library.encoderTag)."""
    im = meta.get("image", {}) or {}
    size = (im.get("size") or [224])[0]
    return f"dinov2-{size}-{meta.get('encoder_version', 1)}"


# ====================================================================== CLIP (facoltativo): famiglia e scarti
# Formato 3: per famiglia conta la frase che somiglia di più (non la somma: le famiglie con più frasi non sono
# favorite). Meccanica con frasi strette: nella v2 «a machine component» attirava qualsiasi oggetto grigio senza
# colori (armadi, microfoni, scarpe, scatole), finiti in Meccanica a centinaia.
CLIP_PROMPTS = {
    "Umano": ["a 3D model of a person", "a statue of a human", "a sculpted human head or bust", "a human hand",
              "a humanoid character", "a figurine of a person", "a human face"],
    "Veicoli": ["a 3D model of a car", "a 3D model of a truck or a bus", "a 3D model of an airplane", "a 3D model of a boat",
                "a 3D model of a spaceship", "a 3D model of a motorcycle or a bicycle", "a 3D model of a train"],
    "Meccanica": ["a metal machine part such as a gear, a bolt or a bracket", "a hand tool such as a wrench, a hammer or a screwdriver",
                  "an industrial pipe fitting or valve", "a power tool such as a drill"],
    "Natura": ["a 3D model of an animal", "a 3D model of a bird", "a 3D model of a plant or a flower", "a 3D model of a tree",
               "a rock or a stone", "a fruit or a vegetable", "food on a plate"],
    "Oggetti": ["a piece of furniture", "a cup, a mug or a bowl", "a bottle or a jar", "a product package or a box",
                "a shoe", "a toy", "an electronic gadget", "a kitchen utensil", "a decoration or an ornament",
                "a bag or a backpack", "a building or a house", "a piece of clothing", "a hat or a helmet",
                "a musical instrument", "a lamp", "a household object"],
    "_scarto": ["a 3D scene of a room interior", "a large terrain landscape", "a flat picture on a plane",
                "a collection of many unrelated objects", "an empty blank image"],
}
CLIP_PRIOR = {"Meccanica": 0.6}  # correzione della tendenza vista nella v2


class Clip:
    def __init__(self):
        import open_clip
        import torch
        self.torch = torch
        self.model, _, self.prep = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
        self.model.eval()
        tok = open_clip.get_tokenizer("ViT-B-32")
        self.labels, texts = [], []
        for fam, ps in CLIP_PROMPTS.items():
            for p in ps:
                self.labels.append(fam); texts.append(p)
        with torch.no_grad():
            t = self.model.encode_text(tok(texts))
            self.text = t / t.norm(dim=-1, keepdim=True)

    def families(self, rgb_white, size=RENDER):
        from PIL import Image
        im = Image.fromarray((rgb_white.reshape(size, size, 3) * 255).clip(0, 255).astype(np.uint8))
        with self.torch.no_grad():
            f = self.model.encode_image(self.prep(im)[None])
            f = f / f.norm(dim=-1, keepdim=True)
            lg = (100.0 * f @ self.text.T)[0].numpy()
        best = {}
        for lab, v in zip(self.labels, lg):
            best[lab] = max(best.get(lab, -1e9), float(v))
        labs = list(best)
        z = np.array([best[k] for k in labs]); z = np.exp(z - z.max())
        z = z * np.array([CLIP_PRIOR.get(k, 1.0) for k in labs])
        z = z / z.sum()
        return {k: float(v) for k, v in zip(labs, z)}


def make_clip():
    if os.environ.get("FOTO3D_CLIP", "1") != "1":
        return None
    try:
        c = Clip()
        log("CLIP pronto: famiglie anche dall'aspetto, scarto di scene e quadri piatti")
        return c
    except Exception as e:
        log("CLIP non disponibile, famiglie solo dalle parole:", type(e).__name__, str(e)[:120])
        return None


# ====================================================================== descrizione (24 viste)
def describe(pos, idx, col, enc, clip=None):
    """Come Library.describe: 24 viste, sagome 96, rapporti, profondità 32, impronte, anteprima, (CLIP)."""
    norm = normalized(pos)
    sils = np.zeros((VIEWS, SIL * SIL), np.uint8); asp = np.zeros(VIEWS, np.float32)
    dep = np.zeros((VIEWS, DEPTH * DEPTH), np.int8)
    embs = np.zeros((VIEWS, DIM), np.float32) if enc else None
    thumb = None; clip_fam = None
    for v in range(VIEWS):
        az, el = view_angles(v)
        rgb, al, zb = render(norm, idx, col, az, el)
        sils[v], asp[v] = silhouette(al, RENDER, RENDER)
        dep[v] = depth_map(zb, al, RENDER, RENDER)
        wr = None
        if v == THUMB_VIEW:
            from PIL import Image
            wr = white_rgb(rgb, al)
            im = (wr.reshape(RENDER, RENDER, 3) * 255).clip(0, 255).astype(np.uint8)
            b = io.BytesIO(); Image.fromarray(im).resize((96, 96), Image.LANCZOS).save(b, "JPEG", quality=82)
            thumb = b.getvalue()
            if clip is not None:
                try:
                    clip_fam = clip.families(wr)
                except Exception as e:
                    log("  CLIP non riuscito:", e)
        if enc:
            embs[v] = enc.embed(wr if wr is not None else white_rgb(rgb, al))
    return sils, asp, dep, embs, thumb, clip_fam


def mesh_bytes(pos, idx, col):
    """Formato di Mesh.save (magic «FD3M», nv, nt, colori sì/no, posizioni, indici, colori)."""
    pos = np.ascontiguousarray(pos, np.float32); idx = np.ascontiguousarray(idx, np.int32)
    head = struct.pack("<iiii", 0x4D334446, len(pos), len(idx), 1 if col is not None else 0)
    body = pos.tobytes() + idx.tobytes() + (np.ascontiguousarray(col, np.float32).tobytes() if col is not None else b"")
    return head + body


# ====================================================================== caricamento dei modelli
def load_any(path, y_up):
    """File 3D → (pos, idx, col) con Z su. I colori della texture diventano colori ai vertici."""
    import trimesh
    sc = trimesh.load(str(path), force="scene", process=False)
    parts = sc.dump(concatenate=False) if hasattr(sc, "dump") else [sc]
    P, I, C = [], [], []
    base = 0
    for m in parts:
        if not hasattr(m, "faces") or len(m.faces) == 0:
            continue
        col = None
        try:
            vis = m.visual
            if getattr(vis, "kind", None) == "texture":
                vis = vis.to_color()
            vc = getattr(vis, "vertex_colors", None)
            if vc is not None and len(vc) == len(m.vertices):
                col = np.asarray(vc, np.float32)[:, :3] / 255.0
        except Exception:
            col = None
        if col is None:
            col = np.full((len(m.vertices), 3), 0.78, np.float32)
        P.append(np.asarray(m.vertices, np.float64)); I.append(np.asarray(m.faces, np.int64) + base); C.append(col)
        base += len(m.vertices)
    if not P:
        raise RuntimeError("nessun triangolo")
    pos = np.concatenate(P); idx = np.concatenate(I); col = np.concatenate(C)
    if y_up:  # glTF: Y su, davanti +Z  →  app: Z su, davanti −Y
        pos = np.stack([pos[:, 0], -pos[:, 2], pos[:, 1]], 1)
    return pos, idx, col


def simplify(pos, idx, col):
    if len(idx) > FACES_MAX:
        import fast_simplification
        from scipy.spatial import cKDTree
        p2, f2 = fast_simplification.simplify(pos.astype(np.float32), idx.astype(np.int32), 1.0 - FACES_MAX / len(idx))
        _, near = cKDTree(pos).query(p2)
        return np.asarray(p2, np.float64), np.asarray(f2, np.int64), col[near]
    return compact(pos, idx, col)


def compact(pos, idx, col):
    used = np.unique(idx)
    remap = -np.ones(len(pos), np.int64); remap[used] = np.arange(len(used))
    return pos[used], remap[idx], (col[used] if col is not None else None)


# ====================================================================== standard 1: mesh pulita
def face_areas(pos, idx):
    a = pos[idx[:, 1]] - pos[idx[:, 0]]; b = pos[idx[:, 2]] - pos[idx[:, 0]]
    return 0.5 * np.linalg.norm(np.cross(a, b), axis=1)


def clean_mesh(pos, idx, col):
    """
    Vertici uniti, triangoli degeneri e doppi via, frammenti volanti via. Torna la mesh pulita e la scheda di qualità:
    open = frazione di spigoli di bordo, nm = frazione di spigoli non-manifold, parts = pezzi rimasti, tight = chiusa.
    """
    pos = np.asarray(pos, np.float64); idx = np.asarray(idx, np.int64)
    diag = float(np.linalg.norm(pos.max(0) - pos.min(0)))
    if diag <= 0 or len(idx) == 0:
        raise RuntimeError("modello vuoto")
    q = np.round(pos / (diag * 1e-6)).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    pos = pos[first]; col = col[first] if col is not None else None
    idx = inv[idx]
    # degeneri: indici ripetuti o area nulla
    ok = (idx[:, 0] != idx[:, 1]) & (idx[:, 1] != idx[:, 2]) & (idx[:, 0] != idx[:, 2])
    idx = idx[ok]
    ar = face_areas(pos, idx)
    keep = ar > (diag * 1e-7) ** 2
    idx = idx[keep]; ar = ar[keep]
    # doppi (stessi tre vertici, in qualsiasi ordine)
    _, uq = np.unique(np.sort(idx, axis=1), axis=0, return_index=True)
    uq.sort()
    idx = idx[uq]; ar = ar[uq]
    if len(idx) < 4:
        raise RuntimeError("troppo pochi triangoli")
    # pezzi separati (vertici collegati dai triangoli) e quelli minuscoli
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    nv = len(pos)
    e = np.concatenate([idx[:, [0, 1]], idx[:, [1, 2]], idx[:, [2, 0]]])
    g = coo_matrix((np.ones(len(e), np.int8), (e[:, 0], e[:, 1])), shape=(nv, nv))
    ncomp, lab = connected_components(g, directed=False)
    fl = lab[idx[:, 0]]
    carea = np.bincount(fl, weights=ar, minlength=ncomp)
    tot = float(carea.sum())
    big = carea >= FRAG_AREA * tot
    dropped = float(carea[~big].sum() / max(tot, 1e-30))
    idx = idx[big[fl]]
    pos, idx, col = compact(pos, idx, col)
    pos, idx, col, holes = fill_holes(pos, idx, col, diag)
    # spigoli: bordo (1 triangolo) e non-manifold (> 2)
    e = np.sort(np.concatenate([idx[:, [0, 1]], idx[:, [1, 2]], idx[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    ne = max(1, len(cnt))
    q = {"open": round(float((cnt == 1).sum() / ne), 4), "nm": round(float((cnt > 2).sum() / ne), 4),
         "parts": int(big.sum()), "drop": round(dropped, 4), "holes": int(holes)}
    q["tight"] = bool(q["open"] == 0 and q["nm"] == 0)
    q["score"] = round(max(0.0, 1.0 - 0.5 * min(1.0, q["open"] * 10) - 0.5 * min(1.0, q["nm"] * 20)), 3)
    return pos, idx, col, q


def fill_holes(pos, idx, col, diag):
    """
    Chiude i buchi: ogni anello di bordo semplice (nessun vertice con due bordi in uscita), non troppo lungo e quasi
    piano, si chiude con un ventaglio dal suo centro, orientato come i triangoli vicini. Torna la mesh e i buchi chiusi.
    I bordi «aperti per scelta» (foglie, piani, gusci sottili enormi o storti) restano come sono.
    """
    tri_e = np.concatenate([idx[:, [0, 1]], idx[:, [1, 2]], idx[:, [2, 0]]])
    und = np.sort(tri_e, axis=1)
    _, inv, cnt = np.unique(und, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    bnd = tri_e[cnt[inv] == 1]           # bordi, nel verso del loro triangolo
    if len(bnd) == 0:
        return pos, idx, col, 0
    # il buco si percorre al contrario: per il bordo a→b il triangolo nuovo è (b, a, centro)
    out_count = np.bincount(bnd[:, 1], minlength=len(pos))
    nxt = {}
    for a, b in bnd:
        nxt[int(b)] = int(a)              # da b si prosegue verso a (verso opposto al triangolo)
    seen = set(); new_p, new_c, new_t = [], [], []
    base = len(pos); filled = 0
    for start in list(nxt):
        if start in seen:
            continue
        loop = [start]; v = start; ok = True
        while True:
            seen.add(v)
            if out_count[v] != 1:
                ok = False
            w = nxt.get(v)
            if w is None:
                ok = False; break
            if w == start:
                break
            if w in seen or len(loop) > 400:
                ok = False; break
            loop.append(w); v = w
        if not ok or len(loop) < 3:
            continue
        P = pos[loop]
        per = float(np.linalg.norm(np.roll(P, -1, 0) - P, axis=1).sum())
        if per > 3.0 * diag:  # buco grande quanto il pezzo: probabilmente aperto per scelta
            continue
        c = P.mean(0)
        _, sv, vt = np.linalg.svd(P - c, full_matrices=False)
        flat = float(np.abs((P - c) @ vt[2]).max())
        if flat > 0.12 * per / math.pi + 1e-12:
            continue
        ci = base + len(new_p)
        new_p.append(c)
        if col is not None:
            new_c.append(col[loop].mean(0))
        for k in range(len(loop)):
            a, b = loop[k], loop[(k + 1) % len(loop)]
            new_t.append((a, b, ci))
        filled += 1
    if not filled:
        return pos, idx, col, 0
    pos = np.concatenate([pos, np.array(new_p)])
    if col is not None:
        col = np.concatenate([col, np.array(new_c, col.dtype)])
    idx = np.concatenate([idx, np.array(new_t, np.int64)])
    return pos, idx, col, filled


def check_quality(pos, q):
    """Scarti: non-manifold diffuso (mesh rotta), modello piatto come un foglio (quadri, decal), troppo frammentato."""
    ext = pos.max(0) - pos.min(0)
    if q["nm"] > 0.2:
        raise RuntimeError(f"mesh rotta (spigoli non-manifold {q['nm']:.0%})")
    if ext.min() < 0.002 * ext.max():
        raise RuntimeError("modello piatto (quadro o decal)")
    if q["parts"] > 400:
        raise RuntimeError(f"troppi pezzi separati ({q['parts']})")


# ====================================================================== standard 2: posa canonica e simmetrie
def surface_samples(pos, idx, n=3000, seed=0):
    ar = face_areas(pos, idx)
    p = ar / max(ar.sum(), 1e-30)
    rng = np.random.default_rng(seed)
    f = rng.choice(len(idx), size=n, p=p)
    u = rng.random(n); v = rng.random(n)
    sw = u + v > 1; u[sw] = 1 - u[sw]; v[sw] = 1 - v[sw]
    a = pos[idx[f, 0]]; b = pos[idx[f, 1]]; c = pos[idx[f, 2]]
    return a + (b - a) * u[:, None] + (c - a) * v[:, None]


def _chamfer(tree, pts, diag):
    d, _ = tree.query(pts)
    return float(d.mean() / diag)


def symmetry(pos, idx):
    """
    Piano di simmetria verticale (normale orizzontale ad angolo th) e simmetria di rotazione attorno a Z.
    Torna (tipo, errore in multipli del rumore di campionamento, th in gradi, centro x, centro y).
    tipo: "rot", "piano" o "no".
    """
    from scipy.spatial import cKDTree
    pts = surface_samples(pos, idx)
    diag = float(np.linalg.norm(pts.max(0) - pts.min(0))) or 1.0
    tree = cKDTree(pts)
    c = pts.mean(0)
    rel = pts - c
    noise = _chamfer(tree, surface_samples(pos, idx, seed=1), diag)

    def rot_err(deg):
        r = math.radians(deg); cr, sr = math.cos(r), math.sin(r)
        q = np.stack([rel[:, 0] * cr - rel[:, 1] * sr, rel[:, 0] * sr + rel[:, 1] * cr, rel[:, 2]], 1) + c
        return _chamfer(tree, q, diag)

    rot = max(rot_err(a) for a in (31.0, 67.0, 113.0, 157.0))
    if rot < noise * SYM_ROT_K + SYM_ROT_ADD:
        return "rot", rot / max(noise, 1e-9), 0.0, float(c[0]), float(c[1])

    def plane_err(th):
        t = math.radians(th); nx, ny = math.cos(t), math.sin(t)
        d = rel[:, 0] * nx + rel[:, 1] * ny
        q = pts - 2 * d[:, None] * np.array([nx, ny, 0.0])
        return _chamfer(tree, q, diag)

    coarse = [(plane_err(th), th) for th in np.arange(0.0, 180.0, 2.5)]
    best_e = min(e for e, _ in coarse)
    # piani quasi buoni quanto il migliore (es. scatola: due piani): si sceglie quello che gira meno il modello
    cand = [th for e, th in coarse if e <= best_e * 1.1 + 1e-4]
    th0 = min(cand, key=lambda t: min(abs(t), abs(t - 90.0), abs(t - 180.0)))
    fine = [(plane_err(th), th) for th in np.arange(th0 - 2.5, th0 + 2.51, 0.5)]
    e, th = min(fine)
    # errore restituito in multipli del rumore: ~1 = simmetria perfetta
    if e < noise * SYM_PLANE_K + SYM_PLANE_ADD:
        return "piano", e / max(noise, 1e-9), float(th % 180.0), float(c[0]), float(c[1])
    return "no", e / max(noise, 1e-9), 0.0, float(c[0]), float(c[1])


def canonical(pos, idx):
    """
    Posa canonica: Z su (già fatto al caricamento), appoggiato a Z = 0, centrato in X-Y.
    Se c'è un piano di simmetria verticale lo porta su X = 0 (davanti/dietro = ±Y), girando il meno possibile.
    """
    t, err, th, cx, cy = symmetry(pos, idx)
    p = pos.copy()
    p[:, 0] -= cx; p[:, 1] -= cy
    if t == "piano":
        # normale del piano a th: la si porta sull'asse X; tra th e th−180 si sceglie la rotazione più piccola
        rot = -th if th <= 90.0 else 180.0 - th
        r = math.radians(rot); cr, sr = math.cos(r), math.sin(r)
        x = p[:, 0] * cr - p[:, 1] * sr; y = p[:, 0] * sr + p[:, 1] * cr
        p[:, 0] = x; p[:, 1] = y
        # piccolo ritocco: il piano passa per il centro del contorno in X
        p[:, 0] -= (p[:, 0].max() + p[:, 0].min()) / 2
    else:
        rot = 0.0
    p[:, 2] -= p[:, 2].min()
    sym = {"t": t, "e": round(err, 2)}
    if t == "piano":
        sym["rot"] = round(rot, 1) + 0.0
    return p, sym


# ====================================================================== standard 3: misura reale
# lato più lungo tipico, mm (per i modelli senza misura vera). Le parole si cercano in categoria, nome ed etichette.
REAL_MM = {
    "car": 4500, "truck": 7000, "bus": 12000, "van": 5000, "tractor": 4000, "motorcycle": 2100, "bicycle": 1750,
    "bike": 1750, "scooter": 1800, "train": 20000, "tram": 25000, "airplane": 35000, "plane": 35000, "jet": 20000,
    "helicopter": 12000, "boat": 6000, "ship": 80000, "submarine": 60000, "tank": 8000, "rocket": 40000,
    "skateboard": 800, "wheel": 650, "tire": 650,
    "chair": 900, "table": 1500, "desk": 1400, "sofa": 2000, "couch": 2000, "bed": 2000, "lamp": 600, "shelf": 1800,
    "cabinet": 1200, "bench": 1500, "stool": 600, "door": 2100, "window": 1200,
    "mug": 120, "cup": 110, "glass": 140, "bottle": 300, "bowl": 180, "plate": 260, "vase": 300, "pot": 250,
    "pan": 450, "kettle": 250, "teapot": 250, "spoon": 180, "fork": 190, "knife": 230, "jar": 160, "can": 120,
    "box": 300, "basket": 400, "bucket": 300,
    "shoe": 290, "sneaker": 290, "boot": 320, "hat": 300, "cap": 280, "helmet": 300, "glasses": 145,
    "sunglasses": 145, "bag": 400, "backpack": 480, "handbag": 330, "wallet": 110, "watch": 240, "ring": 22,
    "necklace": 450, "earring": 40, "bracelet": 75, "belt": 1000, "glove": 260, "sock": 250, "shirt": 750,
    "jacket": 750, "dress": 1100, "trousers": 1050, "pants": 1050, "skirt": 600, "scarf": 1500, "tie": 1450,
    "phone": 150, "smartphone": 150, "laptop": 340, "keyboard": 440, "mouse": 110, "camera": 130, "headphones": 200,
    "remote": 180, "television": 1200, "tv": 1200, "monitor": 600, "speaker": 250, "clock": 300,
    "screw": 40, "bolt": 60, "nut": 15, "wrench": 250, "hammer": 330, "screwdriver": 230, "pliers": 200,
    "drill": 280, "saw": 600, "gear": 80, "bearing": 50, "pipe": 1000, "valve": 150, "faucet": 250, "key": 60,
    "lock": 70, "padlock": 70, "battery": 60, "pump": 400,
    "dog": 700, "cat": 450, "horse": 2400, "cow": 2500, "pig": 1200, "sheep": 1300, "bear": 2000, "lion": 2500,
    "tiger": 2700, "elephant": 6000, "giraffe": 5000, "zebra": 2300, "monkey": 600, "bird": 250, "duck": 450,
    "chicken": 400, "owl": 450, "penguin": 700, "rabbit": 400, "squirrel": 400, "fish": 300, "shark": 4000,
    "whale": 15000, "dolphin": 2500, "frog": 100, "turtle": 400, "snake": 1500, "butterfly": 80, "bee": 15,
    "spider": 50, "crab": 200, "lobster": 450, "deer": 1800, "dinosaur": 10000,
    "tree": 8000, "flower": 300, "plant": 500, "mushroom": 100, "rock": 400, "stone": 200, "shell": 80,
    "apple": 80, "banana": 200, "orange": 80, "lemon": 80, "pear": 100, "carrot": 180, "pumpkin": 350, "bread": 300,
    "egg": 57, "cake": 250,
    "person": 1750, "man": 1780, "woman": 1650, "child": 1200, "boy": 1400, "girl": 1400, "baby": 650,
    "head": 230, "skull": 210, "hand": 190, "foot": 260, "ear": 65, "nose": 55, "bust": 600, "statue": 1800,
    "figurine": 200, "doll": 350, "mannequin": 1800, "robot": 1800, "knight": 1800, "soldier": 1800,
    "house": 10000, "building": 20000, "tower": 30000, "castle": 50000, "church": 30000, "bridge": 50000,
    "guitar": 1000, "violin": 600, "piano": 1500, "drum": 500, "ball": 220, "football": 220, "basketball": 240,
    "teddy": 350, "toy": 250, "book": 240, "pen": 140, "pencil": 180, "scissors": 200, "umbrella": 900,
    # formato 3: categorie LVIS frequenti che nella v2 restavano senza misura
    "ashtray": 120, "axe": 700, "barrel": 900, "basketball": 240, "bat": 850, "beanie": 250, "bell": 150,
    "blender": 400, "blanket": 1500, "broom": 1300, "bucket": 300, "burger": 110, "cactus": 400, "calculator": 160,
    "camel": 2800, "candle": 150, "candy": 30, "cannon": 2500, "cassette": 100, "cauldron": 500, "chalice": 200,
    "cheese": 120, "chess": 90, "chest": 900, "chopsticks": 230, "cigarette": 85, "cockroach": 35, "coconut": 150,
    "compass": 70, "cone": 700, "cookie": 70, "corn": 200, "crate": 500, "crayon": 90, "croissant": 140, "crown": 200,
    "crowbar": 600, "cupcake": 70, "cushion": 450, "dagger": 300, "dice": 16, "donut": 90, "doughnut": 90,
    "dumbbell": 350, "envelope": 230, "eraser": 50, "fan": 400, "fire": 600, "flashlight": 200, "flag": 900,
    "frisbee": 270, "goblet": 180, "grenade": 110, "gun": 220, "pistol": 200, "rifle": 1000, "sword": 1000,
    "shield": 700, "hamburger": 110, "handle": 150, "headset": 200, "hourglass": 200, "jacket": 750, "jean": 1050,
    "jug": 250, "kayak": 3500, "ladder": 2000, "lantern": 300, "lightbulb": 110, "lipstick": 80, "mailbox": 500,
    "mask": 220, "microphone": 200, "microwave": 500, "mirror": 600, "mop": 1300, "napkin": 330, "notebook": 250,
    "oar": 2000, "paddle": 2000, "pillow": 600, "pineapple": 300, "pipe": 1000, "pizza": 300, "pot": 250,
    "pretzel": 120, "printer": 450, "pumpkin": 350, "radio": 300, "refrigerator": 1800, "robe": 1200, "rope": 1000,
    "sandal": 270, "sandwich": 150, "saucer": 150, "sausage": 150, "shovel": 1200, "sink": 600, "skull": 210,
    "sofa": 2000, "soup": 150, "statue": 1800, "steak": 200, "suitcase": 650, "sunflower": 1500, "tape": 100,
    "teapot": 250, "telephone": 220, "tissue": 200, "toaster": 300, "toilet": 700, "toothbrush": 190, "towel": 700,
    "tray": 450, "trophy": 350, "trunk": 900, "turnip": 120, "typewriter": 450, "vest": 650, "videotape": 190,
    "violin": 600, "wagon": 1500, "walrus": 3000, "watermelon": 300, "whistle": 60, "windmill": 15000,
}


def words_of(text):
    t = text.lower()
    for ch in "_-/,.;:()[]{}'\"":
        t = t.replace(ch, " ")
    return t.split()


def real_size(text):
    ws = words_of(text)
    for w in ws:  # la parola che compare per prima vince (di solito la categoria)
        base = w[:-1] if w.endswith("s") and w[:-1] in REAL_MM else w
        if base in REAL_MM:
            return float(REAL_MM[base]), base
    return None, None


# ====================================================================== standard 4: famiglie e sottofamiglie
FAMILY_WORDS = {
    "Natura": "animal dog cat bird fish horse cow pig sheep bear lion tiger elephant giraffe zebra monkey frog turtle snake "
              "insect butterfly bee spider shark whale dolphin deer duck chicken owl penguin rabbit mouse squirrel tree flower "
              "plant leaf mushroom fruit apple banana orange lemon pear vegetable carrot broccoli pumpkin rock stone shell "
              "dinosaur crab lobster octopus seahorse bread cake food egg cactus coral wolf fox",
    "Veicoli": "car truck bus train tram boat ship airplane plane jet helicopter bicycle bike motorcycle scooter tractor "
               "van ambulance tank submarine rocket wagon cart vehicle sled skateboard wheel spaceship starship spacecraft",
    "Meccanica": "screw bolt nut wrench hammer drill saw pliers screwdriver tool gear engine pipe valve hinge lock key "
                 "spanner clamp vise faucet bearing chain spring machine pump battery bracket flange pulley",
    "Umano": "person man woman boy girl child baby statue bust figurine doll mannequin head hand skull soldier knight "
             "robot warrior human face body character ear nose foot arm leg torso people lady gentleman king queen "
             "princess prince wizard witch elf dwarf zombie pirate ninja samurai viking astronaut cowboy chef "
             "sculpture portrait avatar humanoid",
    "Oggetti": "chair table cup mug bottle bowl vase lamp box bag shoe hat helmet glasses phone laptop toy book clock "
               "furniture container house building teddy plush stuffed sofa couch bed shelf cabinet closet desk stool "
               "bench pillow cushion blanket towel curtain jar jug teapot kettle plate saucer tray basket bucket crate "
               "barrel suitcase backpack handbag wallet umbrella candle lantern lightbulb microphone headset radio "
               "television tv monitor keyboard remote camera calculator printer microwave toaster refrigerator blender "
               "speaker cassette videotape guitar violin piano drum trumpet ball basketball football frisbee dice chess "
               "trophy crown ring necklace bracelet watch earring sunglasses sandal sneaker boot sock glove scarf jacket "
               "shirt dress robe vest jean trousers skirt cap beanie mask package carton can ashtray mirror sink toilet "
               "mailbox lamp pen pencil eraser notebook envelope scissors toothbrush lipstick perfume cup candy cookie",
}
SUB_WORDS = {
    # oggetti morbidi o d'uso: regole più dolci
    "morbidi": "plush teddy pillow cushion bag backpack handbag shoe sneaker boot sock glove hat cap scarf towel "
               "blanket shirt jacket dress trousers pants skirt cloth clothing tie",
    "abbigliamento": "shirt jacket dress trousers pants skirt coat hoodie sweater scarf tie glove sock hat cap",
    "accessori": "glasses sunglasses watch ring necklace earring bracelet belt buckle wallet handbag backpack bag "
                 "helmet crown jewelry",
    "veicoli": "car truck bus train tram boat ship airplane plane jet helicopter bicycle bike motorcycle scooter "
               "tractor van ambulance tank submarine wagon cart vehicle",
    "astronavi": "spaceship starship spacecraft rocket satellite ufo shuttle",
    "architettura": "house building tower castle church bridge temple wall arch column skyscraper",
    "robot": "robot mech android cyborg",
    "parti-viso": "face head skull ear nose mouth lips eye",
    "parti-corpo": "hand foot arm leg torso finger",
    "capelli": "hair hairstyle wig beard",
}
SUB_FAMILY = {"morbidi": "Oggetti", "abbigliamento": "Oggetti", "accessori": "Oggetti", "veicoli": "Veicoli",
              "astronavi": "Veicoli", "architettura": "Oggetti", "robot": "Umano", "parti-viso": "Umano",
              "parti-corpo": "Umano", "capelli": "Umano"}


def _hits(ws, words):
    s = set(words.split())
    return sum(1 for w in ws if w in s or (w.endswith("s") and w[:-1] in s))


def family_weights(text):
    """Pesi per famiglia dalle parole (somma 1) e sottofamiglie trovate."""
    ws = words_of(text)
    raw = {f: float(_hits(ws, w)) for f, w in FAMILY_WORDS.items()}
    subs = [s for s, w in SUB_WORDS.items() if _hits(ws, w) > 0]
    if "robot" in subs:  # ibrido: struttura da Umano, superficie da Oggetti duri
        raw["Umano"] += 1.0; raw["Oggetti"] += 1.0
    for sb in subs:      # la sottofamiglia rafforza la sua famiglia (orsacchiotto = oggetto morbido, non animale)
        if sb != "robot":
            raw[SUB_FAMILY[sb]] += 0.5
    tot = sum(raw.values())
    if tot == 0:
        return {"Oggetti": 1.0}, subs
    return {f: round(v / tot, 3) for f, v in raw.items() if v > 0}, subs


def decide_family(text, clip_fam):
    """Famiglia principale, pesi e sottofamiglia. Con CLIP: metà parole, metà aspetto; senza parole: solo aspetto."""
    kw, subs = family_weights(text)
    fam = dict(kw)
    if clip_fam:
        cf = {k: v for k, v in clip_fam.items() if not k.startswith("_")}
        s = sum(cf.values()) or 1.0
        cf = {k: v / s for k, v in cf.items()}
        # con le parole (categoria LVIS curata a mano, nome) l'aspetto pesa poco: le parole sbagliano di rado
        has_kw = any(_hits(words_of(text), w) for w in FAMILY_WORDS.values())
        a = 0.3 if has_kw else 1.0
        fam = {k: (1 - a) * kw.get(k, 0.0) + a * cf.get(k, 0.0) for k in set(kw) | set(cf)}
        fam = {k: round(v, 3) for k, v in sorted(fam.items(), key=lambda x: -x[1]) if v >= 0.05}
    primary = max(fam, key=fam.get)
    sub = next((s for s in subs if SUB_FAMILY[s] == primary), None) or (subs[0] if subs else None)
    if sub is None and primary in ("Oggetti", "Veicoli", "Meccanica"):
        sub = "duri"
    return primary, fam, sub


def nice(name):
    return " ".join(name.replace("_", " ").split())[:80]


# ====================================================================== fase 1: piano
def http_json(url, tries=4):
    import requests
    for k in range(tries):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.json()
        except Exception as e:
            if k == tries - 1:
                raise
            log("riprovo", url, e); time.sleep(5 * (k + 1))


def plan_gso():
    out, seen = [], set()
    q = urllib.parse.quote(f"collections:{GSO_COLLECTION}")
    for url_t in (f"{FUEL}/models?page={{p}}&per_page=100&q={q}", f"{FUEL}/GoogleResearch/models?page={{p}}&per_page=100"):
        for page in range(1, 40):
            try:
                js = http_json(url_t.format(p=page))
            except Exception as e:
                log("Fuel non risponde:", e); js = None
            if not js:
                break
            for m in js:
                nm = m.get("name"); own = m.get("owner", "GoogleResearch")
                if nm and own == "GoogleResearch" and nm not in seen:
                    seen.add(nm)
                    out.append({"kind": "gso", "key": f"gso/{nm}", "name": nice(nm), "text": nm,
                                "license": "CC-BY 4.0", "author": "Google Research",
                                "url": f"https://app.gazebosim.org/GoogleResearch/fuel/models/{urllib.parse.quote(nm)}",
                                "file": f"{FUEL}/GoogleResearch/models/{urllib.parse.quote(nm)}.zip", "metric": True})
        if out:
            break
    log(f"Google Scanned Objects: {len(out)} modelli")
    return out


def plan_objaverse(limit):
    import objaverse
    lvis = objaverse.load_lvis_annotations()
    cats = sorted(lvis)
    def human(c):
        return any(w in HUMAN_CATS for w in words_of(c))
    cand = {}
    for c in cats:
        for uid in sorted(lvis[c])[:(90 if human(c) else 15)]:
            cand.setdefault(uid, c)
    ann = objaverse.load_annotations(list(cand))
    out, per = [], {}
    for uid in sorted(cand, key=lambda u: (cand[u], u)):
        a = ann.get(uid) or {}
        lic = a.get("license")
        if lic not in LICENSES:
            continue
        glb = ((a.get("archives") or {}).get("glb") or {})
        if (glb.get("size") or 0) > GLB_MAX_BYTES or (glb.get("faceCount") or 0) > 600_000:
            continue
        c = cand[uid]
        if per.get(c, 0) >= (OBJ_PER_CAT_HUMAN if human(c) else OBJ_PER_CAT):
            continue
        per[c] = per.get(c, 0) + 1
        user = a.get("user") or {}
        nm = a.get("name") or c
        tags = " ".join((t.get("name") or "") for t in (a.get("tags") or []) if isinstance(t, dict))[:300]
        out.append({"kind": "obj", "key": f"objaverse/{uid}", "uid": uid, "name": nice(f"{nm}"), "category": c,
                    "text": f"{c} {nm} {tags}", "license": LICENSES[lic],
                    "author": user.get("displayName") or user.get("username") or "",
                    "url": a.get("viewerUrl") or f"https://sketchfab.com/3d-models/{uid}", "metric": False})
        if len(out) >= limit:
            break
    log(f"Objaverse (CC0/CC-BY/CC-BY-SA, {OBJ_PER_CAT} per categoria): {len(out)} modelli")
    return out


def cmd_plan(out):
    out.mkdir(parents=True, exist_ok=True)
    gso = []
    try:
        gso = plan_gso()
    except Exception:
        traceback.print_exc()
    obj = []
    try:
        obj = plan_objaverse(OBJ_MAX + (300 if len(gso) < 500 else 0))
    except Exception:
        traceback.print_exc()
    items = gso + obj
    if len(items) < 50:
        raise SystemExit(f"troppo pochi modelli trovati ({len(items)}): fonti non raggiungibili?")
    # parti del corpo, del viso, capelli, vestiti e accessori generati da export_parts.py (MakeHuman CC0)
    if (out / "parti.json").exists():
        parts = json.loads((out / "parti.json").read_text())
        items = parts + items
        log(f"parti MakeHuman: {len(parts)}")
    (out / "piano.json").write_text(json.dumps(items, ensure_ascii=False))
    log(f"piano: {len(items)} modelli")


# ====================================================================== fase 2: un pezzo
def fetch_gso(it, tmp):
    import requests
    z = tmp / "m.zip"
    for k in range(4):
        try:
            with requests.get(it["file"], stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(z, "wb") as f:
                    shutil.copyfileobj(r.raw, f, 1 << 20)
            break
        except Exception:
            if k == 3:
                raise
            time.sleep(5 * (k + 1))
    d = tmp / "x"; zipfile.ZipFile(z).extractall(d)
    objs = sorted(d.rglob("*.obj"), key=lambda p: (0 if p.parent.name == "meshes" else 1, -p.stat().st_size))
    if not objs:
        raise RuntimeError("zip senza OBJ")
    pos, idx, col = load_any(objs[0], y_up=False)
    return pos * 1000.0, idx, col  # metri → mm


def load_part(out, it):
    """Parte generata da export_parts.py (MakeHuman CC0): npz con posizioni in mm e triangoli; colore pelle o tessuto."""
    d = np.load(out / it["file"])
    pos = d["pos"].astype(np.float32); idx = d["idx"].astype(np.int64).reshape(-1, 3)
    tone = {"capelli": (0.25, 0.17, 0.11), "abbigliamento": (0.32, 0.40, 0.55), "accessori": (0.55, 0.55, 0.58)}
    c = tone.get(it.get("sub_force"), (0.85, 0.68, 0.58))
    col = np.tile(np.array(c, np.float32), (len(pos), 1))
    return pos, idx, col


def prepare(pos, idx, col, it, enc, clip):
    """Tutti gli standard su un modello caricato: torna la voce dell'indice (senza posizioni nei file) e i dati."""
    pos, idx, col, q = clean_mesh(pos, idx, col)
    check_quality(pos, q)
    pos, idx, col = simplify(pos, idx, col)
    if len(idx) < 4:
        raise RuntimeError("troppo pochi triangoli")
    pos, sym = canonical(pos, idx)
    text = it.get("text") or it.get("name", "")
    ext = pos.max(0) - pos.min(0)
    if it.get("metric"):
        real, src = float(ext.max()), "misurata"
    else:
        real, word = real_size(text)
        src = f"tipica ({word})" if real else "ignota"
        real = real or 100.0
        pos = pos * (real / max(1e-9, float(ext.max())))
    ext = pos.max(0) - pos.min(0)
    sils, asp, dep, embs, thumb, clip_fam = describe(pos, idx, col, enc, clip)
    if sils.sum() < VIEWS * 40:
        raise RuntimeError("viste vuote")
    # scarto solo se «scena» vince nettamente su tutte le famiglie (nella v3 la soglia al 50% ne buttava 281, anche buoni)
    if clip_fam:
        sc = clip_fam.get("_scarto", 0.0)
        best_fam = max((v for k, v in clip_fam.items() if not k.startswith("_")), default=0.0)
        if sc > 0.8 and sc > 3.0 * best_fam:
            raise RuntimeError(f"scena o quadro piatto (CLIP {sc:.0%})")
    fam, weights, sub = decide_family(text, clip_fam)
    # parti generate (MakeHuman): famiglia e sottofamiglia note, non si indovinano
    if it.get("family_force"):
        fam = it["family_force"]; weights = {fam: 1.0}
        sub = it.get("sub_force") or sub
    e = {k2: it[k2] for k2 in ("key", "name", "license", "author", "url")}
    e.update(family=fam, fam=weights, size=[round(float(v), 1) for v in ext], real=round(real, 1), sizeSrc=src,
             sym=sym, q=q, tri=int(len(idx)))
    if sub:
        e["sub"] = sub
    return e, pos, idx, col, sils, asp, dep, embs, thumb


def cmd_piece(out, i, n):
    items = json.loads((out / "piano.json").read_text())[i::n]
    enc_dir = os.environ.get("FOTO3D_ENCODER_DIR", "")
    enc = Encoder(enc_dir) if enc_dir and (Path(enc_dir) / "image_encoder.onnx").exists() else None
    clip = make_clip()
    log(f"pezzo {i}/{n}: {len(items)} modelli · impronte {'sì' if enc else 'NO (TripoSG non pubblicato)'}")
    pd = out / f"pezzo_{i}"; pd.mkdir(parents=True, exist_ok=True)
    mf = open(pd / "modelli.bin", "wb"); th = open(pd / "anteprime.bin", "wb")
    sil_all, asp_all, dep_all, emb_all, entries = [], [], [], [], []
    scarti = {}
    obj_paths = {}
    obj_uids = [it["uid"] for it in items if it["kind"] == "obj"]
    t0 = time.time()
    for k, it in enumerate(items):
        tmp = Path(tempfile.mkdtemp())
        try:
            if it["kind"] == "gso":
                pos, idx, col = fetch_gso(it, tmp)
            elif it["kind"] == "mh":
                pos, idx, col = load_part(out, it)
            else:
                if it["uid"] not in obj_paths:
                    import objaverse
                    pos_k = obj_uids.index(it["uid"])
                    group = obj_uids[pos_k:pos_k + 40]
                    for p in obj_paths.values():
                        Path(p).unlink(missing_ok=True)
                    obj_paths = objaverse.load_objects(uids=group, download_processes=8)
                pos, idx, col = load_any(obj_paths[it["uid"]], y_up=True)
            e, pos, idx, col, sils, asp, dep, embs, thumb = prepare(pos, idx, col, it, enc, clip)
            blob = gzip.compress(mesh_bytes(pos, idx, col), 6)
            e.update(o=mf.tell(), b=len(blob), to=th.tell(), tb=len(thumb))
            mf.write(blob); th.write(thumb)
            sil_all.append(sils); asp_all.append(asp); dep_all.append(dep)
            if enc:
                emb_all.append(embs)
            entries.append(e)
        except Exception as ex:
            why = str(ex).split("(")[0].strip()[:40] or type(ex).__name__
            scarti[why] = scarti.get(why, 0) + 1
            log(f"  scartato {it['key']}: {type(ex).__name__}: {str(ex)[:160]}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        if (k + 1) % 20 == 0:
            el = time.time() - t0
            log(f"  {k + 1}/{len(items)} · ok {len(entries)} · {el / (k + 1):.1f} s/modello · mancano ~{el / (k + 1) * (len(items) - k - 1) / 60:.0f} min")
    for p in obj_paths.values():
        Path(p).unlink(missing_ok=True)
    mf.close(); th.close()
    np.save(pd / "sil.npy", np.array(sil_all, np.uint8).reshape(-1, VIEWS, SIL * SIL))
    np.save(pd / "aspect.npy", np.array(asp_all, np.float32).reshape(-1, VIEWS))
    np.save(pd / "depth.npy", np.array(dep_all, np.int8).reshape(-1, VIEWS, DEPTH * DEPTH))
    if enc:
        np.save(pd / "emb.npy", np.array(emb_all, np.float32).reshape(-1, VIEWS, DIM))
    info = {"encoder": enc.tag if enc else None, "clip": clip is not None, "scarti": scarti}
    (pd / "entries.json").write_text(json.dumps(entries, ensure_ascii=False))
    (pd / "info.json").write_text(json.dumps(info, ensure_ascii=False))
    log(f"pezzo {i}: {len(entries)} modelli pronti su {len(items)} · scarti {scarti}")


# ====================================================================== fase 3: unione e pubblicazione
def pack_sil(s):
    """(…, res²) 0/1 → res²/8 byte: bit k nel byte k/8, posizione k%8 (= «long» little endian di Kotlin)."""
    return np.packbits(s.astype(np.uint8), axis=-1, bitorder="little")


def quant(emb):
    mx = np.abs(emb).max(-1, keepdims=True).clip(1e-8)
    sc = (mx / 127.0).astype(np.float32)
    return np.round(emb / sc).clip(-127, 127).astype(np.int8), sc[..., 0]


def pca(E, k, sample=40000, seed=0):
    """Media e prime k direzioni principali delle impronte (righe di comps), più la varianza tenuta."""
    rng = np.random.default_rng(seed)
    S = E[rng.choice(len(E), min(sample, len(E)), replace=False)].astype(np.float64)
    mean = S.mean(0)
    w, v = np.linalg.eigh(np.cov((S - mean).T))
    order = np.argsort(w)[::-1]
    w, v = w[order], v[:, order]
    return mean.astype(np.float32), v[:, :k].T.astype(np.float32), float(w[:k].sum() / w.sum())


def cmd_merge(out):
    lib = out / "libreria"; lib.mkdir(parents=True, exist_ok=True)
    pieces = sorted(out.glob("pezzo_*"), key=lambda p: int(p.name.split("_")[1]))
    entries, sils, asps, deps, embs = [], [], [], [], []
    has_emb = all((p / "emb.npy").exists() for p in pieces if (p / "entries.json").exists())
    enc_tag, clip_used, scarti = None, False, {}
    part, part_f = 0, open(lib / "modelli_0.bin", "wb")
    th_f = open(lib / "anteprime.bin", "wb")
    for p in pieces:
        if not (p / "entries.json").exists():
            log("manca", p); continue
        es = json.loads((p / "entries.json").read_text())
        if (p / "info.json").exists():
            inf = json.loads((p / "info.json").read_text())
            enc_tag = enc_tag or inf.get("encoder"); clip_used = clip_used or inf.get("clip", False)
            for k2, v in (inf.get("scarti") or {}).items():
                scarti[k2] = scarti.get(k2, 0) + v
        s = np.load(p / "sil.npy"); a = np.load(p / "aspect.npy"); dp = np.load(p / "depth.npy")
        em = np.load(p / "emb.npy") if has_emb else None
        with open(p / "modelli.bin", "rb") as mf, open(p / "anteprime.bin", "rb") as tf:
            for k, e in enumerate(es):
                if part_f.tell() + e["b"] > PART_MAX:
                    part_f.close(); part += 1; part_f = open(lib / f"modelli_{part}.bin", "wb")
                mf.seek(e["o"]); blob = mf.read(e["b"])
                tf.seek(e["to"]); tb = tf.read(e["tb"])
                e2 = dict(e); e2.update(m=part, o=part_f.tell(), to=th_f.tell())
                part_f.write(blob); th_f.write(tb)
                entries.append(e2); sils.append(s[k]); asps.append(a[k]); deps.append(dp[k])
                if em is not None:
                    embs.append(em[k])
    part_f.close(); th_f.close()
    n = len(entries)
    if n == 0:
        raise SystemExit("nessun modello pronto")
    # pacchetto 3: sagome, profondità e impronte compresse (gzip) per scaricarle; sul telefono si scompattano
    def gz(name, data):
        with gzip.open(lib / (name + ".gz"), "wb", 6) as f:
            f.write(data)
    gz("sil.bin", pack_sil(np.array(sils)).tobytes())
    np.array(asps, np.float32).astype("<f4").tofile(lib / "aspect.bin")
    gz("depth.bin", np.array(deps, np.int8).tobytes())
    pca_info = None
    if has_emb:
        E = np.array(embs, np.float32).reshape(-1, DIM)
        mean, comps, kept = pca(E, PCA_DIM)
        Z = (E - mean) @ comps.T                       # coseno(q, x) ≈ q·media + (C q)·z
        q, sc = quant(Z.reshape(n, VIEWS, PCA_DIM))
        gz("dino.bin", q.tobytes()); sc.astype("<f4").tofile(lib / "dscale.bin")
        with open(lib / "pca.bin", "wb") as f:
            f.write(mean.astype("<f4").tobytes()); f.write(comps.astype("<f4").tobytes())
        pca_info = {"dim": PCA_DIM, "kept": round(kept, 4)}
        log(f"impronte ridotte a {PCA_DIM} numeri (varianza tenuta {kept:.1%})")
    if (out / "testa.bin").exists():
        shutil.copy(out / "testa.bin", lib / "testa.bin")   # testa deformabile (HeadFit sul telefono)
    files = {f.name: f.stat().st_size for f in lib.iterdir() if f.suffix in (".bin", ".gz")}
    idx = {"version": int(time.time()), "format": FORMAT, "count": n, "views": VIEWS,
           "az": [a * 45.0 for a in range(AZ)], "el": list(ELS), "thumbView": THUMB_VIEW,
           "sil": SIL, "depth": DEPTH, "dim": DIM, "dino": has_emb, "encoder": enc_tag, "clip": clip_used,
           "parts": part + 1, "files": files, "pack": PACK, "pca": pca_info,
           "sources": {"gso": "Google Scanned Objects (Google Research), CC-BY 4.0",
                       "objaverse": "Objaverse 1.0 (Allen AI) / Sketchfab: solo CC0, CC-BY 4.0, CC-BY-SA 4.0"},
           "rejected": scarti,
           "items": entries}
    (lib / "index.json").write_text(json.dumps(idx, ensure_ascii=False, separators=(",", ":")))
    with open(lib / "ATTRIBUZIONI.txt", "w") as f:
        f.write("Modelli della libreria pronta di Foto3D, con autore, licenza e pagina originale.\n\n")
        for e in entries:
            f.write(f"{e['name']} — {e['author'] or 'autore sconosciuto'} — {e['license']} — {e['url']}\n")
    fam, sym, tight = {}, {}, 0
    for e in entries:
        fam[e["family"]] = fam.get(e["family"], 0) + 1
        sym[e["sym"]["t"]] = sym.get(e["sym"]["t"], 0) + 1
        tight += 1 if e["q"]["tight"] else 0
    log(f"libreria: {n} modelli, {part + 1} file modelli, impronte {'sì' if has_emb else 'no'}, CLIP {'sì' if clip_used else 'no'}")
    log(f"famiglie {fam} · simmetrie {sym} · chiuse {tight}/{n} · scartati {scarti}")
    log("file:", {k: f"{v / 1e6:.1f} MB" for k, v in files.items()})


# ====================================================================== prova senza internet
def _box(a, b, c, x0=0.0, y0=0.0, z0=0.0):
    p = np.array([[x0 + x, y0 + y, z0 + z] for z in (0, c) for y in (0, b) for x in (0, a)], np.float64)
    f = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4], [2, 6, 3], [3, 6, 7],
                  [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]])
    return p, f


def _cat(*ms):
    P, F, base = [], [], 0
    for p, f in ms:
        P.append(p); F.append(f + base); base += len(p)
    return np.concatenate(P), np.concatenate(F)


def _lathe(profile, seg=48):
    """Solido di rivoluzione attorno a Z da un profilo [(r, z), ...] chiuso sopra e sotto."""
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


def _rotz(p, deg):
    r = math.radians(deg); c, s = math.cos(r), math.sin(r)
    return np.stack([p[:, 0] * c - p[:, 1] * s, p[:, 0] * s + p[:, 1] * c, p[:, 2]], 1)


def cmd_test(out):
    """Controlli: pulizia, simmetrie, posa, misure, famiglie, render/sagome/profondità e formati su modelli finti."""
    out.mkdir(parents=True, exist_ok=True)
    # 1. pulizia: scatola con vertici doppi (come uno STL), un triangolo ripetuto e un frammento minuscolo
    p, f = _box(40, 20, 10)
    tri = p[f].reshape(-1, 3)                      # ogni triangolo coi suoi 3 vertici (non uniti)
    ff = np.arange(len(tri)).reshape(-1, 3)
    ff = np.concatenate([ff, ff[:1]])              # un triangolo doppio
    fp, fq = _box(0.2, 0.2, 0.2, 100, 100, 100)    # granello lontano
    P, F = _cat((tri, ff), (fp, fq))
    pc, ic, _, q = clean_mesh(P, F, None)
    print("pulizia:", len(pc), "vertici", len(ic), "triangoli", q)
    assert len(pc) == 8 and len(ic) == 12 and q["tight"] and q["parts"] == 1, q
    # buchi: scatola senza coperchio (anello di 4) e tazza aperta sopra (anello di 48): si chiudono, verso giusto
    p, f = _box(40, 20, 10)
    top = [k for k, t in enumerate(f) if p[t, 2].min() > 9.9]
    pc, ic, _, q = clean_mesh(p, np.delete(f, top, 0), None)
    vol = np.einsum("ij,ij->i", pc[ic[:, 0]], np.cross(pc[ic[:, 1]], pc[ic[:, 2]])).sum() / 6
    print("scatola aperta:", q, "volume", round(vol, 1)); assert q["tight"] and q["holes"] == 1 and abs(vol - 8000) < 1
    cup = _lathe([(30, 0), (34, 60), (36, 100)])
    cf = cup[1][:-48]   # via il tappo sopra
    pc, ic, _, q = clean_mesh(cup[0], cf, None)
    print("tazza aperta:", q); assert q["tight"] and q["holes"] >= 1
    # foglio storto e grande: resta aperto
    g = np.array([[x, y, 10 * math.sin(x / 7.0)] for y in range(0, 50, 5) for x in range(0, 50, 5)], np.float64)
    gf = []
    for yy in range(9):
        for xx in range(9):
            a = yy * 10 + xx; gf += [[a, a + 1, a + 11], [a, a + 11, a + 10]]
    pc, ic, _, q = clean_mesh(g, np.array(gf), None)
    print("foglio:", q); assert q["holes"] == 0
    # 2. simmetrie: «auto» (scatola + cabina spostata in avanti) girata di 30°, vaso, oggetto storto
    car = _cat(_box(180, 80, 40, -90, -40, 0), _box(80, 70, 30, -60, -35, 40))  # cabina spostata verso −X
    pc, ic = _rotz(car[0], 30.0), car[1]
    t, err, th, *_ = symmetry(pc, ic)
    print(f"auto girata 30°: {t}, errore ×{err:.2f} del rumore, piano a {th:.1f}°")
    assert t == "piano"
    cp, sym = canonical(pc, ic)
    xs = cp[:, 0]
    print("  dopo la posa:", sym, "estensione X", round(xs.max() - xs.min(), 1), "Y", round(cp[:, 1].max() - cp[:, 1].min(), 1))
    # dopo la posa il piano è X = 0: la cabina deve essere specchiata su se stessa rispetto a X
    t2, err2, th2, *_ = symmetry(cp, ic)
    assert t2 == "piano" and (abs(th2) < 3 or abs(th2 - 180) < 3), (t2, th2)
    vase = _lathe([(30, 0), (45, 40), (35, 100), (25, 140), (32, 160)])
    t, err, *_ = symmetry(*vase)
    print(f"vaso: {t}, errore ×{err:.2f}"); assert t == "rot"
    odd = _cat(_box(60, 30, 20), _box(15, 50, 10, 45, 30, 20), _box(10, 10, 40, 0, 0, 20))
    t, err, *_ = symmetry(*odd)
    print(f"pezzo storto: {t}, errore ×{err:.2f}"); assert t == "no"
    # mezzo vaso (tagliato): non è di rotazione, ma ha un piano
    half = (vase[0], vase[1][[k for k, tr in enumerate(vase[1]) if vase[0][tr, 1].mean() >= -1e-9]])
    t, err, *_ = symmetry(*half)
    print(f"mezzo vaso: {t}, errore ×{err:.2f}"); assert t == "piano"
    # 3. misure e famiglie
    assert real_size("mug Coffee_Mug_White")[0] == 120
    assert real_size("sports car red")[0] == 4500
    print("famiglie:", decide_family("robot warrior figure", None), decide_family("chair wooden", None),
          decide_family("teddy bear plush", None), decide_family("spaceship sci-fi", None))
    assert decide_family("robot", None)[0] in ("Umano", "Oggetti")
    assert decide_family("car", None) == ("Veicoli", {"Veicoli": 1.0}, "veicoli")
    assert decide_family("teddy bear plush", None)[0] == "Oggetti"
    # 4. viste, sagome, profondità, formati
    p, f = _box(40, 20, 10)
    it = {"key": "prova/box", "name": "scatola", "license": "CC0", "author": "", "url": "", "text": "box", "metric": True}
    e, pos, idx, col, sils, asp, dep, embs, thumb = prepare(p, f, None, it, None, None)
    print("scheda:", {k: e[k] for k in ("family", "fam", "sub", "size", "real", "sizeSrc", "sym", "q")})
    print("aspetti alzo 5°:", np.round(asp[:AZ], 3).tolist())
    assert sils.shape == (VIEWS, SIL * SIL) and dep.shape == (VIEWS, DEPTH * DEPTH)
    # alzo 5°: davanti 40 / (10·cos5° + 20·sin5°) ≈ 3,42; di fianco 20 / (10·cos5° + 40·sin5°) ≈ 1,49
    a0, a2 = asp[0], asp[2]
    assert abs(a0 - 3.42) < 0.12 and abs(a2 - 1.49) < 0.06, (a0, a2)
    d0 = dep[0][dep[0] != -128]
    print("profondità vista 0: valori", len(d0), "min", int(d0.min()), "max", int(d0.max()))
    assert len(d0) > 100
    # dall'alto (alzo 45°) la faccia superiore è più lontana in basso che in alto: profondità non costante
    d2 = dep[2 * AZ][dep[2 * AZ] != -128]
    assert d2.max() - d2.min() > 10, (d2.min(), d2.max())
    s = pack_sil(sils)
    assert s.shape == (VIEWS, SIL * SIL // 8)
    back = np.unpackbits(s, axis=-1, bitorder="little")[:, :SIL * SIL]
    assert (back == sils).all()
    b = mesh_bytes(pos, idx, col)
    assert struct.unpack("<iiii", b[:16])[:3] == (0x4D334446, len(pos), len(idx))
    # file di riferimento per il controllo incrociato con LibMatch.kt (stessa vista, stessi numeri)
    norm = normalized(pos)
    rgb, al, zb = render(norm, idx, None, 45.0, 22.0)
    ref = {"sil": silhouette(al, RENDER, RENDER)[0].tolist(), "aspect": silhouette(al, RENDER, RENDER)[1],
           "depth": depth_map(zb, al, RENDER, RENDER).tolist(), "pos": norm.reshape(-1).tolist(), "idx": idx.reshape(-1).tolist()}
    (out / "riferimento.json").write_text(json.dumps(ref))
    print("prova ok")


if __name__ == "__main__":
    cmd = sys.argv[1]; out = Path(sys.argv[2])
    if cmd == "piano":
        cmd_plan(out)
    elif cmd == "pezzo":
        cmd_piece(out, int(sys.argv[3]), int(sys.argv[4]))
    elif cmd == "unisci":
        cmd_merge(out)
    elif cmd == "prova":
        cmd_test(out)
    else:
        raise SystemExit("comando sconosciuto")
