"""Occhi a strati sul modello a colori (GLB): il motore li dipinge su una superficie impastata, qui si rifanno come in un occhio vero.

  1. il modello a colori si guarda da più lati e MediaPipe trova i visi; la testa si raddrizza, così si lavora di fronte;
  2. la forma delle palpebre, lo sguardo e il colore dell'iride vengono dalla foto (che è più nitida), messi sugli angoli degli occhi del modello;
  3. la pelle attorno all'occhio si rifà (bordo della palpebra, piega, angolo interno) coi colori che c'erano, e la vecchia si toglie;
  4. dentro ci vanno pezzi separati: bulbo con l'iride incassata, pupilla, cornea trasparente, velo di lacrima, ciglia.

Il resto del modello non si tocca, e nemmeno l'STL. Occhi chiusi, coperti da occhiali o troppo piccoli restano com'erano. Misure in larghezze d'occhio
[L]: un occhio vero è largo 30 mm, col bulbo da 12 mm di raggio, l'iride da 5,85 e la cornea da 7,8.
"""
from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import numpy as np

SU = {"destro": [33, 246, 161, 160, 159, 158, 157, 173, 133], "sinistro": [263, 466, 388, 387, 386, 385, 384, 398, 362]}
GIU = {"destro": [33, 7, 163, 144, 145, 153, 154, 155, 133], "sinistro": [263, 249, 390, 373, 374, 380, 381, 382, 362]}
IRIDE = {"destro": 468, "sinistro": 473}          # centro; i quattro dopo sono il bordo
CIGLIO = {"destro": (70, 63, 105, 66, 107), "sinistro": (300, 293, 334, 296, 336)}      # bordo di sopra del sopracciglio, dalla coda al naso
SOTTO = {"destro": (46, 53, 52, 65, 55), "sinistro": (276, 283, 282, 295, 285)}          # bordo di sotto
CHIUSO = .11          # apertura / larghezza: sotto, l'occhio è chiuso
OSTACOLO = .15        # quanto può stare più avanti, rispetto al resto del viso, quello che c'è al posto dell'occhio: oltre sono occhiali o una ciocca
#                       (misurato il 28/12/2026: occhi scoperti da -0,12 a 0,08; occhiali da sole 0,21 e 0,26)
MIN_VISO = 24         # pixel di viso nel modello visto intero: sotto non si capisce dove sono gli occhi
SEGNO = "occhi"       # extras.foto3d sui pezzi aggiunti: Clean Studio e gli altri attrezzi li riconoscono da qui
PRIMA = "prima"       # extras.foto3d sulla pelle tolta: è una mesh che nessun nodo usa, quindi non si vede, ma chi vuole una superficie sola
#                       (Clean Studio, i colori da passare al pezzo da stampare) la rimette al posto degli occhi e ritrova il modello del motore
ZONA = .42            # quanto si estende attorno all'occhio la pelle rifatta


# ------------------------------------------------------------------ il GLB, letto e scritto senza toccare il resto
class Glb:
    def __init__(self, dati: bytes):
        if dati[:4] != b"glTF":
            raise ValueError("non è un GLB")
        n = struct.unpack_from("<I", dati, 12)[0]
        self.j = json.loads(dati[20:20 + n])
        self.mondo = {}
        self.b = bytearray(dati[28 + n:28 + n + struct.unpack_from("<I", dati, 20 + n)[0]]) if len(dati) > 28 + n else bytearray()

    @classmethod
    def vuoto(cls):
        g = cls.__new__(cls)
        g.j, g.b, g.mondo = dict(asset=dict(version="2.0", generator="Foto3D"), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[]), bytearray(), {}
        return g

    TIPI = {5120: "<i1", 5121: "<u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
    QUANTI = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}

    def leggi(self, k: int) -> np.ndarray:
        a = self.j["accessors"][k]
        if "sparse" in a or "bufferView" not in a:
            raise ValueError("GLB compresso o sparso")
        v, t, c = self.j["bufferViews"][a["bufferView"]], np.dtype(self.TIPI[a["componentType"]]), self.QUANTI[a["type"]]
        o, passo = v.get("byteOffset", 0) + a.get("byteOffset", 0), v.get("byteStride") or t.itemsize * c
        if passo == t.itemsize * c:
            x = np.frombuffer(self.b, t, a["count"] * c, o).reshape(-1, c)
        else:
            x = np.ndarray((a["count"], c), t, self.b, o, (passo, t.itemsize))
        if a.get("normalized") and t.kind in "iu":
            x = np.maximum(x / np.iinfo(t).max, -1)
        return x[:, 0] if c == 1 else x

    def immagine(self, k: int):
        from PIL import Image
        t = self.j["textures"][k]
        s = t.get("source", (t.get("extensions", {}).get("EXT_texture_webp") or {}).get("source"))
        v = self.j["bufferViews"][self.j["images"][s]["bufferView"]]
        return Image.open(io.BytesIO(bytes(self.b[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]])))

    def pezzi(self, a_strati=True):
        """(primitiva, vertici nel mondo, triangoli, uv, materiale) di ogni pezzo. [a_strati]=False: il modello com'era prima degli occhi."""
        def escono(ps, A):
            for p in ps:
                if p.get("mode", 4) == 4 and "POSITION" in p["attributes"]:
                    if "KHR_draco_mesh_compression" in p.get("extensions", {}):
                        raise ValueError("GLB compresso con Draco")
                    v = self.leggi(p["attributes"]["POSITION"]).astype(np.float64) @ A[:3, :3].T + A[:3, 3]
                    f = self.leggi(p["indices"]).astype(np.int64).reshape(-1, 3) if "indices" in p else np.arange(len(v)).reshape(-1, 3)
                    uv = self.leggi(p["attributes"]["TEXCOORD_0"]).astype(np.float64) if "TEXCOORD_0" in p["attributes"] else None
                    self.mondo[id(p)] = A
                    yield p, v, f, uv, self.j["materials"][p["material"]] if "material" in p else {}

        def giu(k, M):
            n = self.j["nodes"][k]
            if not a_strati and (n.get("extras") or {}).get("foto3d") == SEGNO:
                return
            if "matrix" in n:
                A = np.array(n["matrix"], float).reshape(4, 4).T
            else:
                x, y, z, w = n.get("rotation", (0, 0, 0, 1))
                A = np.eye(4)
                A[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * np.array(n.get("scale", (1, 1, 1)))
                A[:3, 3] = n.get("translation", (0, 0, 0))
            A = M @ A
            if "mesh" in n:
                yield from escono(self.j["meshes"][n["mesh"]]["primitives"], A)
            for c in n.get("children", ()):
                yield from giu(c, A)
        s = self.j["scenes"][self.j.get("scene", 0)]
        for k in s["nodes"]:
            yield from giu(k, np.eye(4))
        if not a_strati:
            for m in self.j["meshes"]:
                if (m.get("extras") or {}).get("foto3d") == PRIMA:
                    yield from escono(m["primitives"], np.array(m["extras"]["matrice"], float).reshape(4, 4).T)

    # ---- scrivere
    def vista(self, d: bytes, uso=None) -> int:
        self.b += b"\0" * (-len(self.b) % 4)
        v = dict(buffer=0, byteOffset=len(self.b), byteLength=len(d), **({"target": uso} if uso else {}))
        self.b += d
        self.j.setdefault("bufferViews", []).append(v)
        return len(self.j["bufferViews"]) - 1

    def accessorio(self, a, tipo, ct, uso, limiti=False) -> int:
        d = dict(bufferView=self.vista(a.tobytes(), uso), componentType=ct, count=a.size if tipo == "SCALAR" else len(a), type=tipo)
        if limiti:
            d.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        self.j.setdefault("accessors", []).append(d)
        return len(self.j["accessors"]) - 1

    def texture(self, im, qualita=94) -> dict:
        o = io.BytesIO()
        im.convert("RGB").save(o, "JPEG", quality=qualita, subsampling=0)
        for k in ("images", "samplers", "textures"):
            self.j.setdefault(k, [])
        self.j["images"].append(dict(bufferView=self.vista(o.getvalue()), mimeType="image/jpeg"))
        self.j["samplers"].append(dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071))
        self.j["textures"].append(dict(source=len(self.j["images"]) - 1, sampler=len(self.j["samplers"]) - 1))
        return dict(index=len(self.j["textures"]) - 1)

    def materiale(self, nome, colore=(1, 1, 1), ruvido=.5, tex=None, **altro) -> int:
        p = dict(baseColorFactor=[*map(float, colore), 1.0], metallicFactor=0.0, roughnessFactor=ruvido)
        if tex:
            p["baseColorTexture"] = tex
        self.j.setdefault("materials", []).append(dict(name=nome, pbrMetallicRoughness=p, **altro))
        if altro.get("extensions"):
            self.j["extensionsUsed"] = sorted(set(self.j.get("extensionsUsed", [])) | set(altro["extensions"]))
        return len(self.j["materials"]) - 1

    def aggiungi(self, nome, V, F, mat, uv=None, ombra=None, centro=None, sotto=None, nor=None) -> int:
        """Un pezzo nuovo. [centro] = attorno a che punto gira (il bulbo); [sotto] = nodo di cui segue i movimenti."""
        c = np.zeros(3) if centro is None else np.asarray(centro, float)
        at = dict(POSITION=self.accessorio((V - c).astype("<f4"), "VEC3", 5126, 34962, True), NORMAL=self.accessorio((normali(V, F) if nor is None else nor).astype("<f4"), "VEC3", 5126, 34962))
        if uv is not None:
            at["TEXCOORD_0"] = self.accessorio(uv.astype("<f4"), "VEC2", 5126, 34962)
        if ombra is not None:
            at["COLOR_0"] = self.accessorio((np.repeat(ombra[:, None], 3, 1) if ombra.ndim == 1 else ombra).astype("<f4"), "VEC3", 5126, 34962)
        self.j["meshes"].append(dict(name=nome, primitives=[dict(attributes=at, indices=self.accessorio(F.astype("<u4").ravel(), "SCALAR", 5125, 34963), material=mat)]))
        n = dict(name=nome, mesh=len(self.j["meshes"]) - 1, extras={"foto3d": SEGNO})
        if centro is not None:
            n["translation"] = c.tolist()
        self.j["nodes"].append(n)
        k = len(self.j["nodes"]) - 1
        dove = self.j["scenes"][self.j.get("scene", 0)]["nodes"] if sotto is None else self.j["nodes"][sotto].setdefault("children", [])
        dove.append(k)
        return k

    def togli(self, p: dict, via: np.ndarray, f: np.ndarray):
        """Toglie i triangoli [via] dalla primitiva: indici nuovi al posto dei vecchi. Quelli tolti restano in una mesh che non si vede (PRIMA)."""
        vecchia = dict(p, attributes=dict(p["attributes"]), indices=self.accessorio(f[via].astype("<u4").ravel(), "SCALAR", 5125, 34963))
        self.j["meshes"].append(dict(name="Pelle di prima", primitives=[vecchia], extras={"foto3d": PRIMA, "matrice": self.mondo[id(p)].T.ravel().tolist()}))
        p["indices"] = self.accessorio(f[~via].astype("<u4").ravel(), "SCALAR", 5125, 34963)

    def compatta(self):
        """Via i dati che nessuno usa più (i vertici e gli indici riscritti): il file raddoppiava."""
        acc, viste = self.j.get("accessors", []), self.j.get("bufferViews", [])
        usi = [(d, k) for m in self.j["meshes"] for p in m["primitives"] for d, k in
               [(p, "indices"), *((d, k) for d in (p["attributes"], *p.get("targets", ())) for k in d)] if k in d]
        for a in self.j.get("animations", ()):
            usi += [(x, k) for x in a["samplers"] for k in ("input", "output")]
        usi += [(x, "inverseBindMatrices") for x in self.j.get("skins", ()) if "inverseBindMatrices" in x]
        # estensioni che indicano un pezzo di file per conto loro (compressioni, varianti): non si rischia
        if any("bufferView" in json.dumps(x.get("extensions", {})) for x in viste) or "bufferView" in json.dumps([p.get("extensions", {}) for m in self.j["meshes"] for p in m["primitives"]]):
            return
        tieni = sorted({d[k] for d, k in usi})
        nuovo = {a: i for i, a in enumerate(tieni)}
        for d, k in usi:
            d[k] = nuovo[d[k]]
        self.j["accessors"] = [acc[a] for a in tieni]
        chi = [x for x in self.j["accessors"] if "bufferView" in x] + [x[k] for x in self.j["accessors"] if "sparse" in x for x in [x["sparse"]] for k in ("indices", "values")] + \
              [x for x in self.j.get("images", ()) if "bufferView" in x]
        b, dove, out = bytearray(), {}, []
        for x in chi:
            k = x["bufferView"]
            if k not in dove:
                v = viste[k]
                b += b"\0" * (-len(b) % 4)
                dove[k] = len(out)
                out.append(dict(v, byteOffset=len(b)))
                b += self.b[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]]
            x["bufferView"] = dove[k]
        self.j["bufferViews"], self.b = out, b

    def dati(self) -> bytes:
        self.compatta()
        self.b += b"\0" * (-len(self.b) % 4)
        self.j["buffers"] = [dict(byteLength=len(self.b))]
        t = json.dumps(self.j, separators=(",", ":")).encode()
        t += b" " * (-len(t) % 4)
        return struct.pack("<4sII", b"glTF", 2, 28 + len(t) + len(self.b)) + struct.pack("<I4s", len(t), b"JSON") + t + struct.pack("<I4s", len(self.b), b"BIN\0") + bytes(self.b)


def scrivi_colorato(dove: Path, V, F, colori):
    """Una superficie con un colore per vertice (dello schermo, 0-1; None = grigio) in un GLB che si vede uguale dappertutto: colori lineari, come vuole il
    formato, e un materiale opaco. Senza materiale per lo standard è metallo, e i colori uscivano sbiaditi."""
    g = Glb.vuoto()
    m = g.materiale("Pelle", (1, 1, 1) if colori is not None else (.6, .6, .6), .85, doubleSided=True)
    g.aggiungi("Modello", np.asarray(V, float), np.asarray(F, np.int64), m, ombra=None if colori is None else lineare(np.clip(colori, 0, 1)))
    g.j["nodes"][0].pop("extras")
    dove.write_bytes(g.dati())


def normali(V, F):
    """Normali morbide; i vertici nello stesso punto (cuciture della texture) hanno la stessa."""
    k = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.stack([np.bincount(F.ravel(), np.repeat(k[:, c], 3), len(V)) for c in range(3)], 1)
    i = np.unique(np.round((V - V.min(0)) / max(np.ptp(V, axis=0).max(), 1e-12) * 1e6).astype(np.int64), axis=0, return_inverse=True)[1].ravel()
    S = np.stack([np.bincount(i, N[:, c]) for c in range(3)], 1)[i]
    return S / np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-30)


def liscio(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


# ------------------------------------------------------------------ guardare il modello
class Modello:
    """Tutti i pezzi del GLB insieme, col colore di ogni triangolo a portata di mano."""

    def __init__(self, g: Glb, a_strati=True):
        self.parti, V, F, U, T, N, K, base = [], [], [], [], [], [], [], 0
        self.tex, self.ruvide = [], []
        for p, v, f, uv, m in g.pezzi(a_strati):
            pb = m.get("pbrMetallicRoughness", {})
            im = np.asarray(g.immagine(pb["baseColorTexture"]["index"]).convert("RGB")) if "baseColorTexture" in pb and uv is not None else None
            k = np.array(pb.get("baseColorFactor", (1, 1, 1, 1))[:3], float)
            self.tex.append((im, k))
            mr = np.asarray(g.immagine(pb["metallicRoughnessTexture"]["index"]).convert("RGB")) if "metallicRoughnessTexture" in pb and uv is not None else None
            self.ruvide.append((mr, float(pb.get("roughnessFactor", 1))))
            n = g.leggi(p["attributes"]["NORMAL"]).astype(np.float64) if "NORMAL" in p["attributes"] else normali(v, f)
            vc = g.leggi(p["attributes"]["COLOR_0"])[:, :3] if "COLOR_0" in p["attributes"] else np.ones((len(v), 3))
            K.append(vc.astype(np.float32))
            N.append(n if len(n) == len(v) else normali(v, f))      # i motori non girano i pezzi: le normali del file sono già nel mondo
            self.parti.append((p, base, len(f)))
            V.append(v), U.append(uv if uv is not None else np.zeros((len(v), 2)))
            F.append(f + sum(map(len, V[:-1]))), T.append(np.full(len(f), len(self.tex) - 1))
            base += len(f)
        self.v, self.f, self.uv, self.t, self.n = np.concatenate(V), np.concatenate(F), np.concatenate(U), np.concatenate(T), np.concatenate(N)
        self.tinta = np.concatenate(K)
        if (self.tinta == 1).all():
            self.tinta = None

    def ruvido(self, tri, pesi) -> float:
        """Quanto è opaca la pelle in questi punti: la pelle nuova deve prendere la luce come quella accanto."""
        mr, fac = self.ruvide[int(np.bincount(self.t[tri]).argmax())]
        if mr is None:
            return fac
        uv, (h, w) = np.einsum("nk,nkc->nc", pesi, self.uv[self.f[tri]]) % 1, mr.shape[:2]
        return float(np.median(mr[(uv[:, 1] * h).astype(int).clip(0, h - 1), (uv[:, 0] * w).astype(int).clip(0, w - 1), 1]) / 255 * fac)

    def colore(self, tri, pesi):
        """RGB 0-1 dei punti dentro ai triangoli [tri], coi pesi dei tre vertici."""
        uv = np.einsum("nk,nkc->nc", pesi, self.uv[self.f[tri]])
        out = np.empty((len(tri), 3))
        for k, (im, fac) in enumerate(self.tex):
            q = self.t[tri] == k
            if im is None:
                out[q] = fac
            elif q.any():
                h, w = im.shape[:2]
                out[q] = im[np.clip((uv[q, 1] % 1 * h).astype(int), 0, h - 1), np.clip((uv[q, 0] % 1 * w).astype(int), 0, w - 1)] / 255 * fac
        if self.tinta is not None:      # i colori dei punti sono luce, non colore dello schermo: si passa di là e si torna
            out = schermo(lineare(out) * np.einsum("nk,nkc->nc", pesi, self.tinta[self.f[tri]]))
        return out

    def punti(self):
        """Punti dentro ogni triangolo, con normale e colore: per passare i colori a un'altra superficie."""
        pesi = np.array([[1, 1, 1], [3, 1, 1], [1, 3, 1], [1, 1, 3]], float)
        pesi /= pesi.sum(1, keepdims=True)
        t = self.v[self.f]
        k = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n, q = len(self.f), len(pesi)
        return (np.einsum("qk,fkx->fqx", pesi, t).reshape(-1, 3), np.repeat(k / np.maximum(np.linalg.norm(k, axis=1, keepdims=True), 1e-20), q, 0),
                self.colore(np.repeat(np.arange(n), q), np.tile(pesi, (n, 1))).astype(np.float32))

    def colori_vertici(self):
        """Il colore di ogni vertice, letto appena dentro uno dei suoi triangoli (sul bordo della texture si pescherebbe il pezzo accanto)."""
        dove = np.zeros(len(self.v), np.int64)
        dove[self.f.ravel()] = np.arange(self.f.size)
        pesi = np.full((len(self.v), 3), .1)
        pesi[np.arange(len(self.v)), dove % 3] = .8
        return self.colore(dove // 3, pesi).astype(np.float32)

    def vista(self, R, centro=None, lato=None, S=900, n=1_800_000):
        """Il modello girato di [R], a colori: (immagine, profondità, origine, pixel per unità)."""
        import cv2
        w = self.v @ R.T
        if centro is None:
            lo, hi = w.min(0), w.max(0)
            centro, lato = (lo[:2] + hi[:2]) / 2, float((hi - lo)[:2].max()) * 1.05
        o, k = np.array([centro[0] - lato / 2, centro[1] + lato / 2]), S / lato
        c = w[self.f]
        q = np.flatnonzero((c[..., 0].max(1) > o[0]) & (c[..., 0].min(1) < o[0] + lato) & (c[..., 1].max(1) > o[1] - lato) & (c[..., 1].min(1) < o[1]))
        c = c[q]
        N = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
        ar = np.abs(N[:, 2]) + 1e-3 * np.linalg.norm(N, axis=1)
        g = np.random.default_rng(0)
        if not len(q) or ar.sum() <= 0:
            return np.full((S, S, 3), 255, np.uint8), np.full((S, S), np.nan), o, k
        i = np.searchsorted(np.cumsum(ar) / ar.sum(), g.random(n)).clip(0, len(q) - 1)
        r1, r2 = np.sqrt(g.random(n)), g.random(n)
        pe = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)
        P = np.einsum("nk,nkc->nc", pe, c[i])
        a, b = ((P[:, 0] - o[0]) * k).astype(int), ((o[1] - P[:, 1]) * k).astype(int)
        d = (a >= 0) & (b >= 0) & (a < S) & (b < S)
        a, b, P, i, pe = a[d], b[d], P[d], i[d], pe[d]
        s = np.argsort(P[:, 2])
        z = np.full((S, S), -np.inf)
        z[b[s], a[s]] = P[s, 2]
        # solo i punti della superficie davanti
        zz = cv2.dilate(np.where(np.isfinite(z), z, -1e9).astype(np.float32), np.ones((5, 5), np.uint8))
        s = s[P[s, 2] > zz[b[s], a[s]] - .012 * lato]
        im = np.zeros((S, S, 3))
        im[b[s], a[s]] = self.colore(q[i[s]], pe[s])
        z = np.full((S, S), np.nan)
        z[b[s], a[s]] = P[s, 2]
        vuoto = np.isnan(z)
        pieno = cv2.morphologyEx((~vuoto).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) > 0
        buco = pieno & vuoto
        if buco.any():
            from scipy import ndimage as nd
            j = nd.distance_transform_edt(vuoto, return_distances=False, return_indices=True)
            im[buco], z[buco] = im[j[0][buco], j[1][buco]], z[j[0][buco], j[1][buco]]
        im[~pieno] = 1
        return (np.clip(im, 0, 1) * 255).astype(np.uint8), z, o, k


def davanti(M: Modello, w, tri, lo, passo, n):
    """La superficie davanti sui nodi di una griglia n×n: quota, triangolo e pesi. Esatta (un triangolo alla volta), perché la pelle nuova deve
    incontrare quella vecchia senza gradino."""
    z, qt, pe = np.full((n, n), -np.inf), np.full((n, n), -1), np.zeros((n, n, 3))
    c = w[M.f[tri]]
    X, Y = (c[..., 0] - lo[0]) / passo, (c[..., 1] - lo[1]) / passo
    I0, I1 = np.maximum(0, np.ceil(X.min(1))).astype(int), np.minimum(n - 1, np.floor(X.max(1))).astype(int)
    J0, J1 = np.maximum(0, np.ceil(Y.min(1))).astype(int), np.minimum(n - 1, np.floor(Y.max(1))).astype(int)
    D = (Y[:, 1] - Y[:, 2]) * (X[:, 0] - X[:, 2]) + (X[:, 2] - X[:, 1]) * (Y[:, 0] - Y[:, 2])
    for t in np.flatnonzero((I0 <= I1) & (J0 <= J1) & (np.abs(D) > 1e-9)):
        x, y = X[t], Y[t]
        i, j = np.meshgrid(np.arange(I0[t], I1[t] + 1), np.arange(J0[t], J1[t] + 1))
        a = ((y[1] - y[2]) * (i - x[2]) + (x[2] - x[1]) * (j - y[2])) / D[t]
        b = ((y[2] - y[0]) * (i - x[2]) + (x[0] - x[2]) * (j - y[2])) / D[t]
        q = (a >= -1e-6) & (b >= -1e-6) & (a + b <= 1 + 1e-6)
        if not q.any():
            continue
        h = a * c[t, 0, 2] + b * c[t, 1, 2] + (1 - a - b) * c[t, 2, 2]
        q &= h > z[J0[t]:J1[t] + 1, I0[t]:I1[t] + 1]
        i, j = i[q], j[q]
        z[j, i], qt[j, i], pe[j, i] = h[q], tri[t], np.stack([a[q], b[q], 1 - a[q] - b[q]], 1)
    return z, qt, pe


# ------------------------------------------------------------------ dove sono i visi
def nel_modello(p, z, o, k):
    """Punti in pixel di una vista → (x, y, z): la quota è la mediana lì attorno, che non cade nei buchi."""
    S = z.shape[0]
    q = np.full((len(p), 3), np.nan)
    q[:, 0], q[:, 1] = o[0] + p[:, 0] / k, o[1] - p[:, 1] / k
    for n, (x, y) in enumerate(p[:, :2].astype(int)):
        t = z[max(0, y - 3):y + 4, max(0, x - 3):x + 4] if 0 <= x < S and 0 <= y < S else z[:0]
        if np.isfinite(t).any():
            q[n, 2] = np.nanmedian(t)
    return q


def raddrizza(p):
    """La rotazione che mette di fronte il viso con questi punti 3D."""
    x = p[263] - p[33]
    y = p[10] - p[152]
    x, y = x / np.linalg.norm(x), y - x * (x @ y) / (x @ x)
    y /= np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)])


def stacco(foto, q) -> dict:
    """Per ogni occhio, quanto quello che c'è lì sta più avanti di dove dovrebbe, in larghezze d'occhio. [foto] = i punti come li vede MediaPipe, che
    del viso sa la forma anche sotto gli occhiali; [q] = gli stessi punti sulla superficie."""
    from teste import simile
    a = np.stack([foto[:468, 0], -foto[:468, 1], -foto[:468, 2]], 1)
    s, R, t = simile(a, q[:468], 6)
    e = (q[:468] - (s * a @ R.T + t))[:, 2]
    e -= np.nanmedian(e)
    return {l: float(np.nanmedian(e[SU[l][1:-1] + GIU[l][1:-1]]) / np.linalg.norm(q[SU[l][0], :2] - q[SU[l][-1], :2])) for l in SU}


def visi_del_modello(M: Modello, det) -> list:
    """[(rotazione, punti 3D nella testa raddrizzata, larghezza, stacco)] di ogni viso, visto di fronte e da vicino."""
    from teste import gira, largo
    trovati = []
    for g in range(0, 360, 45):
        R = gira(g)
        im, z, o, k = M.vista(R)
        for p in det.cerca(im, (2, 3)):
            if largo(p) < MIN_VISO:
                continue
            q = nel_modello(p, z, o, k) @ R      # nel mondo
            if not np.isfinite(q[[33, 263, 10, 152]]).all():
                continue
            c, w = np.nanmedian(q, 0), largo(p) / k
            sg = raddrizza(q)
            vicino = next((t for t in trovati if np.linalg.norm(t[0] - c) < .6 * w), None)
            dritto = float((R @ sg.T)[2, 2])      # quanto quella vista lo prende di fronte
            if vicino is None:
                trovati.append([c, w, sg, dritto])
            elif dritto > vicino[3]:
                vicino[:] = [c, w, sg, dritto]
    out = []
    for c, w, R, dritto in trovati:
        if dritto < .5:
            continue
        buono = None
        for _ in range(2):        # la seconda volta la testa è già dritta
            cc = R @ c
            im, z, o, k = M.vista(R, cc[:2], 1.7 * w, 1100, 2_500_000)
            f = det(im)
            if not f:
                break
            p = min(f, key=lambda p: np.hypot(*(p[:, :2].mean(0) - 550)))
            q = nel_modello(p, z, o, k)
            buono = (R, q, largo(p) / k, stacco(p, q))
            R2 = raddrizza(q @ R)
            if not np.isfinite(R2).all() or np.trace(R2 @ R.T) > 2.996:
                break
            c, R = np.nanmedian(q @ R, 0), R2
        if buono:
            out.append(buono)
    return out


def dalla_foto(p, foto_visi):
    """Il viso della foto che è quello del modello: i suoi punti visti di fronte, e quelli in pixel. None se non ce n'è uno che somigli."""
    from teste import errore, largo
    meglio = None
    for f in foto_visi:
        e = errore(f, p)
        if meglio is None or e < meglio[0]:
            meglio = (e, f)
    if meglio is None or meglio[0] > .075 or largo(meglio[1]) < 60:
        return None
    f = meglio[1]
    q = np.stack([f[:, 0], -f[:, 1], -f[:, 2]], 1)
    return q @ raddrizza(q).T, f


def punti_occhio(p, foto, lato):
    """Palpebre e iride di un occhio nel sistema della testa raddrizzata. La forma è quella della foto, sugli angoli dell'occhio del modello."""
    su, giu, i = p[SU[lato], :2].copy(), p[GIU[lato], :2].copy(), p[IRIDE[lato]:IRIDE[lato] + 5, :2].copy()
    if foto is not None:
        q = foto[0]
        a, b, A, B = q[SU[lato][0], :2], q[SU[lato][-1], :2], su[0], su[-1]
        z = complex(*(B - A)) / complex(*(b - a))
        if abs(np.angle(z)) < .35:
            def porta(t):
                w = ((t[:, 0] - a[0]) + 1j * (t[:, 1] - a[1])) * z
                return np.stack([w.real + A[0], w.imag + A[1]], 1)
            su, giu, i = porta(q[SU[lato], :2]), porta(q[GIU[lato], :2]), porta(q[IRIDE[lato]:IRIDE[lato] + 5, :2])
    return su, giu, i


# ------------------------------------------------------------------ la pelle attorno all'occhio
def contorno(su, giu, n=400):
    """L'apertura: due curve lisce dagli angoli. I primi [n] punti sono la palpebra di sopra."""
    from scipy.interpolate import splev, splprep

    def curva(p):
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        tck = splprep(p.T, u=t / t[-1], s=len(p) * (.010 * np.linalg.norm(p[-1] - p[0])) ** 2, k=3)[0]
        return np.array(splev(np.linspace(0, 1, n), tck)).T
    a, b = curva(su), curva(giu)
    b[0], b[-1] = a[0], a[-1]
    return np.r_[a, b[-2:0:-1]]


def dentro_a(C, X, Y):
    """Punti dentro al poligono [C] (conta degli attraversamenti)."""
    out = np.zeros(X.shape, bool)
    a, b = C, np.roll(C, -1, 0)
    for (x0, y0), (x1, y1) in zip(a, b):
        if y0 != y1:
            q = (y0 > Y) != (y1 > Y)
            out[q] ^= X[q] < (x1 - x0) * (Y[q] - y0) / (y1 - y0) + x0
    return out


def membrana(z, fisso):
    """Riempie dove non è [fisso] in modo liscio."""
    from scipy import ndimage as nd
    i = nd.distance_transform_edt(~fisso, return_distances=False, return_indices=True)
    m = z[tuple(i)]
    for s in (12, 6, 3, 1.5):
        for _ in range(10):
            m = np.where(fisso if z.ndim == 2 else fisso[..., None], z, nd.gaussian_filter(m, s if z.ndim == 2 else (s, s, 0)))
    return m


def palpebre(M: Modello, w, tri, lato, su, giu, ir, viso_z):
    """La pelle nuova attorno a un occhio, e le misure per i pezzi che ci vanno dentro. ([dict], None) o (None, perché no)."""
    from scipy import ndimage as nd
    from scipy.spatial import cKDTree
    L = float(np.linalg.norm(su[0] - su[-1]))
    ap = float(np.linalg.norm((su - giu)[2:7], axis=1).max() / L)
    if ap < CHIUSO:
        return None, "chiuso"
    passo = L / 100
    cen = (su.mean(0) + giu.mean(0)) / 2
    semi = (.5 + ZONA + .06) * L
    n = int(2 * semi / passo) + 1
    lo = cen - semi
    X, Y = np.meshgrid(lo[0] + passo * np.arange(n), lo[1] + passo * np.arange(n))
    z, qt, pe = davanti(M, w, tri, lo, passo, n)
    C = contorno(su, giu)
    den = dentro_a(C, X, Y)
    dist, _ = cKDTree(C).query(np.c_[X.ravel(), Y.ravel()])
    s = np.where(den, -1, 1) * dist.reshape(n, n) / L                      # < 0 dentro l'apertura
    zona = s < ZONA
    c0 = np.median(viso_z)
    # buchi, punte e pareti interne: dove la quota salta si prende quella dei vicini
    bene = np.isfinite(z) & (np.abs(z - c0) < 2.5 * L)
    if bene[zona].mean() < .6:
        return None, "superficie mancante"
    z = np.where(bene, z, membrana(np.where(bene, z, c0), bene))
    med = nd.median_filter(z, 11)
    punta = np.abs(z - med) > .035 * L
    z = np.where(punta, med, z)
    pulito = bene & ~nd.binary_dilation(punta, iterations=1)
    du = cKDTree(C[:400]).query(np.c_[X.ravel(), Y.ravel()])[0].reshape(n, n)
    dg = cKDTree(np.r_[C[400:], C[:1]]).query(np.c_[X.ravel(), Y.ravel()])[0].reshape(n, n)
    alto = .5 + .5 * np.tanh((dg - du) / (.06 * L))                          # 1 palpebra di sopra, 0 di sotto
    # la pelle senza i resti dell'occhio impastato
    pal = nd.grey_closing(nd.gaussian_filter(z, 1.0), footprint=np.hypot(*np.mgrid[-10:11, -10:11]) <= 10.5)
    pal = membrana(pal, s > .075)
    q = liscio((s - .075) / .17)
    pal = pal * (1 - q) + z * q
    # il bulbo: 12 mm su 30; negli occhi grandi dei cartoni segue l'altezza
    R = max(.46, .62 * ap) * L
    r2 = ((X - cen[0]) ** 2 + (Y - cen[1]) ** 2) / R ** 2
    palla = np.sqrt(np.clip(1 - r2, 0, None)) * R
    sp = (.034 + .020 * alto) * L
    presso = (np.abs(s) < .014) & (np.abs(X - cen[0]) < .33 * L)
    z0 = float(np.median((pal - palla)[presso]) - .02 * L)
    bulbo = z0 + palla
    # palpebre: seguono il bulbo con uno spessore vero, e più in là tornano la pelle che c'era
    Ci = np.clip((C - lo) / passo, 0, n - 1.001)
    campo = lambda a: nd.map_coordinates(a, [Ci[:, 1], Ci[:, 0]], order=1)
    salto = np.maximum(campo(bulbo + sp), campo(pal) - .03 * L) - campo(pal)
    giro = np.r_[np.linspace(0, 1, 400), np.linspace(1, 0, len(C) - 400)]
    salto = nd.gaussian_filter1d(salto * (.30 + .70 * np.sin(np.pi * giro).clip(0) ** .6), 16, mode="wrap")
    d2, i2 = cKDTree(C).query(np.c_[X.ravel(), Y.ravel()], k=48)
    pw = np.exp(-(d2 / (.05 * L + d2[:, :1] * .6)) ** 2)
    salto = ((salto[i2] * pw).sum(1) / pw.sum(1)).reshape(n, n)
    t = np.clip(s / .30, 0, 1)
    pelle = pal + salto * (1 - t) ** 2 * (1 + 2 * t)
    pelle = np.where(r2 < .97, np.maximum(pelle, bulbo + .55 * sp - 1.5 * L * np.clip(s - .04, 0, None)), pelle)      # vicino al bordo la palpebra segue il bulbo
    pelle -= .016 * L * np.exp(-((s - .125) / .028) ** 2) * alto * liscio((.46 - np.abs(X - cen[0]) / L) / .22)      # la piega di sopra
    ri = float(np.linalg.norm(ir[1:] - ir[0], axis=1).mean()) if len(ir) == 5 and np.isfinite(ir).all() else .195 * L
    ri = float(np.clip(ri, .165 * L, max(.215, .52 * ap) * L if ap > .45 else .225 * L))
    c = np.clip(ir[0] if len(ir) and np.isfinite(ir[0]).all() else cen, cen - .30 * L, cen + .30 * L)
    # agli angoli la pelle rientra appena (la caruncola); sotto al bulbo c'è posto
    dx = np.abs(X - cen[0]) / L
    velo = membrana(pelle, s > 0) - (1.3 * sp + .10 * L * liscio((.47 - dx) / .13) + .60 * L * liscio((.40 - dx) / .12))
    k = .012 * L
    sotto = z0 + min(.45, np.cos(np.arcsin(min(.75, ri / R))) - .36) * R
    fondo = np.logaddexp(np.minimum(bulbo - .12 * L, sotto) / k, velo / k) * k
    m = liscio((s + .010) / .022)
    H = nd.gaussian_filter(fondo * (1 - m) + pelle * m, .6)
    H = z + (H - z) * (1 - liscio((s - .25) / .08))
    H = H + L * np.interp(s, [-.1, .20, .32, .38, ZONA], [0, 0, .0020, 0, -.012])      # si incrocia con la pelle dove le due coincidono
    # i colori che c'erano; l'occhio dipinto dal motore va via, il bordo della palpebra è più rosa
    col = np.zeros((n, n, 3))
    visto = qt >= 0
    col[visto] = M.colore(qt[visto], pe[visto])
    nor = np.zeros((n, n, 3))
    nor[visto] = np.einsum("nk,nkc->nc", pe[visto], M.n[M.f[qt[visto]]])                  # nel mondo
    fuori = pulito & (s > .055 + .02 * alto)
    tinta = np.median(col[pulito & (s > .10) & (s < .30)], 0)
    viva = membrana(np.where(fuori[..., None], col, 0), fuori)
    strano = liscio((np.linalg.norm(viva - tinta, axis=2) - .07) / .14)       # il bianco, le ciglia e i contorni dipinti dal motore non si allargano sulla palpebra
    q = (liscio((.16 - s) / .09) * (.35 + .65 * strano))[..., None]
    viva = viva * (1 - q) + tinta * q
    rosa = np.clip(tinta * [1.03, .86, .83], 0, 1)
    q = (liscio((.030 - np.abs(s - .004)) / .026) * .55)[..., None]
    viva = viva * (1 - q) + rosa * q
    interno = liscio(((X - cen[0]) * (1 if lato == "destro" else -1) / L - .30) / .10)[..., None]      # la caruncola è solo verso il naso
    q = liscio((-s) / .03)[..., None]
    viva = viva * (1 - q) + np.clip(tinta * ([.86, .74, .72] * (1 - interno) + np.array([.90, .70, .67]) * interno), 0, 1) * q
    viva = nd.gaussian_filter(viva, (.9, .9, 0))                              # la texture del motore è a quadretti: da vicino si vedeva la trama
    piega = (.16 * np.exp(-((s - .125) / .022) ** 2) * alto * liscio((.46 - np.abs(X - cen[0]) / L) / .22))[..., None]
    viva = viva * (1 - piega)
    return dict(L=L, ap=ap, X=X, Y=Y, H=H, z=z, s=s, alto=alto, lo=lo, passo=passo, n=n, C=C, col=viva, tinta=tinta, o=np.r_[cen, z0], R=R, ri=ri, c=c,
                zona=zona, pelle=pelle, nor=nor, ruvido=M.ruvido(qt[visto], pe[visto])), None


def griglia(g, R):
    """La pelle nuova come mesh: vertici, triangoli, uv, normali. [R] = la testa raddrizzata."""
    from scipy import ndimage as nd
    n, k = g["n"], g["zona"]
    l = nd.label(k)[0]
    k = l == l[n // 2, n // 2]
    c = k[:-1, :-1] & k[1:, :-1] & k[:-1, 1:] & k[1:, 1:]
    u = np.zeros((n, n), bool)
    for a, b in ((0, 0), (1, 0), (0, 1), (1, 1)):
        u[a:n - 1 + a, b:n - 1 + b] |= c
    num = np.full((n, n), -1)
    num[u] = np.arange(u.sum())
    J, I = np.nonzero(c)
    a, b, d, e = num[J, I], num[J, I + 1], num[J + 1, I + 1], num[J + 1, I]
    H = g["H"]
    al = (np.abs(H[J, I] - H[J + 1, I + 1]) <= np.abs(H[J, I + 1] - H[J + 1, I]))[:, None]
    F = np.r_[np.where(al, np.c_[a, b, d], np.c_[a, b, e]), np.where(al, np.c_[a, d, e], np.c_[b, d, e])]
    j, i = np.nonzero(u)
    V = np.c_[g["X"][u], g["Y"][u], H[u]]
    # lontano dall'occhio la luce la prende come la pelle di prima (le sue normali), sennò si vedrebbero gli scalini della forma e il bordo della toppa
    N, sua = normali(V, F), g["nor"][u] @ R.T
    bene = (np.linalg.norm(sua, axis=1) > .5) & ((N * sua).sum(1) > .2)
    w = (liscio((g["s"][u] - .13) / .12) * bene)[:, None]
    N = N * (1 - w) + sua * w
    return V, F, np.c_[(i + .5) / n, 1 - (j + .5) / n], N / np.linalg.norm(N, axis=1, keepdims=True)


# ------------------------------------------------------------------ i pezzi dell'occhio
def tornio(prof, ru, n=128):
    """Solido di rotazione attorno a z dal profilo (r, z). [ru] = raggio nella texture, che lo guarda di fronte."""
    a = np.linspace(0, 2 * np.pi, n + 1)
    r, z = np.asarray(prof, float).T
    m = len(r)
    V = np.stack([np.outer(r, np.cos(a)), np.outer(r, np.sin(a)), np.repeat(z[:, None], n + 1, 1)], -1).reshape(-1, 3)
    U = np.stack([.5 + np.outer(ru, np.cos(a)), .5 - np.outer(ru, np.sin(a))], -1).reshape(-1, 2)
    i, j = np.meshgrid(np.arange(m - 1), np.arange(n), indexing="ij")
    p = (i * (n + 1) + j).ravel()
    q = p + n + 1
    return V, np.r_[np.c_[p, p + 1, q], np.c_[p + 1, q + 1, q]], U


VERSIONE = 1          # cambia quando cambia il risultato: i lavori vecchi, riaperti, si rifanno
PUPILLA = .36         # raggio della pupilla / raggio dell'iride


def pezzi(g):
    """Bulbo, pupilla, cornea e lacrima nel sistema della testa raddrizzata."""
    from scipy import ndimage as nd
    R, L, o = g["R"], g["L"], g["o"]
    th = np.arcsin(min(.75, g["ri"] / R))
    ri, zi = R * np.sin(th), R * np.cos(th)
    d = (g["c"] - o[:2]) / R
    d = np.r_[d, np.sqrt(max(.2, 1 - (d ** 2).sum()))]
    d /= np.linalg.norm(d)
    x = np.cross([0, 1, 0], d)
    x /= np.linalg.norm(x)
    B = np.stack([x, np.cross(d, x), d], 1)
    porta = lambda V: V @ B.T + o
    # bulbo: il bianco fino al limbo, poi giù al piano dell'iride, che è appena bombata
    fz, giro = zi - .055 * R, np.pi * .62
    prof = [(R * np.sin(t), R * np.cos(t)) for t in np.linspace(giro, th, 60)]
    ru = [.30 + .20 * min(1, (t - th) / (giro - th)) for t in np.linspace(giro, th, 60)]
    for q in np.linspace(.985, PUPILLA, 40):
        prof.append((q * ri, zi + (fz + .030 * R * (1 - ((q - PUPILLA) / (1 - PUPILLA)) ** 2) - zi) * liscio((1 - q) / .10)))
        ru.append(.30 * q)
    Vb, Fb, Ub = tornio(prof, np.array(ru))
    # la pupilla è un foro: pezzo a parte, nero e senza riflessi suoi (li fa la cornea che ha davanti)
    foro = [(PUPILLA * ri * (1.004 - .10 * t), fz + .032 * R - .25 * R * t) for t in np.linspace(0, 1, 10)] + [(1e-4 * R, fz - .24 * R)]
    Vp, Fp, _ = tornio(foro, np.zeros(len(foro)), 48)
    # cornea: calotta più curva del bulbo, che sul bianco continua come pellicola di lacrima
    rc = max(.65 * R, 1.33 * ri)
    zc, ac = np.sqrt(rc * rc - ri * ri), np.arcsin(ri / rc)
    pe = np.array([(R * 1.006 * np.sin(t), R * 1.006 * np.cos(t)) for t in np.linspace(np.pi * .55, th, 50)] +
                  [(rc * np.sin(t), rc * np.cos(t) - zc + zi * 1.006) for t in np.linspace(ac, .0005, 50)][1:])
    w = np.exp(-((np.arange(len(pe)) - 49) / 5.) ** 2)[:, None]
    pe = pe * (1 - w) + np.stack([nd.gaussian_filter1d(pe[:, k], 4, mode="nearest") for k in (0, 1)], 1) * w
    Vc, Fc, _ = tornio(pe, np.zeros(len(pe)))
    # lacrima: un filo tondo dove la palpebra di sotto tocca il bulbo
    C = g["C"][400:]
    C = C[int(len(C) * .06):int(len(C) * .94)]
    C = C[np.hypot(*(C - o[:2]).T) < .93 * R]
    lac = None
    if len(C) > 12:
        z = o[2] + np.sqrt(np.clip(R * R * 1.012 - ((C - o[:2]) ** 2).sum(1), .02 * R * R, None))
        v = C - g["C"].mean(0)
        P = np.c_[C - v / np.linalg.norm(v, axis=1, keepdims=True) * .006 * L, z + .002 * L][::4]
        lac = filo(P, .0100 * L * np.sin(np.pi * np.linspace(.04, .96, len(P))) ** .5, 8)
    Vb, Vp, Vc = porta(Vb), porta(Vp), porta(Vc)
    def leggi(V, *cosa):
        ij = np.clip((V[:, :2] - g["lo"]) / g["passo"], 0, g["n"] - 1)
        return [nd.map_coordinates(g[k], [ij[:, 1], ij[:, 0]], order=1) for k in cosa]
    # quello che sta sotto le palpebre non deve mai bucarle, nemmeno su un viso piatto
    for V, aria in ((Vb, .012), (Vc, .006)):
        s, pelle = leggi(V, "s", "pelle")
        q = s > .012
        V[q, 2] = np.minimum(V[q, 2], pelle[q] - aria * L)
    # l'ombra delle palpebre sul bulbo: senza, l'occhio sembra appiccicato
    s, al = leggi(Vb, "s", "alto")
    ombra = np.where(s > 0, .30, 1 - .62 * np.exp(-np.clip(-s, 0, None) / .045) * (.35 + .65 * al))
    return dict(bulbo=(Vb, Fb, Ub, ombra), pupilla=(Vp, Fp), cornea=(Vc, Fc), lacrima=lac)


def filo(P, r, n=6):
    """Un tubo lungo i punti [P] coi raggi [r]."""
    T = np.gradient(P, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-20)
    a = np.array([0, 0, 1.]) if abs(T[:, 2]).max() < .9 else np.array([1., 0, 0])
    N = np.cross(T, a)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-20)
    K = np.cross(T, N)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    V = (P[:, None] + r[:, None, None] * (np.cos(t)[None, :, None] * N[:, None] + np.sin(t)[None, :, None] * K[:, None])).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(len(P) - 1), np.arange(n), indexing="ij")
    p, p1 = (i * n + j).ravel(), (i * n + (j + 1) % n).ravel()
    return V, np.r_[np.c_[p, p1, p + n], np.c_[p1, p1 + n, p + n]]


def ciglia(g, seme=0, folte=1.0):
    """Le ciglia: partono dal bordo della palpebra, vanno in avanti e si arcuano (in su quelle di sopra, in giù quelle di sotto), a ciuffetti e tutte
    un po' diverse. Sopra sono più lunghe e più fitte verso l'angolo esterno."""
    from scipy import ndimage as nd
    G, L = np.random.default_rng(seme), g["L"]
    Vs, Fs, base = [], [], 0
    cen = g["C"].mean(0)
    for sopra, quante, lunga in ((True, 84, .190), (False, 42, .100)):
        C = g["C"][:400] if sopra else g["C"][400:][::-1]
        n = max(8, int(quante * folte))
        t = np.sort(np.clip(np.linspace(.07, .97, n) + G.normal(0, .35 / n, n), .05, .98))       # 0 = angolo esterno (il punto 33 o 263)
        ciuffo = np.cumsum(G.random(n) < .38)
        piega = G.normal(0, .20, ciuffo.max() + 1)[ciuffo]
        k = t * (len(C) - 1)
        P = np.stack([np.interp(k, np.arange(len(C)), C[:, c]) for c in (0, 1)], 1)
        T = np.stack([np.interp(k, np.arange(len(C)), nd.gaussian_filter1d(np.gradient(C[:, c]), 9)) for c in (0, 1)], 1)
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        N = np.stack([-T[:, 1], T[:, 0]], 1)
        N *= np.sign(((P - cen) * N).sum(1))[:, None]
        N[:, 1] = np.where(sopra, np.abs(N[:, 1]).clip(.25), -np.abs(N[:, 1]).clip(.25))
        P = P + N / np.linalg.norm(N, axis=1, keepdims=True) * (.016 if sopra else .012) * L
        ij = np.clip((P - g["lo"]) / g["passo"], 0, g["n"] - 1)
        z = nd.map_coordinates(g["H"], [ij[:, 1], ij[:, 0]], order=1) - .004 * L
        lato = (P[:, 0] - cen[0]) / (.5 * L)                                                       # si aprono a ventaglio
        forma = np.interp(t, [0, .12, .35, .7, 1], [.72, 1.0, .95, .72, .42]) if sopra else np.interp(t, [0, .2, .6, 1], [.8, 1, .75, .45])
        lung = lunga * L * forma * G.uniform(.82, 1.12, n)
        for q in range(n):
            v = np.r_[N[q] / np.linalg.norm(N[q]), 0] * .8 + np.r_[(lato[q] * .75 + piega[q]) * np.array([1., 0]), 0]
            v /= np.linalg.norm(v)
            av = np.array([0, 0, 1.])
            p0 = np.r_[P[q], z[q]]
            c1, c2, c3 = (p0 + lung[q] * (a * av + b * v) for a, b in ((.36, .04), (.70, .30), (.80, .74)) ) if sopra else \
                         (p0 + lung[q] * (a * av + b * v) for a, b in ((.40, .10), (.66, .42), (.70, .80)))
            u = np.linspace(0, 1, 8)[:, None]
            B = (1 - u) ** 3 * p0 + 3 * u * (1 - u) ** 2 * c1 + 3 * u * u * (1 - u) * c2 + u ** 3 * c3
            r = (.0042 if sopra else .0032) * L * (1 - .88 * u[:, 0] ** 1.4)
            V, F = filo(B, r, 4)
            Vs.append(V), Fs.append(F + base)
            base += len(V)
    return np.concatenate(Vs), np.concatenate(Fs)


def sopracciglia(M: Modello, w, tri, p, lato, L, C, seme=0):
    """I peli delle sopracciglia, dove il motore le ha dipinte: più scuro è il segno, più sono fitti, quindi forma, buchi e coda sono i suoi. Seguono la
    pelle e il verso vero: in su vicino al naso, poi verso la tempia, in giù alla coda; quelli di sopra e di sotto si incontrano al centro.
    (vertici, triangoli, sfumatura) o (None, perché no)."""
    from scipy import ndimage as nd
    a, b = p[list(CIGLIO[lato]), :2], p[list(SOTTO[lato]), :2]
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return None, "non si vedono"
    asse = (a + b) / 2                                    # dalla coda al naso
    alto = float(np.linalg.norm(a - b, axis=1).max())
    lo, hi = np.r_[a, b].min(0) - .45 * L, np.r_[a, b].max(0) + .45 * L
    n = 260
    passo = float((hi - lo).max()) / (n - 1)
    z, qt, pe = davanti(M, w, tri, lo, passo, n)
    visto = qt >= 0
    if visto.mean() < .4:
        return None, "non si vedono"
    z = np.where(visto, z, np.nanmedian(z[visto]))
    z = nd.gaussian_filter(nd.median_filter(z, 7), 1.2)
    col = np.zeros((n, n, 3))
    col[visto] = M.colore(qt[visto], pe[visto])
    lum = nd.gaussian_filter(np.where(visto, col.mean(2), np.median(col[visto])), 1.5)
    X, Y = lo[0] + passo * np.arange(n), lo[1] + passo * np.arange(n)
    XX, YY = np.meshgrid(X, Y)
    # lungo il sopracciglio (0 coda, 1 naso) e di traverso (−1 sotto, 1 sopra)
    k = np.linspace(0, 4, 81)
    linea = np.stack([np.interp(k, range(5), asse[:, c]) for c in (0, 1)], 1)
    linea = nd.gaussian_filter1d(linea, 5, axis=0, mode="nearest")
    from scipy.spatial import cKDTree
    dist, i = cKDTree(linea).query(np.c_[XX.ravel(), YY.ravel()])
    dist, t = dist.reshape(n, n), (i / 80.).reshape(n, n)
    tg = np.gradient(linea, axis=0)
    tg /= np.linalg.norm(tg, axis=1, keepdims=True)
    su = np.stack([-tg[:, 1], tg[:, 0]], 1)
    su *= np.sign(su[:, 1:2])
    v = (((XX.ravel() - linea[i, 0]) * su[i, 0] + (YY.ravel() - linea[i, 1]) * su[i, 1]) / (.75 * alto)).reshape(n, n)
    # la pelle è quella della fronte appena sopra; se è scura anche lì sono capelli o un cappello
    sopra = visto & (v > 1.6) & (v < 3.2) & (t > .15) & (t < .95) & (dist < 2.6 * alto)
    dentro = visto & (dist < 1.25 * alto)
    if sopra.sum() < 50 or dentro.sum() < 50:
        return None, "non si vedono"
    pelle, nero = np.percentile(lum[sopra], 60), np.percentile(lum[dentro], 6)
    if np.percentile(lum[sopra], 25) < pelle - .6 * (pelle - nero) or pelle - nero < .07:
        return None, "coperte o troppo chiare"
    segno = np.clip((pelle - lum) / (pelle - nero), 0, 1)
    # più in basso della striscia che MediaPipe riconosce è l'ombra dell'orbita, e sulla palpebra non ne crescono
    occhio = cKDTree(C).query(np.c_[XX.ravel(), YY.ravel()])[0].reshape(n, n) / L
    fitto = liscio((segno - .38) / .40) * liscio((np.where(v < 0, .85, 1.15) - dist / alto) / .40) * dentro * liscio((occhio - .20) / .10) * ~dentro_a(C, XX, YY)
    # le ombre dell'orbita sono scure anche loro: conta la macchia che passa per il sopracciglio
    pezzi, _ = nd.label(fitto > .12)
    centro = np.stack([np.interp(np.linspace(8, 74, 30), range(81), linea[:, c]) for c in (0, 1)], 1)
    ij = ((centro - lo) / passo).round().astype(int).clip(0, n - 1)
    buoni = np.unique(pezzi[ij[:, 1], ij[:, 0]])
    fitto = fitto * np.isin(pezzi, buoni[buoni > 0])
    if fitto.sum() * passo ** 2 < .04 * L * L:
        return None, "troppo rade"
    G = np.random.default_rng(100 + seme)
    quanti = int(np.clip(1500 * fitto.sum() * passo ** 2 / (.32 * L * L), 200, 900))
    # sparsi senza ammucchiarsi: fra più posti possibili si tiene quello più lontano dagli altri
    c = np.cumsum(fitto.ravel())
    q = np.searchsorted(c, G.random(quanti * 4) * c[-1]).clip(0, n * n - 1)
    P = np.c_[X[q % n], Y[q // n]] + G.uniform(-.5, .5, (len(q), 2)) * passo
    vicino = cKDTree(P).query(P, k=4)[0].mean(1)
    scelti = np.argsort(-vicino * G.uniform(.6, 1.4, len(q)))[:quanti]
    q, P = q[scelti], P[scelti]
    tt, vv, ff = t.ravel()[q], v.ravel()[q], fitto.ravel()[q]
    fuori = -tg[(tt * 80).round().astype(int)]                                            # verso la tempia, lungo il sopracciglio
    sale = np.interp(tt, [0, .25, .55, .82, 1], [-.10, .08, .34, .85, 1.45]) - .45 * np.clip(vv, -1.2, 1.2) + G.normal(0, .13, quanti)
    segno_x = np.sign(fuori[:, 0])
    ang = np.arctan2(fuori[:, 1], np.abs(fuori[:, 0])) + sale
    d0 = np.stack([np.cos(ang) * segno_x, np.sin(ang)], 1)
    ang = ang - .35 * (1 - .6 * tt)                                                       # poi si piegano verso la tempia
    d1 = np.stack([np.cos(ang) * segno_x, np.sin(ang)], 1)
    lung = L * np.interp(tt, [0, .3, .75, 1], [.14, .205, .20, .135]) * G.uniform(.7, 1.15, quanti) * (.7 + .3 * ff)
    Vs, Fs, Cs, base = [], [], [], 0
    u = np.linspace(0, 1, 7)
    alza = L * (.016 * np.sin(np.pi * np.clip(u * .92 + .02, 0, 1)) ** .8 * (1 - .35 * u) + .004)
    alza[0] = -.012 * L                                                                   # la radice sta dentro la pelle
    grosso = .0034 * L * (1 - .82 * u ** 1.6)
    tono = G.uniform(.72, 1.18, quanti)
    for k in range(quanti):
        xy = P[k] + lung[k] * (u[:, None] * d0[k] + (u ** 2)[:, None] * .5 * (d1[k] - d0[k]))
        g = np.clip((xy - lo) / passo, 0, n - 1)
        zz = nd.map_coordinates(z, [g[:, 1], g[:, 0]], order=1) + alza * G.uniform(.75, 1.25)
        V, F = filo(np.c_[xy, zz], grosso, 4)
        Vs.append(V), Fs.append(F + base), Cs.append(np.full(len(V), tono[k]))
        base += len(V)
    return np.concatenate(Vs), np.concatenate(Fs), np.concatenate(Cs)


# ------------------------------------------------------------------ i colori dell'occhio
def tinte(foto_rgb, f, lato):
    """(iride, quanto è chiaro il bianco, ciglia) dalla foto, coi punti [f] in pixel. None dove non si vede abbastanza."""
    H, W = foto_rgb.shape[:2]
    su, giu, i = f[SU[lato], :2], f[GIU[lato], :2], f[IRIDE[lato]:IRIDE[lato] + 5, :2]
    r = float(np.linalg.norm(i[1:] - i[0], axis=1).mean())
    ir = bianco = None
    x0, y0 = np.floor(np.minimum(su.min(0), giu.min(0)) - 2).astype(int).clip(0)
    x1, y1 = np.ceil(np.maximum(su.max(0), giu.max(0)) + 2).astype(int)
    a = foto_rgb[y0:min(y1, H), x0:min(x1, W)].astype(float) / 255
    if a.size and r >= 2.5:
        Y, X = np.mgrid[y0:y0 + a.shape[0], x0:x0 + a.shape[1]] + .5
        den = dentro_a(np.r_[su, giu[::-1][1:-1]], X, Y)
        q = np.hypot(X - i[0, 0], Y - i[0, 1]) / r
        lum = a.mean(2)
        k = den & (q > .45) & (q < .92)
        if k.sum() >= 8:
            k &= (lum < np.percentile(lum[k], 88)) & (lum > np.percentile(lum[k], 12))       # via i riflessi e l'ombra delle ciglia
            if k.sum() >= 5:
                ir = np.median(a[k], 0)
        k = den & (q > 1.25)
        if k.sum() >= 8:
            bianco = float(np.percentile(lum[k], 70))
    c = f[list(CIGLIO[lato]), :2].astype(int)
    c = c[(c[:, 0] > 0) & (c[:, 1] > 0) & (c[:, 0] < W - 1) & (c[:, 1] < H - 1)]
    cig = None
    if len(c):      # il colore dei peli, non della pelle che si vede fra uno e l'altro
        e = max(1, int(r / 3))
        t = np.concatenate([foto_rgb[max(0, y - e):y + e + 1, max(0, x - e):x + e + 1].reshape(-1, 3) for x, y in c]).astype(float) / 255
        cig = t[t.mean(1) <= np.percentile(t.mean(1), 15)].mean(0)
    return ir, bianco, cig


def pelle_bulbo(colore, chiaro=1., S=1536, seme=1):
    """La texture del bulbo, visto di fronte: fino a 0,30 l'iride, poi il bianco. Il colore è quello della foto, le fibre e le vene si disegnano."""
    import cv2
    from PIL import Image
    from scipy import ndimage as nd
    g = np.random.default_rng(seme)
    y, x = (np.mgrid[0:S, 0:S] + .5) / S - .5
    r = np.hypot(x, y)
    t, q = (np.arctan2(y, x) / (2 * np.pi)) % 1, r / .30

    def rumore(fx, fy, w=2048, h=256):
        a = g.random((fy, fx))
        a = np.c_[a, a[:, :2]]
        v, u = np.mgrid[0:h, 0:w]
        return nd.map_coordinates(a, [v / h * (fy - 1), u / w * fx], order=1, mode="nearest").astype(np.float32)
    polare = lambda a: cv2.remap(np.c_[a, a[:, :1]], (t * a.shape[1]).astype(np.float32), (np.clip(q, 0, 1) * (a.shape[0] - 1)).astype(np.float32), cv2.INTER_LINEAR)
    f = np.clip((polare(.5 * rumore(420, 7) + .3 * rumore(900, 12) + .2 * rumore(170, 5)) - .5) * 2.6 + .5, 0, 1)[..., None]
    on = polare(rumore(38, 6))
    c = np.asarray(colore, float)
    c = np.clip(c.mean() + (c - c.mean()) * 1.35, .02, 1)                     # i riflessi nella foto la sbiadiscono
    c = c * min(1, .62 / c.max())
    iri = c * .30 + (np.clip(c * 1.32 + .05, 0, 1) - c * .30) * f
    k = liscio((.50 + .05 * (on - .5) - q) / .10)[..., None]
    iri = iri * (1 - .55 * k) + np.clip(c * [1.35, 1.02, .62] + [.10, .05, 0], 0, 1) * (.55 + .75 * f) * .55 * k      # più calda attorno alla pupilla
    iri *= (1 - .72 * liscio((q - .80 - .05 * (on - .5)) / .20))[..., None]    # l'anello scuro
    iri *= (.45 + .55 * liscio((q - PUPILLA) / .10))[..., None]
    e, lat = np.clip((r - .30) / .20, 0, 1), np.abs(np.cos(2 * np.pi * t))
    scl = np.array([.86, .835, .80]) * (1 - .10 * e[..., None]) + np.array([.03, -.035, -.045]) * (e * lat)[..., None]
    v = np.zeros((S, S), np.float32)
    for _ in range(90):
        a = g.choice([0, np.pi]) + g.normal(0, .62)
        d, P, sp = a + np.pi + g.normal(0, .25), np.array([.5 + .5 * np.cos(a), .5 + .5 * np.sin(a)]), g.uniform(.8, 2.6)
        for n in range(70):
            d += g.normal(0, .20) + .05 * np.sin(a + np.pi - d)
            Q = P + .0052 * np.array([np.cos(d), np.sin(d)])
            ra = np.hypot(*(Q - .5))
            if ra < .33 + .03 * g.random():
                break
            cv2.line(v, tuple((P * S * 8).astype(int).tolist()), tuple((Q * S * 8).astype(int).tolist()), float(min(1, .30 + .7 * (ra - .30) / .2)),
                     max(1, int(round(sp * (1 - n / 95)))), cv2.LINE_AA, 3)
            P = Q
    v = .65 * cv2.GaussianBlur(v, (0, 0), 1.0) + .6 * cv2.GaussianBlur(v, (0, 0), 3.5)
    scl = scl * (1 - .42 * np.clip(v, 0, 1)[..., None] * [.22, .72, .70])
    m = liscio((q - .965) / .075)[..., None]
    out = (iri * (1 - m) + scl * m) * np.clip(chiaro, .62, 1.0)
    p = liscio((q - PUPILLA * .93) / (PUPILLA * .10))[..., None]
    return Image.fromarray((np.clip(out * p + .010 * (1 - p), 0, 1) * 255).round().astype(np.uint8))


schermo = lambda c: np.where(np.asarray(c) <= .0031308, np.asarray(c) * 12.92, 1.055 * np.maximum(np.asarray(c, float), 1e-9) ** (1 / 2.4) - .055)
lineare = lambda c: np.where(np.asarray(c) <= .04045, np.asarray(c) / 12.92, ((np.asarray(c, float) + .055) / 1.055) ** 2.4)


# ------------------------------------------------------------------ tutto insieme
def tri_attorno(c, P, aria, zm, L):
    """I triangoli (angoli [c]) davanti al riquadro dei punti [P]."""
    lo, hi = P.min(0) - aria, P.max(0) + aria
    return np.flatnonzero((c[..., 0].max(1) > lo[0]) & (c[..., 0].min(1) < hi[0]) & (c[..., 1].max(1) > lo[1]) & (c[..., 1].min(1) < hi[1]) & (c[..., 2].max(1) > zm - 2 * L))


def gia_fatti(dati: bytes) -> bool:
    try:
        return any((n.get("extras") or {}).get("foto3d") == SEGNO for n in Glb(dati).j.get("nodes", []))
    except Exception:
        return False


def rifai(entra: Path, esce: Path, foto=None, fase=lambda t, p: None, con_ciglia=True, det=None, strati=True) -> tuple[bool, list, list]:
    """Mette gli occhi a strati nel GLB a colori [entra] e scrive [esce]. [foto] = la foto principale (percorso), facoltativa. [strati]=False: solo le
    normali sbagliate della pelle (facce.py). Torna (cambiato qualcosa, avvisi, rapporto); se non è cambiato niente [esce] non si scrive."""
    from PIL import Image, ImageOps

    import facce
    import teste
    dati = Path(entra).read_bytes()
    if gia_fatti(dati):
        return False, [], [{"esito": "già fatti"}]
    g = Glb(dati)
    rap, avvisi, fatti = [{"normali_rifatte": facce.nel_glb(g)}], [], 0

    def basta(perche=None):
        if perche:
            rap.append({"esito": perche})
        if rap[0]["normali_rifatte"]:
            Path(esce).write_bytes(g.dati())
        return bool(rap[0]["normali_rifatte"]), avvisi, rap
    if not strati:
        return basta()
    M = Modello(g)
    aperto = det or teste.Visi()
    try:
        fase("Occhi: cerco i visi sul modello", .05)
        visi = visi_del_modello(M, aperto)
        if not visi:
            return basta("nessun viso sul modello")
        fase("Occhi: guardo la foto", .35)
        rgb, nella_foto = None, []
        if foto is not None:
            im = ImageOps.exif_transpose(Image.open(foto))
            if im.mode != "RGB":
                b = Image.new("RGBA", im.size, "white")
                b.alpha_composite(im.convert("RGBA"))
                im = b.convert("RGB")
            rgb = np.asarray(im)
            nella_foto = aperto.cerca(rgb)
    finally:
        if det is None:
            aperto.det.close()
    via = np.zeros(len(M.f), bool)
    mat, peli = {}, 0
    for nv, (R, p, larga, avanti) in enumerate(visi):
        fase(f"Occhi: viso {nv + 1} di {len(visi)}", .45 + .5 * nv / len(visi))
        fv = dalla_foto(p, nella_foto)
        w = M.v @ R.T
        c = w[M.f]
        r = {"viso": nv + 1, "dalla_foto": fv is not None}
        rap.append(r)
        colori = {l: tinte(rgb, fv[1], l) if fv else (None, None, None) for l in SU}
        # i due occhi hanno lo stesso colore: quello che si vede meglio vale per tutti e due
        ir = [x[0] for x in colori.values() if x[0] is not None]
        cig = [x[2] for x in colori.values() if x[2] is not None]
        chiari = [x[1] for x in colori.values() if x[1] is not None]
        # nella foto l'occhio è all'ombra: quanto, lo dice il bianco lì accanto
        iride = np.median(ir, 0) * np.clip(.62 / np.median(chiari), 1, 1.4) if ir and chiari else ir[0] if ir else np.array([.24, .16, .11])
        r["iride"] = [round(float(x), 3) for x in iride] if ir else None
        occhi = {}
        for lato in SU:
            su, giu, ii = punti_occhio(p, fv, lato)
            L = float(np.linalg.norm(su[0] - su[-1]))
            if not (np.isfinite(su).all() and np.isfinite(giu).all() and L > .08 * larga):
                r[lato] = "non si vede"
                continue
            cen = (su.mean(0) + giu.mean(0)) / 2
            z = p[SU[lato] + GIU[lato], 2]
            zm = np.nanmedian(z)
            if avanti[lato] > OSTACOLO:
                r[lato] = "coperto"
                continue
            q = (c[..., 0].max(1) > cen[0] - 1.1 * L) & (c[..., 0].min(1) < cen[0] + 1.1 * L) & (c[..., 1].max(1) > cen[1] - 1.1 * L) & (c[..., 1].min(1) < cen[1] + 1.1 * L) & (c[..., 2].max(1) > zm - 2.5 * L)
            tri = np.flatnonzero(q)
            o, perche = palpebre(M, w, tri, lato, su, giu, ii, z[np.isfinite(z)])
            if o is None:
                r[lato] = perche
                continue
            # la pelle vecchia che sta sotto quella nuova
            ce = c[tri].mean(1)
            ij = np.clip((ce[:, :2] - o["lo"]) / o["passo"], 0, o["n"] - 1).round().astype(int)
            sotto = (o["s"][ij[:, 1], ij[:, 0]] < .27) & (np.abs(ce[:, 2] - o["z"][ij[:, 1], ij[:, 0]]) < .55 * L) & (np.abs(ce[:, 0] - cen[0]) < .95 * L) & (np.abs(ce[:, 1] - cen[1]) < .95 * L)
            via[tri[sotto]] = True
            occhi[lato] = o
        if len(occhi) == 2:      # guardano tutti e due dalla stessa parte: misurati uno alla volta uscivano un po' divergenti
            d = {l: (o["c"] - o["o"][:2]) / o["R"] for l, o in occhi.items()}
            m = (d["destro"] + d["sinistro"]) / 2
            for l, o in occhi.items():
                o["c"] = o["o"][:2] + o["R"] * (d[l] * .15 + m * .85)
        for lato, o in occhi.items():
            # ---- i pezzi
            mondo = lambda V: V @ R
            V, F, U, N = griglia(o, R)
            pelle = np.clip(o["col"][::-1], 0, 1)
            im = Image.fromarray((pelle * 255).round().astype(np.uint8)).resize((512, 512), Image.BICUBIC)
            nome = f"{lato}" if len(visi) == 1 else f"{lato} {nv + 1}"
            g.aggiungi(f"Palpebre {nome}", mondo(V), F, g.materiale("Pelle occhi", ruvido=o["ruvido"], tex=g.texture(im), doubleSided=True), U, nor=mondo(N))
            if ("bulbo", nv) not in mat:
                chiaro = np.clip((np.median(chiari) if chiari else .62) / .62, .70, 1.0)
                # niente riflessi suoi: li fa la cornea che ha davanti, e due volte l'iride scura usciva velata di grigio
                mat["bulbo", nv] = g.materiale("Bulbo", ruvido=.9, tex=g.texture(pelle_bulbo(iride, chiaro, seme=nv + 1)), extensions={"KHR_materials_specular": {"specularFactor": 0.0}})
                scure = np.clip((np.median(cig, 0) if cig else np.array([.12, .09, .07])) * .60, .012, .16)
                mat["ciglia", nv] = g.materiale("Ciglia", lineare(scure), .55)
            if "cornea" not in mat:
                vetro = lambda ior: {"KHR_materials_transmission": {"transmissionFactor": 1.0}, "KHR_materials_ior": {"ior": ior}}
                mat["cornea"] = g.materiale("Cornea", ruvido=.03, extensions=vetro(1.376))
                mat["lacrima"] = g.materiale("Lacrima", ruvido=.05, extensions=vetro(1.336))
                mat["pupilla"] = g.materiale("Pupilla", (.002,) * 3, 1.0, extensions={"KHR_materials_unlit": {}})
            P = pezzi(o)
            ce = mondo(o["o"][None])[0]
            b = g.aggiungi(f"Occhio {nome}", mondo(P["bulbo"][0]), P["bulbo"][1], mat["bulbo", nv], P["bulbo"][2], P["bulbo"][3], centro=ce)
            g.aggiungi(f"Pupilla {nome}", mondo(P["pupilla"][0]) - ce, P["pupilla"][1], mat["pupilla"], sotto=b)
            g.aggiungi(f"Cornea {nome}", mondo(P["cornea"][0]) - ce, P["cornea"][1], mat["cornea"], sotto=b)
            if P["lacrima"]:
                g.aggiungi(f"Lacrima {nome}", mondo(P["lacrima"][0]), P["lacrima"][1], mat["lacrima"])
            if con_ciglia:
                c2 = tri_attorno(c, p[list(CIGLIO[lato] + SOTTO[lato]), :2], .6 * o["L"], zm=np.nanmedian(p[list(CIGLIO[lato]), 2]), L=o["L"])
                x = sopracciglia(M, w, c2, p, lato, o["L"], o["C"], nv * 2 + (lato == "sinistro"))
                if x[0] is None:
                    r[f"sopracciglio {lato}"] = x[1]
                else:
                    V, F, tono = x
                    if ("sopracciglia", nv) not in mat:
                        mat["sopracciglia", nv] = g.materiale("Sopracciglia", lineare(np.clip((np.median(cig, 0) if cig else np.array([.17, .12, .09])) * .55, .015, .40)), .75)
                    g.aggiungi(f"Sopracciglio {nome}", mondo(V), F, mat["sopracciglia", nv], ombra=np.clip(tono, 0, 1) if tono.max() <= 1 else tono / tono.max())
                    peli += 1
                g.aggiungi(f"Ciglia {nome}", *(lambda V, F: (mondo(V), F))(*ciglia(o, nv * 2 + (lato == "sinistro"))), mat["ciglia", nv])
            r[lato] = {"apertura": round(o["ap"], 3), "sguardo": [round(float(x), 2) for x in (o["c"] - o["o"][:2]) / o["R"]]}
            fatti += 1
    if not fatti:
        return basta()
    for p, base, n in M.parti:
        q = via[base:base + n]
        if q.any():
            f = g.leggi(p["indices"]).astype(np.int64).reshape(-1, 3) if "indices" in p else np.arange(n * 3).reshape(-1, 3)
            g.togli(p, q, f)
    fase("Occhi: scrivo il modello", .97)
    Path(esce).write_bytes(g.dati())
    avvisi.append(f"Occhi rifatti a strati ({fatti}): iride, cornea" + (", ciglia" if con_ciglia else "") + (", sopracciglia a peli" if peli else ""))
    return True, avvisi, rap
