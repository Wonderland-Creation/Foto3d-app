"""Occhi a strati, bocca e naso veri (bocca.py, naso.py), orecchie vere e capelli, barba e baffi a ciocche (orecchie.py, peli.py), sul modello a colori (GLB): il motore li dipinge su una superficie impastata, qui si rifanno come sono.
Prima di tutto il viso prende le proporzioni di quello della foto (fisionomia.py): i pezzi nuovi si posano su un viso già giusto.

  1. il modello a colori si guarda da più lati e MediaPipe trova i visi; la testa si raddrizza, così si lavora di fronte;
  2. la forma delle palpebre, lo sguardo e il colore dell'iride vengono dalla foto (che è più nitida), messi sugli angoli degli occhi del modello;
  3. la pelle attorno all'occhio si rifà (bordo della palpebra, piega, angolo interno) coi colori che c'erano, e la vecchia si toglie;
  4. dentro ci vanno pezzi separati: bulbo con l'iride incassata, pupilla, cornea trasparente, velo di lacrima, ciglia.

Con gli occhiali la lente diventa vetro, con la tinta che ha nella foto, e l'occhio si fa sotto: sulla pelle che il motore ha lasciato dietro la lente, o su
una rifatta se occhiali e viso sono un pezzo solo. Il resto del modello non si tocca, e nemmeno l'STL. Occhi chiusi, coperti da altro (capelli, una mano) o
troppo piccoli restano com'erano. Sul telefono lo stesso lavoro lo fa LayeredEyes.kt: chi cambia una misura qui la cambia anche là. Misure in larghezze d'occhio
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
GONFIO = .40          # lo stesso, se nella foto l'occhio si vede (o c'è il riflesso di una lente) e il modello lì è color pelle: è il motore che l'ha gonfiato
BIANCO_RIFLESSO = .80  # il bianco dell'occhio in una foto sta fra 0,30 e 0,65: così chiaro, e senza iride, è un riflesso (misurato il 29/12/2026: 0,93)
OSTACOLO = .15        # quanto può stare più avanti, rispetto al resto del viso, quello che c'è al posto dell'occhio: oltre sono occhiali o una ciocca
#                       (misurato il 28/12/2026: occhi scoperti da -0,12 a 0,08; occhiali da sole 0,21 e 0,26)
MIN_VISO = 24         # pixel di viso nel modello visto intero: sotto non si capisce dove sono gli occhi
SEGNO = "occhi"       # extras.foto3d sui pezzi aggiunti: Clean Studio e gli altri attrezzi li riconoscono da qui
PRIMA = "prima"       # extras.foto3d sulla pelle tolta: è una mesh che nessun nodo usa, quindi non si vede, ma chi vuole una superficie sola
#                       (Clean Studio, i colori da passare al pezzo da stampare) la rimette al posto degli occhi e ritrova la forma del motore. I colori
#                       no: l'occhio che il motore dipinge è spesso sbagliato (una macchia bianca), lì c'è l'immagine di quello rifatto (dipinto)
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
                if (m.get("extras") or {}).get("foto3d") == PRIMA and m["extras"].get("solo") != "colori":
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
        nor = normali(V, F) if nor is None else nor
        nor = np.where(np.linalg.norm(nor, axis=1, keepdims=True) > .5, nor, [0, 0, 1.])                  # i triangoli piatti ne lasciano di nulle: fuori regola
        at = dict(POSITION=self.accessorio((V - c).astype("<f4"), "VEC3", 5126, 34962, True), NORMAL=self.accessorio(nor.astype("<f4"), "VEC3", 5126, 34962))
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

    def togli(self, p: dict, via: np.ndarray, f: np.ndarray, dipinti=()):
        """Toglie i triangoli [via] dalla primitiva: indici nuovi al posto dei vecchi. Quelli tolti restano in una mesh che non si vede (PRIMA); quelli dove
        c'era un occhio ([dipinti] = [(quali, uv dei loro tre angoli, materiale, lato massimo dei triangoli, dov'erano nel mondo prima della fisionomia o None)])
        coi colori dell'occhio rifatto."""
        def pezzo(dati, mat, passo):
            _, primo, dove = np.unique(dati[:, :3], axis=0, return_index=True, return_inverse=True)      # le cuciture della vecchia texture qui non servono
            # più fitti: chi passa i colori ai vertici ne prende uno per triangolo, e l'iride su un viso piccolo ne aveva due. Il bordo resta intero, sennò si scuce
            X, Q = infittisci(dati[primo], dove.reshape(-1, 3), lambda m, l: l > passo, bordo=True)
            at = {"POSITION": self.accessorio(X[:, :3].astype("<f4"), "VEC3", 5126, 34962, True), "TEXCOORD_0": self.accessorio(X[:, 6:8].astype("<f4"), "VEC2", 5126, 34962)}
            N = X[:, 3:6] / np.maximum(np.linalg.norm(X[:, 3:6], axis=1, keepdims=True), 1e-20)
            at["NORMAL"] = self.accessorio(np.where(np.linalg.norm(N, axis=1, keepdims=True) > .5, N, [0, 0, 1.]).astype("<f4"), "VEC3", 5126, 34962)
            return dict(attributes=at, indices=self.accessorio(Q.astype("<u4").ravel(), "SCALAR", 5125, 34963), material=mat)
        resta, pezzi, fermi, A = via.copy(), [], [], self.mondo[id(p)]
        for quali, uv, mat, passo, prima in dipinti:
            quali, i = np.unique(quali, return_index=True)
            tenuti = i[resta[quali]]
            uv, i = uv[tenuti], quali[resta[quali]]
            if not len(i):
                continue
            resta[i] = False
            k = f[i].ravel()
            v = self.leggi(p["attributes"]["POSITION"])[k].astype(np.float64)
            n = self.leggi(p["attributes"]["NORMAL"])[k].astype(np.float64) if "NORMAL" in p["attributes"] else normali(v, np.arange(len(v)).reshape(-1, 3))
            pezzi.append(pezzo(np.c_[v, n, uv.reshape(-1, 2)], mat, passo))
            if prima is not None:
                fermi.append(pezzo(np.c_[(prima[tenuti].reshape(-1, 3) - A[:3, 3]) @ np.linalg.inv(A[:3, :3]).T, n, uv.reshape(-1, 2)], mat, passo))
        if resta.any():
            pezzi.insert(0, dict(p, attributes=dict(p["attributes"]), indices=self.accessorio(f[resta].astype("<u4").ravel(), "SCALAR", 5125, 34963)))
        self.j["meshes"].append(dict(name="Pelle di prima", primitives=pezzi, extras={"foto3d": PRIMA, "matrice": A.T.ravel().tolist()}))
        if fermi:        # il modello da stampare non ha la fisionomia: i suoi vertici ritrovano l'occhio dov'è da loro. Non è una superficie in più: solo colori
            self.j["meshes"].append(dict(name="Occhi per i colori", primitives=fermi, extras={"foto3d": PRIMA, "solo": "colori", "matrice": A.T.ravel().tolist()}))
        p["indices"] = self.accessorio(f[~via].astype("<u4").ravel(), "SCALAR", 5125, 34963)

    def sposta(self, p: dict, v: np.ndarray, n: np.ndarray):
        """I vertici della primitiva [p] vanno in [v], con le normali [n] (tutti e due nel mondo). Le altre primitive restano com'erano, anche se dividevano i dati."""
        A = self.mondo[id(p)]
        n = n @ A[:3, :3]
        p["attributes"] = dict(p["attributes"], POSITION=self.accessorio(((v - A[:3, 3]) @ np.linalg.inv(A[:3, :3]).T).astype("<f4"), "VEC3", 5126, 34962, True),
                               NORMAL=self.accessorio((n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)).astype("<f4"), "VEC3", 5126, 34962))
        p["attributes"].pop("TANGENT", None)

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


def infittisci(V, F, lungo, bordo=False, giri=8):
    """Divide a metà i lati che [lungo](punto di mezzo, lunghezza) dice troppo lunghi, finché ce ne sono. Non si apre niente, perché un lato si divide in tutti i
    triangoli che lo hanno. [V] = x, y, z, normale, e quello che si vuole portare dietro (uv); [bordo] = i lati di un triangolo solo no. Il punto nuovo sta sulla
    curva che dicono le normali, non sul lato: tutto in piano, la luce mostrerebbe le faccette dei triangoli di prima."""
    V, F = np.array(V, float), np.asarray(F, np.int64)
    fissi = None
    if bordo:
        e, n = np.unique(np.sort(F[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1), axis=0, return_counts=True)
        e = e[n == 1]
        fissi = e[:, 0] << 32 | e[:, 1]
    for _ in range(giri):
        e = np.sort(F[:, [[0, 1], [1, 2], [2, 0]]], 2)
        a, b = V[e[..., 0], :3], V[e[..., 1], :3]
        si, chi = lungo((a + b) / 2, np.linalg.norm(a - b, axis=2)), e[..., 0] << 32 | e[..., 1]
        if fissi is not None:
            si &= ~np.isin(chi, fissi)
        if not si.any():
            break
        k, dove = np.unique(chi[si], return_inverse=True)
        m = np.full(si.shape, -1)
        m[si] = len(V) + dove.ravel()                          # il vertice nuovo di ogni lato diviso
        a, b = V[k >> 32], V[k & 0xFFFFFFFF]
        c = (a + b) / 2
        d, liscia = b[:, :3] - a[:, :3], ((a[:, 3:6] * b[:, 3:6]).sum(1) > .5)[:, None]      # su uno spigolo resta dritto
        c[:, :3] += TONDO / 4 * liscia * (b[:, 3:6] * (d * b[:, 3:6]).sum(1, keepdims=True) - a[:, 3:6] * (d * a[:, 3:6]).sum(1, keepdims=True))
        c[:, 3:6] /= np.maximum(np.linalg.norm(c[:, 3:6], axis=1, keepdims=True), 1e-20)
        V = np.r_[V, c]
        n, out = si.sum(1), [F[~si.any(1)]]
        q = n == 1                                             # uno: dal mezzo all'angolo di fronte
        i = (si[q].argmax(1)[:, None] + [0, 1, 2]) % 3
        (x, y, z), w = np.take_along_axis(F[q], i, 1).T, m[q].max(1)
        out += [np.c_[x, w, z], np.c_[w, y, z]]
        q = n == 2                                             # due: la punta fra i due, e il resto in due
        i = ((~si[q]).argmax(1)[:, None] + [1, 2, 0]) % 3      # x, y, z con interi solo z-x
        x, y, z = np.take_along_axis(F[q], i, 1).T
        w, u = np.take_along_axis(m[q], i, 1)[:, :2].T
        out += [np.c_[w, y, u], np.c_[x, w, u], np.c_[x, u, z]]
        q = n == 3
        (x, y, z), (w, u, t) = F[q].T, m[q].T
        out += [np.c_[x, w, t], np.c_[w, y, u], np.c_[t, u, z], np.c_[w, u, t]]
        F = np.concatenate(out)
    return V, F


TONDO = .75           # quanto il punto nuovo segue la curva delle normali (Phong tessellation, Boubekeur e Alexa 2008)
FITTO = 1 / 28        # lato massimo dei triangoli attorno agli occhi, in larghezze d'occhio, dove i colori stanno sui vertici: l'iride ne prende una dozzina


def occhi_fitti(m, dove, T=np.eye(4)):
    """[m] (trimesh, il modello da stampare) coi triangoli fitti attorno agli occhi [dove] = [(x, y, z, larghezza)], nel posto del modello del motore che [T] porta
    in quello di [m]. Serve a chi ci mette sopra i colori, che stanno sui vertici; i vertici che c'erano non si muovono."""
    import trimesh
    c, k = np.array(dove, float).reshape(-1, 4), float(np.cbrt(abs(np.linalg.det(T[:3, :3]))))
    p, L = c[:, :3] @ T[:3, :3].T + T[:3, 3], c[:, 3] * k

    def lungo(q, l):
        si = np.zeros(l.shape, bool)
        for a, b in zip(p, L):
            si |= (l > FITTO * b) & (((q - a) ** 2).sum(-1) < (.80 * b) ** 2)
        return si
    V, F = infittisci(np.c_[m.vertices, m.vertex_normals], m.faces, lungo)
    return trimesh.Trimesh(V[:, :3], F, process=False)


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

    def senza(self, via, pelle=()):
        """Una copia senza i triangoli [via] e con le pelli in più [(vertici nel mondo, triangoli, colori)]. [quali] = i triangoli rimasti, nella numerazione
        dell'originale (quelli delle pelli nuove vengono dopo)."""
        import copy
        m, resta = copy.copy(self), np.flatnonzero(~via)
        m.quali, m.f, m.t = np.r_[resta, len(self.f) + np.arange(sum(len(f) for _, f, _ in pelle))], self.f[resta], self.t[resta]
        for v, f, col in pelle:
            if m.tinta is None:
                m.tinta = np.ones((len(m.v), 3), np.float32)
            m.f, m.t = np.r_[m.f, f + len(m.v)], np.r_[m.t, np.full(len(f), len(m.tex))]
            m.tex, m.ruvide = [*m.tex, (None, np.ones(3))], [*m.ruvide, (None, .75)]
            m.v, m.uv, m.n, m.tinta = np.r_[m.v, v], np.r_[m.uv, np.zeros((len(v), 2))], np.r_[m.n, normali(v, f)], np.r_[m.tinta, lineare(col).astype(np.float32)]
        return m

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


def attesi(foto, q):
    """Dove starebbero i 468 punti [q] secondo la forma del viso che MediaPipe ha riconosciuto ([foto], in pixel): vale anche sotto gli occhiali."""
    from teste import simile
    a = np.stack([foto[:, 0], -foto[:, 1], -foto[:, 2]], 1)
    s, R, t = simile(a[:468], q[:468], 6)
    return s * a @ R.T + t


def stacco(foto, q) -> dict:
    """Per ogni occhio, quanto quello che c'è lì sta più avanti di dove dovrebbe, in larghezze d'occhio. [foto] = i punti come li vede MediaPipe, che
    del viso sa la forma anche sotto gli occhiali; [q] = gli stessi punti sulla superficie."""
    e = q[:468, 2] - attesi(foto, q)[:468, 2]
    e -= np.nanmedian(e)
    out = {l: float(np.nanmedian(e[SU[l][1:-1] + GIU[l][1:-1]]) / np.linalg.norm(q[SU[l][0], :2] - q[SU[l][-1], :2])) for l in SU}
    out["bocca"] = float(np.nanmedian(e[[0, 37, 267, 13, 14, 17, 84, 314, 40, 270, 91, 321]]) / np.linalg.norm(q[61, :2] - q[291, :2]))
    out["naso"] = float(np.nanmedian(e[[129, 358, 203, 423, 142, 371, 126, 355, 36, 266, 209, 429]]) / np.linalg.norm(q[129, :2] - q[358, :2]))      # la pelle di fianco
    return out


def visi_del_modello(M: Modello, det) -> list:
    """[(rotazione, punti 3D nella testa raddrizzata, larghezza, stacco, punti attesi)] di ogni viso, visto di fronte e da vicino."""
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
    return [v for v in (di_fronte(M, det, R, c, w) for c, w, R, dritto in trovati if dritto >= .5) if v]


def di_fronte(M: Modello, det, R, c, w):
    """Il viso che sta attorno a [c] (nel mondo), largo circa [w], raddrizzato da [R]: come lo dà visi_del_modello, o None."""
    from teste import largo
    buono = None
    for _ in range(2):        # la seconda volta la testa è già dritta
        cc = R @ c
        im, z, o, k = M.vista(R, cc[:2], 1.7 * w, 1100, 2_500_000)
        f = det(im)
        if not f:
            break
        p = min(f, key=lambda p: np.hypot(*(p[:, :2].mean(0) - 550)))
        q = nel_modello(p, z, o, k)
        buono = (R, q, largo(p) / k, stacco(p, q), attesi(p, q))
        R2 = raddrizza(q @ R)
        if not np.isfinite(R2).all() or np.trace(R2 @ R.T) > 2.996:
            break
        c, R = np.nanmedian(q @ R, 0), R2
    return buono


SIMILE = .075         # quanto può essere diversa, in larghezze di viso, la forma dello stesso viso nella foto e sul modello
SIMILE_ACCANTO = .18  # lo stesso, se a dire che è lui c'è anche il posto che ha accanto a un altro (mezzo nascosto da un mazzo di fiori: 0,143)


def dalla_foto(p, foto_visi):
    """Il viso della foto che è quello del modello: i suoi punti visti di fronte, e quelli in pixel. None se non ce n'è uno che somigli."""
    return abbina([(np.eye(3), p, 1.)], foto_visi)[0][0]


def abbina(visi, foto_visi):
    """Chi è chi: per ogni viso del modello (rotazione, punti, larghezza…) il suo nella foto, o None; e se nella foto non c'è proprio (una macchia che somiglia a
    un viso). Ogni viso della foto vale per uno solo. Con più persone la forma da sola sbaglia, quindi conta anche come stanno messe fra loro."""
    from teste import errore, largo
    n, m = len(visi), len(foto_visi)
    costo = np.array([[errore(f, v[1]) for f in foto_visi] for v in visi]).reshape(n, m)
    costo = np.where(np.isfinite(costo), costo, 1e9)
    dove = [np.nanmedian(v[1], 0) @ v[0] for v in visi]
    lato = [float(np.ptp(f[:468, :2], axis=0).max()) for f in foto_visi]
    mezzo = [f[:, :2].mean(0) for f in foto_visi]

    posa = [raddrizza(f * [1, -1, -1]) for f in foto_visi]

    def stona(i, a, j, b):
        # da che parte guardava la macchina lo dicono le teste: com'è girata quella del modello e com'è girata la stessa nella foto (chi china la testa non sposta la destra dell'altro)
        d = (posa[a].T @ visi[i][0] + posa[b].T @ visi[j][0]) / 2 @ (dove[j] - dove[i]) / ((visi[i][2] + visi[j][2]) / 2)
        f = (mezzo[b] - mezzo[a]) / ((lato[a] + lato[b]) / 2)
        return float(np.hypot(d[0] - f[0], d[1] + f[1]))

    def girato(i, a, j, b):
        # la foto è una sola: di quanti gradi non tornano fra loro le direzioni di scatto che dicono i due visi. Uno finto sulla nuca ne dice una tutta sua
        return float(np.degrees(np.arccos(np.clip((np.trace((posa[a].T @ visi[i][0]).T @ posa[b].T @ visi[j][0]) - 1) / 2, -1, 1))))

    def strano(i, a, j, b):
        return .03 * np.clip(stona(i, a, j, b) - .4, 0, 3) + .002 * max(girato(i, a, j, b) - 45, 0)
    meglio, minimo, ora = [-1] * n, np.inf, [-1] * n

    def prova(i, somma):
        nonlocal meglio, minimo
        if somma >= minimo:
            return
        if i == n:
            meglio, minimo = list(ora), somma
            return
        for k in np.argsort(costo[i]):
            if costo[i][k] < SIMILE_ACCANTO and int(k) not in ora[:i]:
                ora[i] = int(k)
                prova(i + 1, somma + costo[i][k] + sum(strano(j, ora[j], i, int(k)) for j in range(i) if ora[j] >= 0))
        ora[i] = -1
        prova(i + 1, somma + SIMILE_ACCANTO)
    prova(0, 0.)
    certo = [k >= 0 and (costo[i][k] < SIMILE or any(j != i and meglio[j] >= 0 and stona(j, meglio[j], i, k) < .5 and girato(j, meglio[j], i, k) < 65 for j in range(n))) for i, k in enumerate(meglio)]
    meglio = [k if c else -1 for k, c in zip(meglio, certo)]
    tutti = m > 0 and sum(k >= 0 for k in meglio) == m
    out = []
    for k in meglio:
        f = foto_visi[k] if k >= 0 and largo(foto_visi[k]) >= 60 else None
        q = None if f is None else np.stack([f[:, 0], -f[:, 1], -f[:, 2]], 1)
        out.append((None if f is None else (q @ raddrizza(q).T, f), k < 0 and tutti))
    return out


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


# ------------------------------------------------------------------ gli occhiali
ASTINA = .045         # raggio del cerchio della montatura, in larghezze d'occhio
ALFA = .30            # quanto la lente copre il vetro della cornea che ha dietro: di più sparisce il riflesso dell'occhio, di meno quello della lente
VETRO_MIN = .42       # quanta luce passa almeno: dietro lenti nerissime gli occhi ci sono lo stesso, e si devono vedere


def tinta_lenti(rgb, f, lato):
    """Quanta luce passa dalla lente nella foto, per colore: la pelle sotto l'occhio (dietro la lente) rispetto a quella della guancia. None = non si sa."""
    if rgb is None:
        return None
    H, W = rgb.shape[:2]

    def leggi(k):
        r, q = max(1, int(.012 * np.ptp(f[:468, 0]))), []
        for x, y in f[list(k), :2].astype(int):
            if r <= x < W - r and r <= y < H - r:
                q.append(np.median(rgb[y - r:y + r + 1, x - r:x + r + 1].reshape(-1, 3), 0) / 255)
        return lineare(np.median(q, 0)) if len(q) > 1 else None
    dentro, fuori = (leggi(k) for k in (((230, 229, 228, 119, 118), (205, 187, 50, 36, 207)) if lato == "destro" else ((450, 449, 448, 348, 347), (425, 411, 280, 266, 427))))
    return None if dentro is None or fuori is None else np.clip(dentro / np.maximum(fuori, .01), .02, 1)


def e_chiaro(M: Modello, w, p, lato) -> bool:
    """Al posto dell'occhio il modello è chiaro quasi come la pelle degli zigomi? Un riflesso sì, una lente nera o una ciocca no."""
    from scipy.spatial import cKDTree
    albero = cKDTree(w[M.f].mean(1))

    def luce(k):
        q = p[k][np.isfinite(p[k]).all(1)]
        return float(np.median(M.colore(albero.query(q)[1], np.full((len(q), 3), 1 / 3)).mean(1))) if len(q) else 0.
    return luce(SU[lato] + GIU[lato]) > .6 * luce([50, 280, 101, 330, 205, 425])


def occhiali(M: Modello, w, atteso, lato, L, fv, rgb):
    """Le lenti che coprono un occhio diventano vetro, la montatura resta. Dove il motore dietro ha fatto la pelle si usa quella, sennò si rifà dalla
    forma del viso. [atteso] = i 468 punti dove dovrebbe stare la pelle. Torna un dizionario coi pezzi, o (None, perché no)."""
    from scipy import ndimage as nd
    occ = atteso[SU[lato] + GIU[lato]]
    cen, n = occ[:, :2].mean(0), 280
    semi = 1.75 * L
    lo, passo = cen - semi, 2 * semi / (n - 1)
    c = w[M.f]
    q = np.flatnonzero((c[..., 0].max(1) > lo[0]) & (c[..., 0].min(1) < lo[0] + 2 * semi) & (c[..., 1].max(1) > lo[1]) & (c[..., 1].min(1) < lo[1] + 2 * semi) &
                       (c[..., 2].max(1) > occ[:, 2].min() - 1.2 * L))
    su = q[np.cross(c[q, 1] - c[q, 0], c[q, 2] - c[q, 0])[:, 2] > 0]             # solo la parte che guarda avanti
    X, Y = np.meshgrid(lo[0] + passo * np.arange(n), lo[1] + passo * np.arange(n))
    viso = piano_viso(atteso, X, Y, L)
    zf, qt, pe = davanti(M, w, su, lo, passo, n)
    c0 = c[su].mean(1)
    ij = ((c0[:, :2] - lo) / passo).round().astype(int).clip(0, n - 1)
    dietro = c0[:, 2] < zf[ij[:, 1], ij[:, 0]] - .055 * L
    zs, qs, ps = davanti(M, w, su[dietro], lo, passo, n)
    c_e = np.isfinite(zs) & (np.abs(zs - viso) < .75 * L)
    salto = np.where(c_e, zf, 0) - np.where(c_e, zs, 0)
    ap = np.hypot((X - cen[0]) / (.62 * L), (Y - cen[1]) / (.42 * L)) < 1
    if (c_e & (salto > .055 * L))[ap].mean() > .6:       # due strati: la lente davanti e la pelle sotto
        copre, sotto = c_e & (salto > .055 * L), True
    else:                                                # un pezzo solo: la lente è quello che sporge dal viso
        copre, sotto = np.isfinite(zf) & (zf - viso > .10 * L), False
        # in alto la fronte sporge quanto la lente: lì la dice il colore, se è diverso da quello della pelle
        col = np.full((n, n, 3), 9.)
        col[qt >= 0] = M.colore(qt[qt >= 0], pe[qt >= 0])
        lente_, pelle_ = copre & ap, np.isfinite(zf) & (np.abs(zf - viso) < .08 * L) & (np.hypot(X - cen[0], Y - cen[1]) > 1.1 * L)
        if lente_.sum() > .15 * ap.sum() and pelle_.sum() > 200:
            tono, pelle_ = np.median(col[lente_], 0), np.median(col[pelle_], 0)
            if np.abs(tono - pelle_).max() < .12:
                return None, "coperto, ma non da una lente"          # color pelle e tutta d'un pezzo col viso: è uno zigomo gonfio, non una lente
            if np.abs(tono - pelle_).max() > .25:
                copre |= (np.abs(col - tono).max(2) < .13) & (zf - viso > -.20 * L)
    # la pulizia della mesh lascia forellini nella lente: sono suoi anche quelli
    fori, _ = nd.label(~copre)
    copre = copre | (np.bincount(fori.ravel()) < (.08 * L / passo) ** 2)[fori]
    # la lente è la parte larga: ponte, cerniere e stanghette sono strisce
    tutto = copre.copy()
    mezzo = (atteso[133, 0] + atteso[362, 0]) / 2
    copre &= np.abs(X - mezzo) > .30 * L
    copre &= (X > mezzo) == (cen[0] > mezzo)
    d1 = nd.distance_transform_edt(np.pad(copre, 1))[1:-1, 1:-1]
    r = min(.42 * L / passo, .8 * d1[ap].max())
    aperta = nd.distance_transform_edt(d1 <= r) <= r
    l, _ = nd.label(aperta)
    k = np.bincount(l[ap & aperta], minlength=1)
    if not (ap & aperta).any() or aperta[ap].mean() < .6:
        return None, "coperto, ma non da una lente"
    aperta = l == k.argmax()
    if (aperta[0].any() or aperta[-1].any() or aperta[:, 0].any() or aperta[:, -1].any()):
        return None, "coperto, ma non da una lente"
    s = (nd.distance_transform_edt(aperta) - nd.distance_transform_edt(~aperta)) * passo
    s = nd.gaussian_filter(s, .05 * L / passo) - ASTINA * L                      # > 0 dentro il vetro
    # il contorno: dal centro della lente verso fuori, un raggio alla volta
    m = s > 0
    if m.mean() < .02:
        return None, "coperto, ma non da una lente"
    ce = np.array([X[m].mean(), Y[m].mean()])
    a = np.linspace(0, 2 * np.pi, 160, endpoint=False)
    rr = np.arange(0, 2.2 * L, .25 * passo)
    G = [(ce[0] + rr[:, None] * np.cos(a) - lo[0]) / passo, (ce[1] + rr[:, None] * np.sin(a) - lo[1]) / passo]
    v = nd.map_coordinates(s, [G[1], G[0]], order=1, mode="nearest")
    esce = np.argmax(v <= 0, 0)
    if (v[0] <= 0).any() or (esce == 0).any():
        return None, "coperto, ma non da una lente"
    esce = esce - 1 + v[esce - 1, range(160)] / (v[esce - 1, range(160)] - v[esce, range(160)])
    onde = np.fft.rfft(esce * .25 * passo)                                        # una curva sola, senza bozzi
    raggio = np.fft.irfft(onde * np.exp(-(np.arange(len(onde)) / 5.) ** 4), 160)
    # la lente è liscia: il paraboloide che passa per il davanti
    base = lambda x, y: np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
    x, y = (X[m] - ce[0]) / L, (Y[m] - ce[1]) / L
    A, z = base(x, y), zf[m]
    bene = np.isfinite(z)
    for _ in range(4):
        co = np.linalg.solve(A[bene].T @ A[bene] + 1e-9 * np.eye(6), A[bene].T @ z[bene])
        e = np.abs(A @ co - z)
        bene = np.isfinite(z) & (e <= max(np.nanquantile(e, .85), 1e-3 * L))
    lente = lambda x, y: base((x - ce[0]) / L, (y - ce[1]) / L) @ co
    cont = ce + raggio[:, None] * np.stack([np.cos(a), np.sin(a)], 1)
    zc = lente(cont[:, 0], cont[:, 1])
    # quanto è spessa: dalla parete di dietro, se c'è
    spesso = .030 * L
    # i triangoli della lente, tagliati di netto sul contorno
    ang = lambda P: np.interp((np.arctan2(P[..., 1] - ce[1], P[..., 0] - ce[0]) % (2 * np.pi)), np.r_[a, 2 * np.pi], np.r_[raggio, raggio[0]]) - np.hypot(P[..., 0] - ce[0], P[..., 1] - ce[1])
    d = ang(c[q])                                                                # > 0 dentro il contorno
    zp = np.where(np.isfinite(zs) & c_e, zs, viso) if sotto else viso
    g = np.clip((c[q][..., :2] - lo) / passo, 0, n - 1)
    pelle_z = nd.map_coordinates(nd.gaussian_filter(np.where(np.isfinite(zp), zp, viso), 1.), [g[..., 1], g[..., 0]], order=1)
    vetro = c[q][..., 2] > (pelle_z + .5 * np.minimum(lente(c[q][..., 0], c[q][..., 1]) - pelle_z, .30 * L)) if sotto else c[q][..., 2] > pelle_z - .5 * L
    tocca = (d > 0).any(1) & (vetro.sum(1) >= 2)
    misti = q[tocca & (d <= 0).any(1)]
    # tutto quello che è occhiali, anche ponte e cerniere: la pelle si legge senza
    pc = c[q].mean(1)
    ij = ((pc[:, :2] - lo) / passo).round().astype(int).clip(0, n - 1)
    ij = ij[:, 1], ij[:, 0]
    occ_ = nd.maximum_filter(tutto, 5)[ij] & (pc[:, 2] > nd.minimum_filter(np.where(tutto, (zs if sotto else viso) + .5 * np.where(tutto, salto if sotto else .10 * L, 0), np.inf), 5)[ij])
    V, F, U, N = taglia_fuori(M, misti, d[tocca & (d <= 0).any(1)])
    # montatura: un filo tondo sul bordo del taglio, del colore che aveva lì
    bordo = (s <= 0) & (s > -1.6 * ASTINA * L) & (qt >= 0) & aperta
    tono = np.median(M.colore(qt[bordo], pe[bordo]), 0) if bordo.any() else np.array([.03, .03, .03])
    T = np.roll(cont, -1, 0) - np.roll(cont, 1, 0)
    T = np.c_[T, np.roll(zc, -1) - np.roll(zc, 1)]
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    N1 = np.cross(T, [0, 0, 1.])
    N1 /= np.linalg.norm(N1, axis=1, keepdims=True)
    N2 = np.cross(T, N1)
    t = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    Vr = (np.c_[cont, zc - .5 * spesso][:, None] + ASTINA * L * (np.cos(t)[None, :, None] * N1[:, None] + 1.1 * np.sin(t)[None, :, None] * N2[:, None])).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(160), np.arange(12), indexing="ij")
    num = lambda i, j: ((i % 160) * 12 + j % 12).ravel()
    Fr = np.r_[np.c_[num(i, j), num(i, j + 1), num(i + 1, j)], np.c_[num(i, j + 1), num(i + 1, j + 1), num(i + 1, j)]]
    # il vetro: anelli dal centro al bordo
    K = 14
    k = np.linspace(0, 1, K + 1)[1:]
    Pv = np.r_[ce[None], (ce + k[:, None, None] * (cont - ce)[None]).reshape(-1, 2)]
    Vv = np.c_[Pv, lente(Pv[:, 0], Pv[:, 1]) - .5 * spesso]
    i, j = np.meshgrid(np.arange(K - 1), np.arange(160), indexing="ij")
    num = lambda i, j: (1 + i * 160 + j % 160).ravel()
    Fv = np.r_[np.c_[np.zeros(160, int), 1 + np.arange(160), 1 + (np.arange(160) + 1) % 160], np.c_[num(i, j), num(i + 1, j), num(i + 1, j + 1)], np.c_[num(i, j), num(i + 1, j + 1), num(i, j + 1)]]
    x, y = (Pv[:, 0] - ce[0]) / L, (Pv[:, 1] - ce[1]) / L
    Nv = np.stack([-(co[1] + 2 * co[3] * x + co[4] * y) / L, -(co[2] + co[4] * x + 2 * co[5] * y) / L, np.ones(len(x))], 1)
    o = dict(L=L, via=q[tocca], occhiali=q[occ_], taglio=(V, F, U, N, misti), cerchio=(Vr, Fr), tono=tono, vetro=(Vv, Fv, Nv / np.linalg.norm(Nv, axis=1, keepdims=True)), luce=tinta_lenti(rgb, fv[1], lato) if fv else None,
             sotto=sotto, cen=ce, pelle=None)
    fuori = nd.distance_transform_edt(~aperta) * passo / L
    if sotto:      # quella del motore c'è, ma essendo nascosta è rigata: si rifà uguale e pulita, e la sua si toglie
        o["pelle"] = pelle_sotto(M, X, Y, zs, np.where(c_e, qs, -1), ps, None, fuori)
        ij = np.round((c0[dietro][:, :2] - lo) / passo).astype(int).clip(0, n - 1)
        ij = ij[:, 1], ij[:, 0]
        o["via"] = np.r_[o["via"], su[dietro][(fuori[ij] <= .02) & (np.abs(c0[dietro][:, 2] - np.where(c_e, zs, np.inf)[ij]) < .15 * L)]]
    else:
        o["pelle"] = pelle_sotto(M, X, Y, zf, qt, pe, viso, fuori)
    if o["pelle"] is None:
        return None, "coperto, ma non da una lente"
    return o, None


def piano_viso(P, X, Y, L):
    """La superficie liscia che passa per i punti [P] (x, y, z): media dei piani tangenti attorno, coi vicini che contano di più."""
    P = P[:468][np.isfinite(P[:468]).all(1)]
    P = P[(P[:, 0] > X.min() - L) & (P[:, 0] < X.max() + L) & (P[:, 1] > Y.min() - L) & (P[:, 1] < Y.max() + L)]
    passo = 8
    x, y = X[::passo, ::passo], Y[::passo, ::passo]
    z = np.zeros(x.shape)
    for i in np.ndindex(x.shape):
        d = P[:, :2] - (x[i], y[i])
        q = np.exp(-(d ** 2).sum(1) / (2 * (.22 * L) ** 2)) + 1e-9
        A = np.c_[np.ones(len(P)), d / L]
        z[i] = np.linalg.solve((A * q[:, None]).T @ A + np.diag([0, 1e-3, 1e-3]) * q.sum() + 1e-15 * np.eye(3), (A * q[:, None]).T @ P[:, 2])[0]
    from scipy import ndimage as nd
    n = X.shape[0]
    J, I = np.mgrid[0:n, 0:n] / passo
    return nd.map_coordinates(z, [J, I], order=1, mode="nearest")


def taglia_fuori(M, tri, d):
    """La parte dei triangoli [tri] che sta fuori dal contorno ([d] <= 0 ai vertici): vertici, triangoli, uv, normali."""
    P, U, N, n = [], [], [], 0
    F = []
    for t, dd in zip(tri, d):
        k = M.f[t]
        poli = []
        for a in range(3):
            b = (a + 1) % 3
            if dd[a] <= 0:
                poli.append(np.eye(3)[a])
            if (dd[a] <= 0) != (dd[b] <= 0):
                u = dd[a] / (dd[a] - dd[b])
                poli.append(np.eye(3)[a] * (1 - u) + np.eye(3)[b] * u)
        W = np.array(poli)
        P.append(W @ M.v[k]), U.append(W @ M.uv[k]), N.append(W @ M.n[k])
        F += [(n, n + i, n + i + 1) for i in range(1, len(W) - 1)]
        n += len(W)
    if not F:
        return np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((0, 2)), np.zeros((0, 3))
    N = np.concatenate(N)
    return np.concatenate(P), np.array(F), np.concatenate(U), N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-20)


def pelle_sotto(M, X, Y, zf, qt, pe, viso, fuori):
    """La pelle dietro una lente, (V, F, colori). [viso] = la forma del viso, quando dietro il motore non ha fatto niente ([zf] è il davanti): si raccorda
    alla pelle che si vede attorno. None = [zf] è già la pelle di dietro: resta com'è, senza le righe."""
    from scipy import ndimage as nd
    n, visto = X.shape[0], qt >= 0
    L = (X[0, -1] - X[0, 0]) / 3.5
    col = np.zeros((n, n, 3))
    col[visto] = M.colore(qt[visto], pe[visto])
    if viso is None:
        z = membrana(np.where(visto, zf, 0), visto)
        H = nd.gaussian_filter(nd.median_filter(z, 7), 2.0)
        C = membrana(col, visto)
        C = nd.gaussian_filter(np.stack([nd.median_filter(C[..., k], 9) for k in range(3)], -1), (1.2, 1.2, 0))
        return maglia(X, Y, H, C, fuori < .04)
    intorno = visto & (fuori > .16) & (fuori < .60) & (np.abs(zf - viso) < .30 * L)
    if intorno.sum() < 200:
        return None
    tinta = np.median(col[intorno], 0)
    chiara = intorno & (np.abs(col - tinta).max(2) < .16)                         # via montatura, sopracciglia e capelli
    scarto = np.where(chiara, zf - viso, 0)
    giu = float(np.median(scarto[chiara]))
    zona = fuori < .24
    H = viso + membrana(np.where(chiara, np.minimum(scarto, giu + .05 * L), giu), chiara) - .03 * L
    C = membrana(np.where(chiara[..., None], col, tinta), chiara)
    return maglia(X, Y, H, nd.gaussian_filter(C, (3, 3, 0)), zona)


def maglia(X, Y, H, C, zona):
    """Una griglia come superficie: i nodi [zona], coi colori."""
    n = X.shape[0]
    num = np.full((n, n), -1)
    num[zona] = np.arange(zona.sum())
    J, I = np.nonzero(zona[:-1, :-1] & zona[1:, :-1] & zona[:-1, 1:] & zona[1:, 1:])
    a, b, d, e = num[J, I], num[J, I + 1], num[J + 1, I + 1], num[J + 1, I]
    return np.c_[X[zona], Y[zona], H[zona]], np.r_[np.c_[a, b, d], np.c_[a, d, e]], np.clip(C[zona], 0, 1)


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
    q = np.maximum(liscio((.16 - s) / .09) * (.35 + .65 * strano), liscio((.20 - s) / .05) * strano)[..., None]      # il contorno nero del motore sta anche più in là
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


VERSIONE = 12         # cambia quando cambia il risultato: i lavori vecchi, riaperti, si rifanno
PUPILLA = .36         # raggio della pupilla / raggio dell'iride


GIRO = np.pi * .62    # fin dove arriva il bianco del bulbo, dall'asse dello sguardo


def sguardo(g):
    """Dove guarda l'occhio: (mezza apertura dell'iride, assi del bulbo per colonne: destra, su, avanti)."""
    d = (g["c"] - g["o"][:2]) / g["R"]
    d = np.r_[d, np.sqrt(max(.2, 1 - (d ** 2).sum()))]
    d /= np.linalg.norm(d)
    x = np.cross([0, 1, 0], d)
    x /= np.linalg.norm(x)
    return np.arcsin(min(.75, g["ri"] / g["R"])), np.stack([x, np.cross(d, x), d], 1)


def ombra_palpebre(s, alto):
    """Quanta luce arriva sul bulbo: senza l'ombra delle palpebre l'occhio sembra appiccicato."""
    return np.where(s > 0, .30, 1 - .62 * np.exp(-np.clip(-s, 0, None) / .045) * (.35 + .65 * alto))


def dipinto(g, tex, ciglia):
    """L'occhio finito visto di fronte, sulla griglia della toppa (righe dal basso): palpebre, bianco, iride, pupilla e la riga scura delle ciglia. È quello
    che prende chi ha una superficie sola. [tex] = la texture del bulbo; [ciglia] = il loro colore."""
    from PIL import Image
    from scipy import ndimage as nd
    s, al, R, (th, B) = g["s"], g["alto"], g["R"], sguardo(g)
    x, y = (g["X"] - g["o"][0]) / R, (g["Y"] - g["o"][1]) / R
    q = np.stack([x, y, np.sqrt(np.clip(1 - x * x - y * y, 0, None))], -1) @ B
    t = np.arccos(np.clip(q[..., 2] / np.maximum(np.linalg.norm(q, axis=2), 1e-9), -1, 1))
    ru = np.where(t < th, .30 * np.sin(t) / np.sin(th), .30 + .20 * np.minimum(1, (t - th) / (GIRO - th)))
    a, S = np.arctan2(q[..., 1], q[..., 0]), int(np.clip(2 * g["ri"] / g["passo"] / .30, 64, 512))
    im = np.asarray(tex.resize((S, S), Image.LANCZOS), float) / 255              # la texture è molto più fitta della griglia: presa così com'è farebbe puntini
    k = [np.clip((.5 - ru * np.sin(a)) * S - .5, 0, S - 1), np.clip((.5 + ru * np.cos(a)) * S - .5, 0, S - 1)]
    occhio = np.stack([nd.map_coordinates(im[..., c], k, order=1) for c in range(3)], -1)
    occhio = schermo(lineare(occhio) * ombra_palpebre(s, al)[..., None])
    m = liscio(.5 - s / .024)[..., None]
    out = g["col"] * (1 - m) + occhio * m
    m = (np.exp(-((s - .010) / .020) ** 2) * (.15 + .65 * al))[..., None]
    return np.clip(out * (1 - m) + np.asarray(ciglia) * m, 0, 1)


def pezzi(g):
    """Bulbo, pupilla, cornea e lacrima nel sistema della testa raddrizzata."""
    from scipy import ndimage as nd
    R, L, o, (th, B) = g["R"], g["L"], g["o"], sguardo(g)
    ri, zi = R * np.sin(th), R * np.cos(th)
    porta = lambda V: V @ B.T + o
    # bulbo: il bianco fino al limbo, poi giù al piano dell'iride, che è appena bombata
    fz, giro = zi - .055 * R, GIRO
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
    ombra = ombra_palpebre(*leggi(Vb, "s", "alto"))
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
BIANCO = np.array([.86, .835, .80])          # il bianco dell'occhio, in una luce neutra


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
        # che luce c'è lo dice il bianco lì accanto: sotto una lampadina un occhio grigio-verde sembra marrone
        k, luce = den & (q > 1.25), np.ones(3)
        if k.sum() >= 8:
            bianco = float(np.percentile(lum[k], 70))
            b = np.median(a[k][lum[k] >= np.percentile(lum[k], 50)], 0)
            luce = np.clip(b.mean() / np.maximum(b, .02) * BIANCO / BIANCO.mean(), .75, 1.4) ** .8
        k = den & (q > .45) & (q < .92)
        if k.sum() >= 8:
            k &= (lum < np.percentile(lum[k], 88)) & (lum > np.percentile(lum[k], 12))       # via i riflessi e l'ombra delle ciglia
            if k.sum() >= 5:
                ir = np.median(a[k], 0)
                b = den & (q < .30)
                velo = np.percentile(a[b], 10, 0) if b.sum() > 3 else np.zeros(3)      # la pupilla è nera: quello che si vede lì è luce sulla lente o sulla cornea
                ir = None if velo.mean() > .35 else np.clip(ir * luce - max(float((velo * luce).mean()) - .035, 0), .02, 1)      # tolta la tinta della lampada, quella luce è bianca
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


TAGLIO = .93          # dove finisce la pelle vecchia: lì quella nuova le sta appena sopra


def taglia(M, R, w, via, zone):
    """I triangoli grandi a cavallo del bordo di una toppa si tagliano lungo il bordo: interi sbordano sopra alla pelle nuova, tolti lasciano un buco.
    [zone] = (quanto si è lontani, triangoli che riguarda, passo) di naso e bocca. Segna in [via] quelli tagliati e torna le parti che restano, pezzo per pezzo:
    (vertici, triangoli, uv, normali, tinta, materiale)."""
    q = np.unique(np.concatenate([t for _, t, _ in zone]))
    q = q[~via[q]]
    riguarda = np.zeros((len(zone), len(via)), bool)
    for k, (_, t, _) in enumerate(zone):
        riguarda[k, t] = True

    def lontano(t, X):
        e = np.full(len(X), 9.)
        for k, (f, _, _) in enumerate(zone):
            s = riguarda[k, t]
            e[s] = np.minimum(e[s], f(X[s]))
        return e
    punti = lambda t, B: (np.repeat(t, len(B)), np.einsum("qk,tkc->tqc", B, w[M.f[t]]).reshape(-1, 3))
    griglia = lambda n: np.array([(i, j, n - i - j) for i in range(n + 1) for j in range(n + 1 - i)], float) / n
    B = griglia(6)
    q = q[(lontano(*punti(q, B)).reshape(len(q), len(B)) < TAGLIO).any(1)] if len(q) else q
    if not len(q):
        return []
    lato = np.linalg.norm(w[M.f[q]] - w[M.f[q]][:, [1, 2, 0]], axis=2).max(1)
    quanti = np.clip(np.ceil(lato / min(p for *_, p in zone)), 1, 40).astype(int)
    T, P = [], []                                                    # triangolo di partenza, pesi dei tre angoli di ogni pezzetto
    for n in np.unique(quanti):
        t, B = q[quanti == n], griglia(n)
        dove = {tuple(x): k for k, x in enumerate(np.round(B * n).astype(int).tolist())}
        F = [(dove[i, j, n - i - j], dove[i + 1, j, n - i - j - 1], dove[i, j + 1, n - i - j - 1]) for i in range(n) for j in range(n - i)]
        F = np.array(F + [(dove[i + 1, j, n - i - j - 1], dove[i + 1, j + 1, n - i - j - 2], dove[i, j + 1, n - i - j - 1]) for i in range(n) for j in range(n - i - 1)])
        e = lontano(*punti(t, B)).reshape(len(t), -1)[:, F] - TAGLIO      # (triangoli, pezzetti, 3)
        a, b = np.nonzero((e > 0).all(2))
        T.append(t[a]), P.append(B[F[b]])
        for su in (1, 2):                                            # il bordo passa in mezzo: resta la punta, o il resto
            a, b = np.nonzero((e > 0).sum(2) == su)
            x, c = e[a, b], B[F[b]]
            k = ((x > 0) if su == 1 else (x <= 0)).argmax(1)          # l'angolo da solo
            i = (k[:, None] + [0, 1, 2]) % 3
            r = np.arange(len(k))[:, None]
            x, c = x[r, i], c[r, i]
            m1, m2 = (c[:, 0] + (c[:, j] - c[:, 0]) * (x[:, 0] / (x[:, 0] - x[:, j]))[:, None] for j in (1, 2))
            for z in ([(c[:, 0], m1, m2)] if su == 1 else [(m1, c[:, 1], c[:, 2]), (m1, c[:, 2], m2)]):
                T.append(t[a]), P.append(np.stack(z, 1))
    via[q] = True
    T, P, out = np.concatenate(T), np.concatenate(P), []
    for p, base, n in M.parti:
        s = (T >= base) & (T < base + n)
        if s.any():
            misto = lambda A: np.einsum("tqk,tkc->tqc", P[s], A[M.f[T[s]]]).reshape(-1, A.shape[1])
            N = misto(M.n)
            out.append((misto(M.v), np.arange(3 * int(s.sum())).reshape(-1, 3), misto(M.uv) if "TEXCOORD_0" in p["attributes"] else None,
                        N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9), misto(M.tinta) if "COLOR_0" in p["attributes"] and M.tinta is not None else None, p.get("material")))
    return out


def gia_fatti(dati: bytes) -> bool:
    try:
        j = Glb(dati).j
        return any((n.get("extras") or {}).get("foto3d") == SEGNO for n in j.get("nodes", [])) or any("foto3d_viso" in (s.get("extras") or {}) for s in j.get("scenes", []))
    except Exception:
        return False


def che_cosa(dati: bytes) -> tuple[bool, bool, bool, bool, bool]:
    """(ci sono già gli occhi a strati, la bocca vera, il naso vero, le orecchie vere, i peli). La fisionomia non si chiede: sta nei vertici, e ci resta."""
    try:
        nomi = [n.get("name", "") for n in Glb(dati).j.get("nodes", []) if (n.get("extras") or {}).get("foto3d") == SEGNO]
    except Exception:
        return False, False, False, False, False
    return tuple(any(n.startswith(x) for n in nomi) for x in ("Occhio ", "Labbra", "Naso", "Orecchio", ("Capelli", "Barba", "Baffi")))


def rifai(entra: Path, esce: Path, foto=None, fase=lambda t, p: None, con_ciglia=True, det=None, strati=True, con_bocca=True, con_naso=True,
          con_forma=True, con_orecchie=False, con_peli=False, rete=None) -> tuple[bool, list, list]:
    """Porta il viso alla fisionomia della foto ([con_forma]) e mette gli occhi a strati ([strati]), la bocca vera ([con_bocca]), il naso vero ([con_naso]), le orecchie vere ([con_orecchie]) e capelli, barba e baffi a ciocche ([con_peli]) nel GLB a colori
    [entra]; scrive [esce]. [foto] = la foto principale (percorso), facoltativa: senza, la fisionomia resta quella del motore. Senza niente restano solo le normali sbagliate della pelle (facce.py). Torna (cambiato qualcosa, avvisi, rapporto); se non è cambiato niente [esce] non si scrive."""
    import facce
    import teste
    dati = Path(entra).read_bytes()
    if gia_fatti(dati):
        return False, [], [{"esito": "già fatti"}]
    g = Glb(dati)
    rap, avvisi = [{"normali_rifatte": facce.nel_glb(g)}], []

    def basta(perche=None):
        if perche:
            rap.append({"esito": perche})
        if rap[0]["normali_rifatte"]:
            Path(esce).write_bytes(g.dati())
        return bool(rap[0]["normali_rifatte"]), avvisi, rap
    if not (strati or con_bocca or con_naso or con_orecchie or con_peli or con_forma and foto is not None):
        return basta()
    aperto = det or teste.Visi()
    try:
        return _su_tutti(g, esce, foto, fase, con_ciglia, aperto, rap, avvisi, basta, strati, con_bocca, con_naso, con_forma, con_orecchie, con_peli, rete)
    finally:
        if det is None:
            aperto.det.close()


def la_forma(g, M, visi, chi, det, fase, correggere):
    """La fisionomia di ogni viso (fisionomia.py): il modello coi vertici spostati, i visi riletti, una scheda per viso (punti e misure), e le parole di quelli corretti."""
    import fisionomia as fis
    schede, corrette, prima = [], [], M
    visi = list(visi)
    for nv, (R, p, larga, avanti, atteso) in enumerate(visi):
        fv, finto = chi[nv]
        esito = "viso che nella foto non c'è" if finto else "spenta" if not correggere else "senza foto" if fv is None else None
        misure = None
        if esito is None:
            fase(f"Fisionomia: viso {nv + 1} di {len(visi)}", .38 + .07 * nv / len(visi))
            try:
                M2, esito, porta = fis.correggi(M, R, p, fv[1], det, avanti)
            except Exception as x:              # senza, il resto si fa sul viso del motore, come prima
                import traceback
                traceback.print_exc()
                M2, esito = None, f"non riuscita: {str(x)[:120]}"
            if M2 is not None:
                misure = esito.pop("misure")
                c = np.nanmedian(p, 0) @ R
                nuovo = di_fronte(M2, det, R, porta(c[None])[0], larga)
                if nuovo is None or not np.isfinite(nuovo[1][[33, 263, 10, 152]]).all():
                    esito = "col viso corretto i punti non si ritrovano"
                else:
                    M = M2
                    for k, (Ra, pa, la, av, at) in enumerate(visi):      # chi gli sta accanto si è mosso un filo anche lui
                        if k != nv:
                            visi[k] = (Ra, porta(pa @ Ra) @ Ra.T, la, av, porta(at @ Ra) @ Ra.T)
                    visi[nv] = (*nuovo[:3], avanti, nuovo[4])       # quello che ha davanti si giudica prima: dopo gli occhi stanno più avanti, e sembrerebbero occhiali
                    corrette.append(fis.parole(misure))
        s = {} if finto else fis.scheda(visi[nv][1], visi[nv][0])
        schede.append(dict(s, esito=esito, **({"prima_dopo_foto": misure} if misure else {})))
    if M is not prima:
        base = 0
        for i, (p, _, _) in enumerate(M.parti):
            n = g.j["accessors"][p["attributes"]["POSITION"]]["count"]
            v = M.v[base:base + n]
            if (np.abs(v - prima.v[base:base + n]) > 1e-9).any():
                A = g.mondo[id(p)][:3, :3]
                dritto = np.allclose(A, np.eye(3) * A[0, 0], atol=1e-6 * abs(A[0, 0]) + 1e-12) and A[0, 0] > 0     # un pezzo girato non ha le normali nel mondo: si rifanno
                g.sposta(p, v, M.n[base:base + n] if dritto else normali(v, M.f[M.t == i] - base))
            base += n
    return M, visi, schede, corrette


def _su_tutti(g, esce, foto, fase, con_ciglia, aperto, rap, avvisi, basta, strati, con_bocca, con_naso, con_forma, con_orecchie=False, con_peli=False, rete=None):
    from PIL import Image, ImageOps
    M = Modello(g)
    fatti = 0
    fase("Viso: lo cerco sul modello", .05)
    visi = visi_del_modello(M, aperto)
    if not visi:
        return basta("nessun viso sul modello")
    fase("Viso: guardo la foto", .35)
    rgb, nella_foto = None, []
    if foto is not None:
        im = ImageOps.exif_transpose(Image.open(foto))
        if im.mode != "RGB":
            b = Image.new("RGBA", im.size, "white")
            b.alpha_composite(im.convert("RGBA"))
            im = b.convert("RGB")
        rgb = np.asarray(im)
        nella_foto = aperto.cerca(rgb)
    chi, fermo = abbina(visi, nella_foto), M
    M, visi, schede, corrette = la_forma(g, M, visi, chi, aperto, fase, con_forma)
    if schede:
        g.j["scenes"][g.j.get("scene", 0)].setdefault("extras", {})["foto3d_viso"] = [x for x in schede if "punti" in x]
    if corrette:
        avvisi.append("Fisionomia corretta sui punti della foto" + (f" ({len(corrette)} visi)" if len(corrette) > 1 else "") + (": " + ", ".join(corrette[0]) if corrette[0] else ""))
    via, intero = np.zeros(len(M.f), bool), M
    vetro = lambda ior: {"KHR_materials_transmission": {"transmissionFactor": 1.0}, "KHR_materials_ior": {"ior": ior}}
    materiale_di = lambda m, tri: next(p.get("material") for p, base, n in m.parti if base <= tri[0] < base + n)
    mat, peli, con_lenti, bocche, nasi, tagli, dipinti = {}, 0, 0, 0, 0, [], []
    orecchi, chiome, mia = 0, [], None
    for nv, (R, p, larga, avanti, atteso) in enumerate(visi):
        fase(f"Occhi, naso e bocca: viso {nv + 1} di {len(visi)}", .45 + .5 * nv / len(visi))
        fv, finto = chi[nv]
        r = {"viso": nv + 1, "dalla_foto": fv is not None, "fisionomia": schede[nv].get("esito")}
        rap.append(r)
        if finto:
            r["nella_foto"] = "non c'è"
            continue
        w, quale, zona, bordi = intero.v @ R.T, "" if len(visi) == 1 else f" {nv + 1}", None, []
        if con_naso:                        # prima della bocca, che poi si ferma dove comincia lui
            import bocca
            import naso
            try:
                lenti = [l for l in SU if avanti[l] > OSTACOLO]
                e, tolti, zona = naso.metti(g, intero, w, w[intero.f], R, p, fv, rgb, quale, avanti.get("naso", 0), nv + 1, lenti, bocca.dove_labbra(p, fv, rgb) if con_bocca else None)
            except Exception as x:          # il naso non deve far perdere il resto
                import traceback
                traceback.print_exc()
                e, tolti = f"non riuscito: {str(x)[:120]}", None
            r["naso"] = e
            if tolti is not None:
                via[tolti] = True
                bordi.append(zona["taglio"])
                nasi += 1
        if con_bocca:                       # sul modello intero: gli occhiali non la riguardano
            import bocca
            try:
                e, tolti, taglio = bocca.metti(g, intero, w, w[intero.f], R, p, fv, rgb, quale, avanti.get("bocca", 0), nv + 1, zona)
            except Exception as x:          # la bocca non deve far perdere gli occhi
                import traceback
                traceback.print_exc()
                e, tolti = f"non riuscita: {str(x)[:120]}", None
            r["bocca"] = e
            if tolti is not None:
                via[tolti] = True
                bordi.append(taglio)
                bocche += 1
        if con_orecchie or con_peli:        # anche questi sul modello intero
            import orecchie
            import peli as chioma
            fase(f"Orecchie, capelli e barba: viso {nv + 1} di {len(visi)}", .45 + .5 * (nv + .3) / len(visi))
            testa, zone = None, []
            try:
                if rete is None:
                    rete = mia = chioma.Rete()
                testa = chioma.Testa(intero, w, p, rete, fv, rgb)
            except Exception as x:          # senza la rete dei capelli le orecchie si fanno lo stesso
                import traceback
                traceback.print_exc()
                r["peli"] = f"non riusciti: {str(x)[:120]}"
            try:
                fatte = orecchie.tutte(g, intero, w, R, p, quale, testa and (lambda P: testa.capello(P, "H"))) if con_orecchie else {}
            except Exception as x:
                import traceback
                traceback.print_exc()
                r["orecchie"], fatte = f"non riuscite: {str(x)[:120]}", {}
            for lato, (e, tolti, taglio, dove) in fatte.items():
                r[f"orecchio {lato}"] = e
                if tolti is not None:
                    via[tolti] = True
                    bordi.append(taglio)
                    zone.append(dove)
                    orecchi += 1
            if con_peli and testa is not None:
                try:
                    for n in g.j["nodes"]:
                        if n.get("name") in (f"Naso{quale}", f"Labbra{quale}") and (n.get("extras") or {}).get("foto3d") == SEGNO:
                            q = g.j["meshes"][n["mesh"]]["primitives"][0]
                            testa.sopra(g.leggi(q["attributes"]["POSITION"]) @ R.T, g.leggi(q["indices"]).astype(np.int64).reshape(-1, 3))
                    r["peli"] = chioma.metti(g, testa, R, quale, zone, nv + 1, min(1., float(testa.W / np.ptp(intero.v, axis=0).max()) / .07))
                    chiome += [k for k in ("capelli", "barba", "baffi") if k in r["peli"]]
                except Exception as x:
                    import traceback
                    traceback.print_exc()
                    r["peli"] = f"non riusciti: {str(x)[:120]}"
        if bordi:
            tagli.append((R, bordi, quale))
        if not strati:
            continue
        # ---- occhiali: si toglie la lente, sotto si lavora come su un viso scoperto, poi si rimette di vetro
        lenti, coperti, riflessi, M = {}, {}, set(), intero      # sotto un riflesso l'occhio c'è: la forma la dicono i punti della foto, l'iride la presta l'altro
        for lato in SU:
            if avanti[lato] > OSTACOLO:
                L = float(np.linalg.norm(atteso[SU[lato][0], :2] - atteso[SU[lato][-1], :2]))
                o, perche = occhiali(M, M.v @ R.T, atteso, lato, L, fv, rgb)
                if o is None:
                    t = tinte(rgb, fv[1], lato) if fv is not None and avanti[lato] < GONFIO and e_chiaro(M, M.v @ R.T, p, lato) else None
                    if t and t[0] is None and (t[1] or 0) > BIANCO_RIFLESSO:
                        riflessi.add(lato)
                    elif not t or t[0] is None:
                        coperti[lato] = perche
                else:
                    lenti[lato] = o
        if lenti:
            tolti = np.zeros(len(M.f), bool)
            for o in lenti.values():
                tolti[o["via"]] = True
            via |= tolti
            M = M.senza(tolti, [(o["pelle"][0] @ R, *o["pelle"][1:]) for o in lenti.values() if o["pelle"]])
            p = p.copy()
            im, z, o_, k = M.vista(R, np.nanmedian(p, 0)[:2], 1.7 * larga, 1100, 2_500_000)
            sotto = min(aperto(im), key=lambda f: np.hypot(*(f[:, :2].mean(0) - 550)), default=None)
            q = None if sotto is None else nel_modello(sotto, z, o_, k)
            for lato, o in lenti.items():      # gli occhi che il motore ha fatto sotto; se non ce ne sono, dove li mette la forma del viso
                k = SU[lato] + GIU[lato] + list(range(IRIDE[lato], IRIDE[lato] + 5)) + list(CIGLIO[lato] + SOTTO[lato])
                p[k] = atteso[k]
                if o["sotto"] and q is not None and np.isfinite(q[k]).all() and np.linalg.norm(q[k, :2].mean(0) - atteso[k, :2].mean(0)) < .4 * o["L"]:
                    p[k] = q[k]
                buio = o["luce"] is not None and o["luce"].mean() < .35
                o["foto"] = fv is not None and not buio                      # dietro una lente scura dalla foto non si legge né il colore né la forma
        w = M.v @ R.T
        c = w[M.f]
        nascosti = np.isin(M.quali, np.concatenate([o["occhiali"] for o in lenti.values()])) if lenti else np.zeros(len(M.f), bool)
        colori = {l: tinte(rgb, fv[1], l) if fv and l not in riflessi and lenti.get(l, {}).get("foto", True) else (None, None, None) for l in SU}
        # i due occhi hanno lo stesso colore: quello che si vede meglio vale per tutti e due
        ir = [x[0] for x in colori.values() if x[0] is not None]
        cig = [x[2] for x in colori.values() if x[2] is not None]
        chiari = [x[1] for x in colori.values() if x[1] is not None]
        # nella foto l'occhio è all'ombra: quanto, lo dice il bianco lì accanto
        iride = np.median(ir, 0) * np.clip(.62 / np.median(chiari), 1, 1.4) if ir and chiari else ir[0] if ir else np.array([.24, .16, .11])
        r["iride"] = [round(float(x), 3) for x in iride] if ir else None
        occhi, nuove = {}, np.zeros(sum(len(o["pelle"][1]) for o in lenti.values() if o["pelle"]), bool)
        for lato in SU:
            su, giu, ii = punti_occhio(p, fv if lenti.get(lato, {}).get("foto", True) else None, lato)
            L = float(np.linalg.norm(su[0] - su[-1]))
            if not (np.isfinite(su).all() and np.isfinite(giu).all() and L > .08 * larga):
                r[lato] = "non si vede"
                continue
            cen = (su.mean(0) + giu.mean(0)) / 2
            z = p[SU[lato] + GIU[lato], 2]
            zm = np.nanmedian(z)
            if lato in coperti:
                r[lato] = coperti[lato]
                continue
            q = (c[..., 0].max(1) > cen[0] - 1.1 * L) & (c[..., 0].min(1) < cen[0] + 1.1 * L) & (c[..., 1].max(1) > cen[1] - 1.1 * L) & (c[..., 1].min(1) < cen[1] + 1.1 * L) & (c[..., 2].max(1) > zm - 2.5 * L)
            tri = np.flatnonzero(q & ~nascosti)
            o, perche = palpebre(M, w, tri, lato, su, giu, ii, z[np.isfinite(z)])
            if o is None:
                r[lato] = perche
                continue
            # la pelle vecchia che sta sotto quella nuova
            ce = c[tri].mean(1)
            ij = np.clip((ce[:, :2] - o["lo"]) / o["passo"], 0, o["n"] - 1).round().astype(int)
            dz = np.abs(ce[:, 2] - o["z"][ij[:, 1], ij[:, 0]])
            v3 = np.clip((c[tri][..., :2] - o["lo"]) / o["passo"], 0, o["n"] - 1).round().astype(int)
            coperto = o["s"][v3[..., 1], v3[..., 0]].max(1) < .372      # due pelli quasi alla stessa quota sfarfallano: quella di sotto va via fin dove la nuova la copre
            sotto = ((o["s"][ij[:, 1], ij[:, 0]] < .27) & (dz < .55 * L) | coperto & (dz < .05 * L)) & (np.abs(ce[:, 0] - cen[0]) < .95 * L) & (np.abs(ce[:, 1] - cen[1]) < .95 * L)
            q = M.quali[tri[sotto]] if lenti else tri[sotto]
            via[q[q < len(via)]] = True
            nuove[q[q >= len(via)] - len(via)] = True
            o["via"] = q[q < len(via)]
            occhi[lato] = o
        if len(occhi) == 2:      # guardano tutti e due dalla stessa parte: misurati uno alla volta uscivano un po' divergenti
            d = {l: (o["c"] - o["o"][:2]) / o["R"] for l, o in occhi.items()}
            m = (d["destro"] + d["sinistro"]) / 2
            for l, o in occhi.items():
                o["c"] = o["o"][:2] + o["R"] * (d[l] * .15 + m * .85)
        da = 0
        for lato, o in lenti.items():
            nome = f"{lato}" if len(visi) == 1 else f"{lato} {nv + 1}"
            if o["pelle"]:
                V, F, C = o["pelle"]
                N = normali(V, F)
                F, da = F[~nuove[da:da + len(F)]], da + len(F)
                g.aggiungi(f"Pelle sotto la lente {nome}", V @ R, F, g.materiale("Pelle sotto le lenti", ruvido=.75, doubleSided=True), ombra=lineare(C), nor=N @ R)
            V, F, U, N, tri = o["taglio"]
            if len(F):
                g.aggiungi(f"Montatura {nome}", V, F, materiale_di(intero, tri), U, nor=N)
            g.aggiungi(f"Cerchio {nome}", o["cerchio"][0] @ R, o["cerchio"][1], g.materiale("Cerchio", lineare(o["tono"]), .35))
            luce = np.maximum(o["luce"] if o["luce"] is not None else [.5, .5, .5], .06)
            luce = luce * max(1, VETRO_MIN / luce.mean())
            V, F, N = o["vetro"]
            g.aggiungi(f"Lente {nome}", V @ R, F, g.materiale("Vetro degli occhiali", np.clip(luce, 0, 1), .02, extensions={**vetro(1.5), "KHR_materials_specular": {"specularFactor": .35}}, alphaMode="BLEND"), nor=N @ R)
            g.j["materials"][-1]["pbrMetallicRoughness"]["baseColorFactor"][3] = ALFA
            r[f"lente {lato}"] = {"luce": [round(float(x), 2) for x in luce], "pelle": "del motore" if o["sotto"] else "rifatta"}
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
                mat["tex", nv] = pelle_bulbo(iride, chiaro, seme=nv + 1)
                mat["bulbo", nv] = g.materiale("Bulbo", ruvido=.9, tex=g.texture(mat["tex", nv]), extensions={"KHR_materials_specular": {"specularFactor": 0.0}})
                scure = np.clip((np.median(cig, 0) if cig else np.array([.12, .09, .07])) * .60, .012, .16)
                mat["scure", nv], mat["ciglia", nv] = scure, g.materiale("Ciglia", lineare(scure), .55)
            if "cornea" not in mat:
                mat["cornea"] = g.materiale("Cornea", ruvido=.03, extensions=vetro(1.376))
                mat["lacrima"] = g.materiale("Lacrima", ruvido=.05, extensions=vetro(1.336))
                mat["pupilla"] = g.materiale("Pupilla", (.002,) * 3, 1.0, extensions={"KHR_materials_unlit": {}})
            # la pelle del motore, che resta per chi vuole una superficie sola: la forma è la sua, l'occhio è questo
            im = Image.fromarray((dipinto(o, mat["tex", nv], mat["scure", nv])[::-1] * 255).round().astype(np.uint8)).resize((512, 512), Image.BICUBIC)
            uv = np.clip(((intero.v[intero.f[o["via"]]] @ R.T)[..., :2] - o["lo"]) / o["passo"] + .5, .5, o["n"] - .5) / o["n"]
            dipinti.append((o["via"], np.stack([uv[..., 0], 1 - uv[..., 1]], -1), g.materiale("Occhio dipinto", ruvido=o["ruvido"], tex=g.texture(im), doubleSided=True), FITTO * o["L"],
                            fermo.v[intero.f[o["via"]]] if fermo is not intero else None))
            P = pezzi(o)
            ce = mondo(o["o"][None])[0]
            b = g.aggiungi(f"Occhio {nome}", mondo(P["bulbo"][0]), P["bulbo"][1], mat["bulbo", nv], P["bulbo"][2], P["bulbo"][3], centro=ce)
            g.aggiungi(f"Pupilla {nome}", mondo(P["pupilla"][0]) - ce, P["pupilla"][1], mat["pupilla"], sotto=b)
            g.aggiungi(f"Cornea {nome}", mondo(P["cornea"][0]) - ce, P["cornea"][1], mat["cornea"], sotto=b)
            if P["lacrima"]:
                g.aggiungi(f"Lacrima {nome}", mondo(P["lacrima"][0]), P["lacrima"][1], mat["lacrima"])
            if con_ciglia:
                c2 = tri_attorno(c, p[list(CIGLIO[lato] + SOTTO[lato]), :2], .6 * o["L"], zm=np.nanmedian(p[list(CIGLIO[lato]), 2]), L=o["L"])
                c2 = c2[~nascosti[c2]]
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
            r[lato] = {"apertura": round(o["ap"], 3), "sguardo": [round(float(x), 2) for x in (o["c"] - o["o"][:2]) / o["R"]],
                       "dove": [round(float(x), 6) for x in (*mondo((o["o"] + [0, 0, o["R"]])[None])[0], o["L"])]}      # nel posto del modello del motore: vedi occhi_fitti
            fatti += 1
        con_lenti += len(lenti)
    if mia is not None:
        mia.chiudi()
    if not fatti and not con_lenti and not bocche and not nasi and not corrette and not orecchi and not chiome:
        g.j["scenes"][g.j.get("scene", 0)].get("extras", {}).pop("foto3d_viso", None)
        return basta()
    for R, bordi, quale in tagli:           # per ultimi: gli occhi possono aver già tolto qualche triangolo
        for V, F, uv, N, tinta, materiale in taglia(intero, R, intero.v @ R.T, via, bordi):
            g.aggiungi(f"Pelle attorno{quale}", V, F, materiale, uv, ombra=tinta, nor=N)
    for p, base, n in intero.parti:
        q = via[base:base + n]
        if q.any():
            f = g.leggi(p["indices"]).astype(np.int64).reshape(-1, 3) if "indices" in p else np.arange(n * 3).reshape(-1, 3)
            scala = np.cbrt(abs(np.linalg.det(g.mondo[id(p)][:3, :3])))
            miei = [((x[0] >= base) & (x[0] < base + n), *x) for x in dipinti]
            g.togli(p, q, f, [(t[k] - base, uv[k], m, l / scala, None if v is None else v[k]) for k, t, uv, m, l, v in miei])
    fase("Viso: scrivo il modello", .97)
    Path(esce).write_bytes(g.dati())
    if fatti or con_lenti:
        avvisi.append(f"Occhi rifatti a strati ({fatti}): iride, cornea" + (", ciglia" if con_ciglia else "") + (", sopracciglia a peli" if peli else "") +
                      (". Occhiali: le lenti sono di vetro e sotto ci sono gli occhi" if con_lenti else ""))
    if nasi:
        lette = sum(isinstance(r.get("naso"), dict) and "foto" in r["naso"]["narici"] for r in rap)
        avvisi.append(f"Naso rifatto ({nasi}): punta, ali e narici cave" + (", aperte come nella foto" if lette else ""))
    if orecchi:
        avvisi.append(f"Orecchie rifatte ({orecchi}): posto, misura e inclinazione dal modello, pieghe di un orecchio medio")
    if chiome:
        avvisi.append("A ciocche, col verso che si vede sul modello: " + ", ".join(dict.fromkeys(chiome)))
    if bocche:
        aperte = sum(isinstance(r.get("bocca"), dict) and r["bocca"]["apertura"] > 0 for r in rap)
        avvisi.append(f"Bocca rifatta ({bocche}): labbra con forma e colore della foto" + (", denti, gengive e lingua" if aperte else ""))
    return True, avvisi, rap
