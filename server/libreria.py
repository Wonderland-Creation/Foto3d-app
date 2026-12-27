"""Libreria pronta: migliaia di modelli veri con licenza libera, la stessa del telefono (release «libreria-v6» su GitHub).
Sul PC stanno solo l'indice e le anteprime (16 MB, scaricati la prima volta che si cerca); ogni modello arriva quando lo si sceglie."""
import gzip
import json
import re
import struct
import threading
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np

BASE = "https://github.com/Wonderland-Creation/Foto3d-app/releases/download/libreria-v6/"
QUI = Path(__file__).resolve().parent
SEGNO = 0x4D334446
VISTE = 24      # 8 giri × 3 alzi


def _bit(r):
    """Quanti bit accesi per riga."""
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(r).sum(1, dtype=np.int32)
    t = np.array([bin(i).count("1") for i in range(256)], np.uint8)
    return t[np.ascontiguousarray(r).view(np.uint8).reshape(len(r), -1)].sum(1, dtype=np.int32)


def quadro(soggetto, lato=256):
    """Il soggetto (RGBA) su bianco, centrato, largo 1/1,2 del quadro: così sono state viste le impronte."""
    from PIL import Image
    im = soggetto.convert("RGBA")
    b = Image.fromarray(((np.asarray(im)[..., 3] > 127) * 255).astype(np.uint8)).getbbox()
    im = im.crop(b)
    k = lato / 1.2 / max(im.size)
    im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)
    q = Image.new("RGBA", (lato, lato), "white")
    q.alpha_composite(im, ((lato - im.width) // 2, (lato - im.height) // 2))
    return q.convert("RGB")


def _prendi(url, da=None, quanti=None, limite=120):
    r = urllib.request.Request(url, headers={"Range": f"bytes={da}-{da + quanti - 1}"} if da is not None else {})
    with urllib.request.urlopen(r, timeout=limite) as f:
        if da is not None and f.status != 206:
            raise RuntimeError("Il sito non lascia scaricare un modello per volta: riprova più tardi")
        return f.read()


def piatto(t):
    return unicodedata.normalize("NFD", t.lower()).encode("ascii", "ignore").decode()


class Libreria:
    def __init__(self, dove: Path):
        self.dove, self.lock, self.voci, self.testi = dove, threading.Lock(), None, None
        self.parole = json.loads((QUI / "pc" / "parole.json").read_text(encoding="utf-8"))

    def apri(self):
        with self.lock:
            if self.voci is None:
                self.dove.mkdir(parents=True, exist_ok=True)
                for n in ("index.json", "anteprime.bin"):
                    if not (self.dove / n).exists():
                        t = self.dove / (n + ".parte")
                        t.write_bytes(_prendi(BASE + n))
                        t.replace(self.dove / n)
                self.voci = json.loads((self.dove / "index.json").read_text(encoding="utf-8"))["items"]
                self.testi = [piatto(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", x["name"]) + " " + x.get("sub", "")) for x in self.voci]
        return self.voci

    def cerca(self, q, famiglia="", da=0, quante=48):
        voci = self.apri()
        t = " " + piatto(q) + " "
        chiavi = [w for w in re.split(r"[^a-z0-9]+", t) if len(w) > 1]
        inglese = t
        for it in sorted(self.parole, key=len, reverse=True):
            inglese = re.sub(rf"(?<![a-z]){re.escape(piatto(it))}(?![a-z])", self.parole[it], inglese)
        en = [w for w in re.split(r"[^a-z0-9]+", inglese) if len(w) > 1 and w not in ("of", "di", "da", "con", "the", "with")]
        trovate = []
        for n, (x, s) in enumerate(zip(self.voci, self.testi)):
            if famiglia and x.get("family") != famiglia:
                continue
            voto = 0
            for gruppo in (en, chiavi) if en != chiavi else (en,):
                # parola intera meglio di un pezzo di parola: «hat» non è «Hatsune»; il plurale vale quanto il singolare
                v = sum(2 if re.search(rf"(?<![a-z]){re.escape(w.rstrip('s') or w)}(e?s)?(?![a-z])", s) else 1 if len(w) > 4 and w in s else 0 for w in gruppo)
                voto = max(voto, v / (2 * len(gruppo)) if gruppo else 1)
            if voto >= .5:
                trovate.append((-voto, len(s), n))
        if q.strip():
            trovate.sort()
        return {"totale": len(trovate), "voci": [self.voce(n) for _, _, n in trovate[da:da + quante]]}

    # ---------- con la foto
    def impronte(self, dillo=lambda t, p: None):
        """Le sagome e le impronte di tutti i modelli da 24 lati, scaricate la prima volta (55 MB)."""
        self.apri()
        with self.lock:
            if getattr(self, "imp", None) is None:
                quali = ("sil.bin.gz", "dino.bin.gz", "dscale.bin", "pca.bin", "aspect.bin")
                for k, n in enumerate(quali):
                    q = self.dove / n.replace(".gz", "")
                    if not q.exists():
                        dillo("Scarico le impronte della Libreria (55 MB, solo questa volta)", .05 + .4 * k / len(quali))
                        b = _prendi(BASE + n, limite=600)
                        t = q.with_suffix(".parte")
                        t.write_bytes(gzip.decompress(b) if n.endswith(".gz") else b)
                        t.replace(q)
                N = len(self.voci) * VISTE
                self.imp = {"sil": np.memmap(self.dove / "sil.bin", "<u8", "r", shape=(N, 144)), "dino": np.memmap(self.dove / "dino.bin", np.int8, "r", shape=(N, 256)),
                            "scala": np.fromfile(self.dove / "dscale.bin", "<f4"), "aspetto": np.fromfile(self.dove / "aspect.bin", "<f4")}
                pca = np.fromfile(self.dove / "pca.bin", "<f4")
                self.imp.update(media=pca[:1024], comp=pca[1024:].reshape(256, 1024))
        return self.imp

    def simili(self, soggetto, impronta=None, famiglia="", quante=48, dillo=lambda t, p: None):
        """I modelli più simili al [soggetto] (RGBA): contenuto (se c'è l'[impronta]) e sagoma da 24 lati, come LibMatch.stage1 dell'app."""
        d = self.impronte(dillo)
        dillo("Confronto con tutti i modelli", .8)
        a = np.asarray(soggetto)[..., 3] > 127
        y, x = np.nonzero(a)
        if len(x) < 50:
            raise RuntimeError("Nella foto non trovo un soggetto")
        w, h = np.ptp(x) + 1, np.ptp(y) + 1
        lato = max(w, h)
        g = (np.arange(96) + .5) * lato / 96
        gx, gy = (x.min() - (lato - w) / 2 + g).astype(int), (y.min() - (lato - h) / 2 + g).astype(int)
        ok = (gx >= 0) & (gx < a.shape[1]), (gy >= 0) & (gy < a.shape[0])
        s = np.zeros((96, 96), bool)
        s[np.ix_(ok[1], ok[0])] = a[np.ix_(gy[ok[1]], gx[ok[0]])]
        # bit in fila dal più basso, 64 per parola: come LibMatch.pack
        parole = lambda q: np.packbits(q.ravel(), bitorder="little").view("<u8")
        iou = np.zeros(len(d["scala"]), np.float32)
        for q in (s, s[:, ::-1]):
            b, n = parole(q), int(q.sum())
            for k in range(0, len(iou), 20000):
                r = d["sil"][k:k + 20000]
                i = _bit(r & b)
                iou[k:k + 20000] = np.maximum(iou[k:k + 20000], i / np.maximum(1, n + _bit(r) - i))
        voto = iou
        if impronta is not None:
            cos = float(impronta @ d["media"]) + (d["dino"] @ (d["comp"] @ impronta).astype(np.float32)) * d["scala"]
            voto = .35 * iou + .65 * np.clip((cos - .3) / .6, 0, 1)
        meglio = voto.reshape(-1, VISTE).max(1)
        fila = [int(n) for n in np.argsort(-meglio) if not famiglia or self.voci[n].get("family") == famiglia][:quante]
        # le soglie dell'app: sotto, i modelli somigliano solo per caso
        soglia = .60 if impronta is not None else .75
        return {"totale": len(fila), "sicuro": bool(fila and meglio[fila[0]] >= soglia), "contenuto": impronta is not None,
                "voci": [dict(self.voce(n), somiglia=round(float(meglio[n]), 3)) for n in fila]}

    def voce(self, n):
        x = self.apri()[n]
        return {"n": n, "nome": x["name"], "famiglia": x.get("family", ""), "licenza": x.get("license", ""), "autore": x.get("author", ""),
                "pagina": x.get("url", ""), "mm": x.get("size"), "triangoli": x.get("tri")}

    def anteprima(self, n):
        x = self.apri()[n]
        if x.get("tb", 0) <= 0:
            return None
        with (self.dove / "anteprime.bin").open("rb") as f:
            f.seek(x["to"])
            return f.read(x["tb"])

    def modello(self, n) -> Path:
        """Il modello nel formato dell'app: segno, vertici, triangoli, colori sì/no, poi i dati. Scaricato una volta sola."""
        x, p = self.apri()[n], self.dove / f"{n}.bin"
        if not p.exists():
            b = gzip.decompress(_prendi(BASE + f"modelli_{x.get('m', 0)}.bin", x["o"], x["b"]))
            leggi(b)
            p.with_suffix(".parte").write_bytes(b)
            p.with_suffix(".parte").replace(p)
        return p


def leggi(b: bytes):
    """Un modello nel formato dell'app → (vertici, triangoli, colori o None)."""
    if len(b) < 16 or struct.unpack_from("<i", b)[0] != SEGNO:
        raise RuntimeError("Il modello è arrivato rovinato: riprova")
    nv, nt, c = struct.unpack_from("<3i", b, 4)
    if nv <= 0 or nt <= 0 or len(b) < 16 + nv * 12 + nt * 12 + (nv * 12 if c == 1 else 0):
        raise RuntimeError("Il modello è arrivato rovinato: riprova")
    v = np.frombuffer(b, "<f4", nv * 3, 16).reshape(-1, 3)
    t = np.frombuffer(b, "<i4", nt * 3, 16 + nv * 12).reshape(-1, 3)
    return v, t, np.frombuffer(b, "<f4", nv * 3, 16 + nv * 12 + nt * 12).reshape(-1, 3) if c == 1 else None


def impronta_della_foto(motori, soggetto, dove: Path):
    """Di cosa parla la foto, con il lettore di TripoSG se è installato. None se non c'è o non riesce: resta la sagoma."""
    import os
    import subprocess
    for c in motori.values():
        a = [str(x) for x in c.get("args", [])]
        if any("motore_triposg" in x for x in a):
            pesi = Path(a[a.index("--pesi") + 1] if "--pesi" in a else "pretrained_weights/TripoSG")
            pesi = pesi if pesi.is_absolute() else Path(str(c.get("cwd") or ".")) / pesi
            if not (pesi / "image_encoder_dinov2").exists():
                return None
            quadro(soggetto).save(dove / "quadro.png")
            try:
                subprocess.run([os.path.expandvars(os.path.expanduser(str(c["python"]))), str(QUI / "pc" / "impronta.py"), str(dove / "quadro.png"), str(dove / "impronta.f32"), "--pesi", str(pesi)],
                               capture_output=True, timeout=600, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), env=dict(os.environ, **{k: str(v) for k, v in (c.get("env") or {}).items()}))
                return np.fromfile(dove / "impronta.f32", "<f4")
            except (subprocess.SubprocessError, OSError) as e:
                print(f"impronta della foto: {(getattr(e, 'stderr', b'') or b'')[-300:]!r} {e}", flush=True)
                return None
    return None


def installa(app, dove: Path, motori=None):
    import tempfile
    import uuid
    from fastapi import File, Form, HTTPException, UploadFile
    from fastapi.responses import FileResponse, Response
    lib = Libreria(dove)

    def prova(f, *a):
        try:
            return f(*a)
        except IndexError:
            raise HTTPException(404, "Modello non trovato nella libreria")
        except (OSError, EOFError) as e:
            raise HTTPException(502, f"La libreria non risponde: serve internet ({str(e)[:90]})")
        except Exception as e:
            raise HTTPException(400, str(e) or e.__class__.__name__)

    @app.get("/api/libreria")
    def cerca(q: str = "", famiglia: str = "", da: int = 0):
        return prova(lib.cerca, q[:120], famiglia, max(0, da))

    ricerche = {}

    @app.post("/api/libreria/foto")
    async def con_foto(foto: UploadFile = File(...), famiglia: str = Form("")):
        """Cerca i modelli che somigliano alla foto: torna subito un numero, l'esito si chiede a /api/libreria/foto/{numero}."""
        dati, est, k = await foto.read(), Path(foto.filename or "").suffix.lower() or ".png", uuid.uuid4().hex[:12]
        for v in list(ricerche)[:-8]:
            ricerche.pop(v, None)
        r = ricerche[k] = {"id": k, "stato": "lavora", "passo": "Leggo la foto", "avanti": 0, "errore": None}

        def corre():
            import officina
            from PIL import Image
            dillo = lambda t, p: r.update(passo=t, avanti=p)
            try:
                with tempfile.TemporaryDirectory(prefix="cerca_") as d:
                    p = Path(d) / ("foto" + est)
                    p.write_bytes(dati)
                    im = Image.open(officina.senza_sfondo(motori or {}, [p], lambda *_: dillo("Tolgo lo sfondo", .05))[0]).convert("RGBA")
                    im.load()
                    lib.impronte(dillo)
                    dillo("Guardo di cosa si tratta", .5)
                    r["esito"] = lib.simili(im, impronta_della_foto(motori or {}, im, Path(d)), famiglia, 48, dillo)
                r.update(stato="pronto", avanti=1)
            except Exception as e:
                r.update(stato="pronto", errore=f"La libreria non risponde: serve internet ({str(e)[:90]})" if isinstance(e, OSError) else str(e) or e.__class__.__name__)
        threading.Thread(target=corre, daemon=True).start()
        return r

    @app.get("/api/libreria/foto/{k}")
    def esito(k: str):
        if k not in ricerche:
            raise HTTPException(404, "Ricerca scaduta: riprova")
        return ricerche[k]

    @app.get("/api/libreria/{n}/anteprima")
    def anteprima(n: int):
        b = prova(lib.anteprima, abs(n))
        if not b:
            raise HTTPException(404, "Senza anteprima")
        return Response(b, media_type="image/png" if b[:4] == b"\x89PNG" else "image/jpeg")

    @app.get("/api/libreria/{n}/modello.bin")
    def modello(n: int):
        return FileResponse(prova(lib.modello, abs(n)), media_type="application/octet-stream")
    return lib
