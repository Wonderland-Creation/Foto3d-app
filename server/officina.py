"""Gli attrezzi del telefono sul PC: Clean Studio, Statua, colori dalle foto, pezzo meccanico, somiglianza.

I calcoli li fa il codice dell'app (pc/rifinitura.jar, comando Officina, sorgente in rifinitura/Officina.kt): qui si leggono e si scrivono i
file 3D, si toglie lo sfondo alle foto e si tengono i «banchi», cioè i modelli aperti nella pagina Clean Studio.
"""
import json
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageOps

import strumenti

ROOT = Path(__file__).resolve().parent
JAR = ROOT / "pc" / "rifinitura.jar"
FORMATI = (".stl", ".glb", ".gltf", ".obj", ".ply", ".3mf", ".off")
NIENTE = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_uno = threading.Lock()      # un calcolo alla volta: la memoria serve anche ai motori


# ------------------------------------------------------------------ mesh e immagini come le legge il jar
def scrivi_bin(p: Path, v, f, col=None):
    with open(p, "wb") as h:
        h.write(struct.pack("<iii", len(v), len(f), int(col is not None)))
        h.write(np.ascontiguousarray(v, "<f4").tobytes())
        h.write(np.ascontiguousarray(f, "<i4").tobytes())
        if col is not None:
            h.write(np.ascontiguousarray(col, "<f4").tobytes())


def leggi_bin(p: Path):
    b = p.read_bytes()
    nv, nt, c = struct.unpack_from("<iii", b)
    v = np.frombuffer(b, "<f4", nv * 3, 12).reshape(-1, 3)
    f = np.frombuffer(b, "<i4", nt * 3, 12 + nv * 12).reshape(-1, 3)
    return v, f, np.frombuffer(b, "<f4", nv * 3, 12 + nv * 12 + nt * 12).reshape(-1, 3) if c else None


def scrivi_argb(p: Path, im: Image.Image):
    a = np.asarray(im.convert("RGBA"))[..., [2, 1, 0, 3]]     # ARGB little-endian = B G R A
    with open(p, "wb") as h:
        h.write(struct.pack("<ii", im.width, im.height))
        h.write(np.ascontiguousarray(a).tobytes())


def leggi_argb(p: Path) -> Image.Image:
    b = p.read_bytes()
    w, h = struct.unpack_from("<ii", b)
    return Image.fromarray(np.frombuffer(b, np.uint8, w * h * 4, 8).reshape(h, w, 4)[..., [2, 1, 0, 3]].copy(), "RGBA")


def colori(m: trimesh.Trimesh):
    """Il colore di ogni vertice (0..1), dalla texture o dai colori del file; None se non ne ha."""
    try:
        k = m.visual.kind
        if k == "texture":
            c = m.visual.to_color().vertex_colors
        elif k in ("vertex", "face"):
            c = m.visual.vertex_colors
        else:
            return None
        c = np.asarray(c, np.float32)[:, :3] / 255
        return c if len(c) == len(m.vertices) and np.ptp(c) > .02 else None
    except Exception:
        return None


def su_z(v):
    """Y in alto (glTF) → Z in alto (stampa), davanti = −Y."""
    return np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)


def su_y(v):
    return np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1)


# ------------------------------------------------------------------ il jar
def manca(cfg):
    if not JAR.exists():
        return "manca pc/rifinitura.jar"
    if not strumenti.java(cfg, lambda t: None):
        return "manca Java"
    return None


def esegui(cfg, d: Path, cosa: str, dillo=lambda t, p: None, **opz) -> dict:
    """Un comando dell'Officina nella cartella [d]. [dillo](testo, frazione) = avanzamento."""
    if (why := manca(cfg)):
        raise RuntimeError(why)
    cmd = [strumenti.java(cfg, lambda t: dillo(t, 0)), "-Xmx5g", "-Xss16m", "-cp", str(JAR), "Officina", str(d), cosa,
           *(f"{k}={v}" for k, v in opz.items() if v is not None)]
    with _uno, open(d / f"{cosa}.log", "w", encoding="utf-8") as log:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, text=True, encoding="utf-8", errors="replace", creationflags=NIENTE)
        ris = None
        for r in p.stdout:
            if r.startswith("@PROG "):
                _, q, t = r.strip().split(" ", 2)
                dillo(t, float(q))
            elif r.startswith("@RIS "):
                ris = json.loads(r[5:])
        p.wait()
    if ris is None:
        raise RuntimeError(f"Il calcolo si è fermato (codice {p.returncode}): " + (d / f"{cosa}.log").read_text(encoding="utf-8")[-200:])
    if ris.get("errore"):
        raise RuntimeError(ris["errore"])
    return ris


# ------------------------------------------------------------------ lo sfondo delle foto
def senza_sfondo(motori: dict, foto: list, dillo=lambda t, p: None) -> list:
    """Le foto (percorsi) col soggetto ritagliato nella trasparenza. Chi ce l'ha già resta com'è; le altre le scontorna rembg nell'ambiente di TripoSR."""
    out, da_fare = [], []
    for p in map(Path, foto):
        dst = p.with_name(p.stem + "_soggetto.png")
        if not dst.exists():
            im = ImageOps.exif_transpose(Image.open(p))
            if im.mode in ("RGBA", "LA", "P") and np.asarray(im.convert("RGBA"))[..., 3].min() < 250:
                im = im.convert("RGBA")
                im.thumbnail((2048, 2048))
                im.save(dst)
            else:
                da_fare.append((p, dst))
        out.append(dst)
    if da_fare:
        c = next((c for c in motori.values() if any("motore_tripos" in str(a) for a in c.get("args", []))), None)
        py = os.path.expandvars(os.path.expanduser(str((c or {}).get("python") or sys.executable)))
        dillo("Tolgo lo sfondo alle foto", 0)
        r = subprocess.run([py, str(ROOT / "pc" / "scontorna.py"), *(str(x) for t in da_fare for x in t)], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=900, creationflags=NIENTE,
                           env=dict(os.environ, PYTHONUTF8="1", **{k: str(v) for k, v in ((c or {}).get("env") or {}).items() if k != "FOTO3D_SCONTORNO"}))
        if any(not dst.exists() for _, dst in da_fare):
            raise RuntimeError("Non riesco a togliere lo sfondo: " + (r.stderr.strip().splitlines() or ["?"])[-1][:200])
    return out


# ------------------------------------------------------------------ colori dalle foto
def colora(cfg, d: Path, grezzo: Path, su: str, foto: list, viste: list, esce: Path, gia=None, dillo=lambda t, p: None, ombre=True) -> dict:
    """Mette sul modello [grezzo] i colori delle [foto] (soggetti ritagliati; la prima è la principale) e scrive [esce] (GLB, stesse misure di grezzo).
    [viste]: 0 non so, 1 sinistra del soggetto, 2 destra, 3 dietro. [gia] = modello già colorato da cui partire (TRELLIS.2)."""
    d.mkdir(parents=True, exist_ok=True)
    m = trimesh.load(grezzo, force="mesh", process=False)
    m.merge_vertices(merge_tex=True, merge_norm=True)
    v = np.asarray(m.vertices, np.float64)
    z = su_z(v) if str(su).lower() == "y" else v
    c, r = (z.min(0) + z.max(0)) / 2, float(np.ptp(z, axis=0).max()) / 2
    col = None
    if gia is not None:
        g = trimesh.load(gia, force="mesh", process=False)
        if (cg := colori(g)) is not None:
            from scipy.spatial import cKDTree
            _, k = cKDTree(np.asarray(g.vertices)).query(v, workers=-1)
            col = cg[k]
    scrivi_bin(d / "prima.bin", (z - c) / r, m.faces, col)
    for k, f in enumerate(foto):
        scrivi_argb(d / f"foto_{k}.argb", Image.open(f))
    ris = esegui(cfg, d, "colora", dillo, viste=",".join(map(str, viste)), ombre=int(ombre), lato=4096)
    v2, f2, _ = leggi_bin(d / "leggera.bin")
    uv = np.fromfile(d / "uv.f32", "<f4").reshape(-1, 2)
    normali = trimesh.Trimesh(v2, f2, process=False).vertex_normals[f2].reshape(-1, 3)
    z2 = v2[f2].reshape(-1, 3) * r + c
    if str(su).lower() == "y":
        z2, normali = su_y(z2), su_y(normali)
    jpg = d / "pelle.jpg"
    leggi_argb(d / "pelle.argb").convert("RGB").save(jpg, quality=93)
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.open(jpg), metallicFactor=0.0, roughnessFactor=0.85)
    t = trimesh.Trimesh(z2, np.arange(len(z2)).reshape(-1, 3), vertex_normals=normali, process=False,
                        visual=trimesh.visual.TextureVisuals(uv=np.stack([uv[:, 0], 1 - uv[:, 1]], 1), material=mat))
    esce.write_bytes(t.export(file_type="glb", include_normals=True))
    for n in ("prima.bin", "dopo.bin", "leggera.bin", "uv.f32", "pelle.argb", *(f"foto_{k}.argb" for k in range(len(foto)))):
        (d / n).unlink(missing_ok=True)
    return ris


def sana(p: Path):
    """Spigoli con più di due triangoli (TRELLIS.2 e le griglie ne lasciano a migliaia dove due pareti si toccano): si separano senza togliere
    triangoli, come nella consegna dei motori (post.sciogli). Se torna chiusa si riscrive [p]."""
    import post
    v, f, c = leggi_bin(p)
    s = trimesh.Trimesh(v, f, process=False)
    for _ in range(4):      # si ricontrolla come lo rileggerà chi riceve il file: numeri corti e vertici uguali fusi
        s = trimesh.Trimesh(np.asarray(s.vertices, np.float32), s.faces, process=False)
        s.merge_vertices()
        if s.is_watertight:
            break
        s = post.sciogli(s, 1e-4)
    pezzi = s.split(only_watertight=False) if not s.is_watertight else []
    if len(pezzi) > 1:      # le briciole aperte non devono far risultare aperto tutto il resto
        s = trimesh.util.concatenate([q for q in pezzi if len(q.faces) >= 200] or [s])
    if c is not None:
        from scipy.spatial import cKDTree
        c = c[cKDTree(v).query(s.vertices, workers=-1)[1]]
    scrivi_bin(p, s.vertices, s.faces, c)
    return bool(s.is_watertight)


# ------------------------------------------------------------------ Clean Studio: i modelli aperti
class Banchi:
    def __init__(self, cfg, motori, dove: Path):
        self.cfg, self.motori, self.dove, self.vivi = cfg, motori, dove, {}
        dove.mkdir(parents=True, exist_ok=True)
        for d in dove.iterdir():      # copie di lavoro: dopo tre giorni non servono più
            if d.is_dir() and time.time() - d.stat().st_mtime > 3 * 86400:
                shutil.rmtree(d, ignore_errors=True)

    def di(self, bid):
        b = self.vivi.get(bid)
        if b is None and bid.isalnum() and (self.dove / bid / "banco.json").exists():
            b = self.vivi[bid] = json.loads((self.dove / bid / "banco.json").read_text(encoding="utf-8"))
            b.update(stato="pronto", passo="", errore=None)
        return b

    def salva(self, b):
        b["quando"] = time.time()
        (self.dove / b["id"] / "banco.json").write_text(json.dumps(b, ensure_ascii=False), encoding="utf-8")

    def nuovo(self, nome, dati: bytes = None, da=None, scala_mm=None, foto=None, grezzo=False):
        """[dati] = file caricato, oppure [da] = percorso di un modello già qui (un lavoro). [scala_mm] = lato lungo voluto."""
        bid = uuid.uuid4().hex[:12]
        d = self.dove / bid
        d.mkdir()
        est = Path(nome).suffix.lower()
        try:
            if est not in FORMATI:
                raise RuntimeError(f"Formato {est or '?'} non supportato: {', '.join(x[1:].upper() for x in FORMATI)}")
            src = d / ("origine" + est)
            src.write_bytes(dati) if dati is not None else shutil.copyfile(da, src)
            m = trimesh.load(src, force="mesh", process=False)
            if not len(getattr(m, "faces", [])):
                raise RuntimeError("Il file non contiene una superficie")
            v = np.asarray(m.vertices, np.float64)
            if est in (".glb", ".gltf"):
                v = su_z(v)
            note, lato = [], float(np.ptp(v, axis=0).max())
            if scala_mm is None and lato < 5:      # i GLB dei motori IA sono in metri o in unità a caso: 100 mm come fanno i nostri motori
                scala_mm = 100.0
                note.append("Il file non dice la misura: portato a 100 mm di lato lungo.")
            if scala_mm:
                v = v * (scala_mm / lato)
            v = v - [*((v.min(0) + v.max(0)) / 2)[:2], v[:, 2].min()]
            scrivi_bin(d / "prima.bin", v, m.faces, colori(m))
            b = {"id": bid, "nome": Path(nome).stem, "stato": "pronto", "passo": "", "avanti": 0, "errore": None, "note_apertura": note,
                 "misure": [round(float(x), 1) for x in np.ptp(v, axis=0)], "fatto": None, "confronto": None, "foto": None, "grezzo": grezzo}
            b["diagnosi"] = esegui(self.cfg, d, "diagnosi")
            b["sciolti"] = b["diagnosi"].get("doppi", 0)
            if b["sciolti"]:
                sana(d / "prima.bin")
            if foto:
                shutil.copyfile(foto, d / "foto.png")
                b["foto"] = "foto.png"
        except Exception:
            shutil.rmtree(d, ignore_errors=True)
            raise
        self.vivi[bid] = b
        self.salva(b)
        return b

    def fai(self, b, cosa, f):
        """Un calcolo lungo in sottofondo, uno alla volta per banco."""
        if b["stato"] == "lavora":
            raise RuntimeError("Sto già lavorando su questo modello")
        b.update(stato="lavora", passo="Preparo", avanti=0, errore=None, da=time.time())

        def corre():
            try:
                f(lambda t, p: b.update(passo=t, avanti=p))
                b.update(stato="pronto", passo="", avanti=1, durata=round(time.time() - b["da"], 1))
            except Exception as e:
                b.update(stato="pronto", passo="", errore=str(e) or e.__class__.__name__)
            self.salva(b)
        threading.Thread(target=corre, daemon=True).start()
        return b

    def modifica(self, b, cosa, **opz):
        d = self.dove / b["id"]

        def f(dillo):
            r = esegui(self.cfg, d, cosa, dillo, **opz)
            if not r["chiusa"]:
                dillo("Separo le pareti che si toccano", .95)
                prima = (d / "dopo.bin").read_bytes()
                if sana(d / "dopo.bin"):
                    r.update(esegui(self.cfg, d, "diagnosi", file="dopo.bin"))
                else:
                    (d / "dopo.bin").write_bytes(prima)
            if b.get("sciolti"):
                r["note"].insert(0, f"Separati {b['sciolti']:,} spigoli dove due pareti si toccavano.".replace(",", "."))
            dillo("Salvo i file", .96)
            v, t, c = leggi_bin(d / "dopo.bin")
            r["misure"] = [round(float(x), 1) for x in np.ptp(v, axis=0)]
            m = trimesh.Trimesh(v, t, process=False)
            for est in ("stl", "3mf"):
                m.export(d / f"dopo.{est}")
            y = trimesh.Trimesh(su_y(v), t, process=False, vertex_colors=None if c is None else (np.c_[c, np.ones(len(c))] * 255).round().clip(0, 255).astype(np.uint8))
            y.export(d / "dopo.glb")
            y.export(d / "dopo.obj")
            b.update(fatto=dict(r, cosa=cosa), confronto=None)
        return self.fai(b, cosa, f)

    def usa(self, b):
        """Il risultato diventa il modello di partenza: così si pulisce e poi si fa la statua."""
        d = self.dove / b["id"]
        if not (d / "dopo.bin").exists():
            raise RuntimeError("Non c'è ancora un risultato")
        shutil.move(d / "dopo.bin", d / "prima.bin")
        b.update(diagnosi=esegui(self.cfg, d, "diagnosi"), misure=b["fatto"]["misure"], fatto=None, confronto=None, sciolti=0)
        self.salva(b)
        return b

    def confronta(self, b, foto: bytes = None, nome="foto.png", posa=None):
        d = self.dove / b["id"]
        if foto:
            for x in d.glob("foto*"):
                x.unlink()
            f = d / ("foto" + (Path(nome).suffix.lower() or ".jpg"))
            f.write_bytes(foto)
            b.update(foto=f.name, confronto=None)
        if not b.get("foto"):
            raise RuntimeError("Scegli prima la foto")

        def f(dillo):
            s = Image.open(senza_sfondo(self.motori, [d / b["foto"]], dillo)[0]).convert("RGBA")
            al = np.asarray(s)[..., 3] > 127
            if not al.any():
                raise RuntimeError("Nella foto non trovo un soggetto da confrontare")
            s.thumbnail((640, 640), Image.LANCZOS)
            scrivi_argb(d / "foto_0.argb", s)
            if not (b.get("fatto") and (d / "dopo.bin").exists()):
                (d / "dopo.bin").unlink(missing_ok=True)
            r = esegui(self.cfg, d, "confronta", dillo, posa=posa)
            fondo = Image.new("RGBA", s.size, (34, 34, 34, 255))
            fondo.alpha_composite(s)
            fondo.convert("RGB").save(d / "cfr_foto.png")
            for n in ("modello_prima", "modello_dopo", "scarto_prima", "scarto_dopo"):
                if (d / f"{n}.argb").exists():
                    leggi_argb(d / f"{n}.argb").save(d / f"cfr_{n}.png")
                    (d / f"{n}.argb").unlink()
                else:
                    (d / f"cfr_{n}.png").unlink(missing_ok=True)
            b["confronto"] = dict(r, dopo=(d / "cfr_modello_dopo.png").exists())
        return self.fai(b, "confronta", f)


def installa(app, cfg, motori, dove: Path, lavoro):
    """Gli indirizzi per la pagina. [lavoro](jid) → (percorso del modello, mm del lato lungo, nome, foto senza sfondo o None, forma grezza sì/no)."""
    from fastapi import File, Form, HTTPException, UploadFile
    from fastapi.responses import FileResponse
    from starlette.concurrency import run_in_threadpool

    banchi = Banchi(cfg, motori, dove)

    def prendi(bid):
        b = banchi.di(bid)
        if not b:
            raise HTTPException(404, "Questo modello non è più aperto: caricalo di nuovo")
        return b

    async def prova(f, *a, **k):
        try:
            return await run_in_threadpool(f, *a, **k)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(400, str(e) or e.__class__.__name__)

    @app.post("/api/officina")
    async def apri(modello: UploadFile = File(None), da: str = Form(""), mm: str = Form("")):
        lato = float(mm) if mm.strip() else None
        if da:
            p, scala, nome, foto, grezzo = await prova(lavoro, da)
            return await prova(banchi.nuovo, nome + p.suffix, None, p, lato or scala, foto, grezzo)
        if modello is None:
            raise HTTPException(400, "Scegli un file 3D")
        return await prova(banchi.nuovo, modello.filename or "modello.stl", await modello.read(), None, lato)

    @app.get("/api/officina/{bid}")
    def stato(bid: str):
        b = prendi(bid)
        return dict(b, secondi=int(time.time() - b["da"]) if b["stato"] == "lavora" else None)

    @app.post("/api/officina/{bid}/{cosa}")
    async def fai(bid: str, cosa: str, rifai: str = Form("0"), res: int = Form(256), superficie: int = Form(0), buchi: int = Form(1), triangoli: int = Form(0),
                  pezzetti: str = Form("1"), definizione: int = Form(1), pulizia: int = Form(1), fine: str = Form("1"), posa: str = Form(""), foto: UploadFile = File(None)):
        b = prendi(bid)
        if cosa == "pulisci":
            return await prova(banchi.modifica, b, cosa, rifai=rifai, res=res, superficie=superficie, buchi=buchi, triangoli=triangoli, pezzetti=pezzetti)
        if cosa == "statua":
            return await prova(banchi.modifica, b, cosa, res=res, definizione=definizione, pulizia=pulizia, triangoli=triangoli, fine=fine)
        if cosa == "usa":
            return await prova(banchi.usa, b)
        if cosa == "confronta":
            return await prova(banchi.confronta, b, await foto.read() if foto else None, foto.filename if foto else "", posa or None)
        raise HTTPException(404, "Comando sconosciuto")

    @app.get("/api/officina/{bid}/file/{nome}")
    def scarica(bid: str, nome: str):
        prendi(bid)
        p = dove / bid / nome
        if p.parent != dove / bid or not p.is_file() or not (nome.startswith("cfr_") or nome.split(".")[0] in ("prima", "dopo", "differenze")):
            raise HTTPException(404, "File non trovato")
        return FileResponse(p)

    return banchi
