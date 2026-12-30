"""Gli attrezzi del telefono sul PC: Clean Studio, Statua, colori dalle foto, pezzo meccanico, somiglianza.

I calcoli li fa il codice dell'app (pc/rifinitura.jar, comando Officina, sorgente in rifinitura/Officina.kt): qui si leggono e si scrivono i
file 3D, si toglie lo sfondo alle foto e si tengono i «banchi», cioè i modelli aperti nella pagina Clean Studio.
"""
import gc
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

import libreria
import occhi
import stampa
import strumenti

ROOT = Path(__file__).resolve().parent
JAR = ROOT / "pc" / "rifinitura.jar"
FORMATI = (".stl", ".glb", ".gltf", ".obj", ".ply", ".3mf", ".off")      # e «.bin», il formato dell'app (Componi, Libreria)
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


def trasporta(g, m: trimesh.Trimesh):
    """Il colore di [g] (una mesh, oppure punti già pronti: posizioni, normali, colori) su ogni vertice di [m]. Con la texture si legge DENTRO i triangoli: sui vertici, che stanno sui tagli della pelle, si pescava
    il pezzo accanto e uscivano macchie. Fra i punti vicini vince chi guarda dalla stessa parte (dentro e fuori di una parete sottile)."""
    from scipy.spatial import cKDTree
    if isinstance(g, tuple):
        return _vicini(*g, m)
    try:
        im = getattr(g.visual.material, "baseColorTexture", None) or getattr(g.visual.material, "image", None) if g.visual.kind == "texture" else None
    except Exception:
        im = None
    if im is None:
        c = colori(g)
        return None if c is None else c[cKDTree(np.asarray(g.vertices)).query(m.vertices, workers=-1)[1]]
    px = np.asarray(im.convert("RGB"), np.float32) / 255
    h, w = px.shape[:2]
    pesi = np.array([[1, 1, 1], [3, 1, 1], [1, 3, 1], [1, 1, 3]], np.float64)
    pesi /= pesi.sum(1, keepdims=True)
    t, tu = np.asarray(g.vertices)[g.faces], np.asarray(g.visual.uv)[g.faces]
    P = np.einsum("qk,fkx->fqx", pesi, t).reshape(-1, 3)
    U = np.einsum("qk,fkx->fqx", pesi, tu).reshape(-1, 2)
    C = px[np.clip(((1 - U[:, 1] % 1) * h).astype(int), 0, h - 1), np.clip((U[:, 0] % 1 * w).astype(int), 0, w - 1)]
    if np.ptp(C) <= .02:
        return None
    N = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    return _vicini(P, np.repeat(N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-20), len(pesi), 0), C, m)


def _vicini(P, N, C, m: trimesh.Trimesh):
    from scipy.spatial import cKDTree
    dist, k = cKDTree(P).query(m.vertices, k=8, workers=-1)
    verso = np.einsum("vkx,vx->vk", N[k], np.asarray(m.vertex_normals))
    passo = float(np.ptp(np.asarray(m.vertices), axis=0).max()) / 200
    peso = np.exp(-dist / passo * 2) * np.clip(verso + .1, 1e-4, None)
    return (np.einsum("vk,vkx->vx", peso, C[k]) / peso.sum(1, keepdims=True)).astype(np.float32)


def unisci(v, t, c):
    """Fonde davvero in un pezzo solo le parti che si toccano (Componi: il corpo e il cappello). None se una parte è troppo aperta per farlo."""
    import manifold3d as M
    from scipy.spatial import cKDTree
    from teste import solido
    m = trimesh.Trimesh(v, t, process=False)
    m.merge_vertices(merge_tex=True, merge_norm=True)
    di = trimesh.graph.connected_component_labels(m.face_adjacency, node_count=len(m.faces))
    parti = [np.flatnonzero(di == k) for k in np.unique(di)]
    if len(parti) > 400:
        return None
    lato = np.ptp(m.vertices, axis=0).max()
    solidi = []
    for q in parti:
        idx, f = np.unique(m.faces[q], return_inverse=True)
        s = solido(np.asarray(m.vertices)[idx], f.reshape(-1, 3))
        if s is not None and not s.is_empty():
            solidi.append(s)
        elif np.ptp(np.asarray(m.vertices)[idx], axis=0).max() > .02 * lato:      # le briciole aperte si lasciano, un pezzo vero no
            return None
    u = M.Manifold.batch_boolean(solidi, M.OpType.Add)
    if u.is_empty() or u.status() != M.Error.NoError:
        return None
    me = u.to_mesh()
    v2, t2 = np.asarray(me.vert_properties, np.float64)[:, :3], np.asarray(me.tri_verts, np.int64)
    return v2, t2, None if c is None else np.asarray(c)[cKDTree(v).query(v2, workers=-1)[1]]


def su_z(v):
    """Y in alto (glTF) → Z in alto (stampa), davanti = −Y."""
    return np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)


def su_y(v):
    return np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1)


# ------------------------------------------------------------------ il jar
def testa():
    """La testa deformabile dell'app (busto e mini figura): sul PC sta in pc/, nel repo è fra i file dell'app."""
    for p in (ROOT / "pc" / "testa.bin", ROOT.parent / "app" / "src" / "main" / "assets" / "testa" / "testa.bin"):
        if p.exists():
            return p
    raise RuntimeError("manca pc/testa.bin")


def manca(cfg):
    if not JAR.exists():
        return "manca pc/rifinitura.jar"
    if not strumenti.java(cfg, lambda t: None):
        return "manca Java"
    return None


def occupata() -> bool:
    return _uno.locked()


def esegui(cfg, d: Path, cosa: str, dillo=lambda t, p: None, visi=None, capelli=None, **opz) -> dict:
    """Un comando dell'Officina nella cartella [d]. [dillo](testo, frazione) = avanzamento; [visi](immagine) = i visi che ci sono, 478 punti (x, y, z) in pixel: MediaPipe sta di qui, e chi
    calcola di là può chiederglieli mentre lavora. [capelli](immagine) = allo stesso modo, quanto ogni pixel è capelli (0-1)."""
    if (why := manca(cfg)):
        raise RuntimeError(why)
    cmd = [strumenti.java(cfg, lambda t: dillo(t, 0)), "-Xmx3g" if cosa in ("colora", "confronta", "diagnosi") else "-Xmx4500m", "-XX:+UseSerialGC", "-Xss16m", "-cp", str(JAR), "Officina", str(d), cosa,
           *(f"{k}={v}" for k, v in opz.items() if v is not None)]
    with _uno, open(d / f"{cosa}.log", "w", encoding="utf-8") as log:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE if visi else None, stdout=subprocess.PIPE, stderr=log, text=True, encoding="utf-8", errors="replace", creationflags=NIENTE)
        ris = None
        try:
            for r in p.stdout:
                if r.startswith("@PROG "):
                    _, q, t = r.strip().split(" ", 2)
                    dillo(t, float(q))
                elif r.startswith("@VISI") and visi:
                    q = visi(leggi_argb(d / "visi.argb"))
                    (d / "visi.f32").write_bytes(np.asarray(q, "<f4").tobytes())
                    p.stdin.write(f"{len(q)}\n")
                    p.stdin.flush()
                elif r.startswith("@CAPELLI") and visi:
                    q = np.zeros(0) if capelli is None else np.asarray(capelli(leggi_argb(d / "visi.argb")))
                    (d / "capelli.f32").write_bytes(q.astype("<f4").tobytes())
                    p.stdin.write(f"{q.size}\n")
                    p.stdin.flush()
                elif r.startswith("@RIS "):
                    ris = json.loads(r[5:])
        except BaseException:       # lavoro fermato: Java non deve restare a calcolare per nessuno
            p.kill()
            raise
        finally:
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


def senza_buchi_di_fondo(im: Image.Image) -> Image.Image:
    """Soggetto su tinta unita (un disegno, un avatar): lo scontorno spesso lascia dentro i pezzetti di sfondo chiusi fra i capelli e le spalle,
    e il bianco finiva sul modello. Si riconoscono perché sono lo stesso identico colore del bordo della foto."""
    from scipy import ndimage
    a = np.asarray(im.convert("RGBA"))
    rgb, al = a[..., :3].astype(np.int16), a[..., 3]
    bordo = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    tinta = np.median(bordo, axis=0)
    if (np.abs(bordo - tinta).max(1) <= 3).mean() < .98 or not (al > 127).any():
        return im
    lab, n = ndimage.label((np.abs(rgb - tinta).max(2) <= 4) & (al > 127))
    if not n:
        return im
    quanti, sogg = np.bincount(lab.ravel()), int((al > 127).sum())
    via = np.nonzero((quanti > 2e-4 * a.shape[0] * a.shape[1]) & (quanti < .02 * sogg))[0]
    via = np.isin(lab, via[via > 0])
    if not via.any():
        return im
    out = a.copy()
    out[..., 3] = np.where(ndimage.binary_dilation(via, iterations=3), 0, al)
    return Image.fromarray(out, "RGBA")


def sfrangia(im: Image.Image) -> Image.Image:
    """Lungo il contorno i pixel sono metà soggetto e metà sfondo: sul modello diventavano graffi chiari. Il colore dei bordi (e di quello che sta
    appena fuori) si riprende dal pixel interno più vicino."""
    from scipy import ndimage
    a = np.asarray(im.convert("RGBA")).copy()
    dentro = ndimage.binary_erosion(a[..., 3] > 250, iterations=max(2, round(max(a.shape[:2]) / 500)))
    if dentro.sum() < 500:
        return im
    fascia = ndimage.binary_dilation(a[..., 3] > 8, iterations=4) & ~dentro
    i = ndimage.distance_transform_edt(~dentro, return_distances=False, return_indices=True)
    a[fascia, :3] = a[i[0][fascia], i[1][fascia], :3]
    return Image.fromarray(a, "RGBA")


def pelle(argb: Image.Image) -> Image.Image:
    """L'atlante dei colori con gli spazi vuoti riempiti dai vicini: erano neri, e da lontano scurivano tutto il modello."""
    import cv2
    a = np.asarray(argb)
    pieno = a[..., 3] > 0
    rgb = a[..., :3].astype(np.float32) * pieno[..., None]
    out = a[..., :3].copy()
    for k in (3, 9, 33):
        n, d = cv2.blur(rgb, (k, k)), cv2.blur(pieno.astype(np.float32), (k, k))
        q = ~pieno & (d > 1e-4)
        out[q] = (n[q] / d[q][:, None]).round().clip(0, 255)
        pieno = pieno | q
        rgb = out.astype(np.float32) * pieno[..., None]
    if pieno.any():
        out[~pieno] = out[pieno][::97].mean(0)
    return Image.fromarray(out)


def senza_mip(glb: bytes) -> bytes:
    """Texture letta così com'è anche da lontano, come fa TRELLIS.2: con le copie rimpicciolite i triangoli vicini nell'atlante si mescolano."""
    n = struct.unpack_from("<I", glb, 12)[0]
    j = json.loads(glb[20:20 + n])
    j["samplers"] = [{"magFilter": 9729, "minFilter": 9729, "wrapS": 33071, "wrapT": 33071}]
    for t in j.get("textures", []):
        t["sampler"] = 0
    testo = json.dumps(j, separators=(",", ":")).encode()
    testo += b" " * (-len(testo) % 4)
    resto = glb[20 + n:]
    return struct.pack("<4sII", b"glTF", 2, 20 + len(testo) + len(resto)) + struct.pack("<I4s", len(testo), b"JSON") + testo + resto


# occhi e sopracciglia fra i 468 punti del viso
OCCHI = (33, 133, 159, 145, 160, 144, 158, 153, 362, 263, 386, 374, 387, 373, 385, 380, 70, 63, 105, 66, 107, 300, 293, 334, 296, 336)


def aggancia_visi(cfg, d: Path, v, f, foto: Path, viste, dillo) -> bool:
    """La sagoma mette la foto sul modello al centimetro; sui visi non basta: occhi e bocca cadevano accanto ai loro rilievi. Si trovano gli stessi
    punti del viso sulla foto e sul modello, e la foto si stira di quel poco che li fa coincidere. Riscrive foto_0.argb; senza visi non fa niente."""
    import cv2
    import teste
    if teste.manca():
        return False
    im = np.asarray(leggi_argb(d / "foto_0.argb"))
    with teste.Visi() as det:
        nella_foto = det.cerca(teste.su_bianco(im))
        if not nella_foto:
            return False
        dillo("Aggancio i visi", .1)
        r = esegui(cfg, d, "colora", viste=",".join(map(str, viste)), mappa=1)
        from scipy.spatial import cKDTree
        q = np.fromfile(d / "mappa.f32", "<f4").reshape(-1, 6)
        q = q[q[:, 5] > .02]
        if len(q) < 100:
            return False
        dove, w = cKDTree(q[:, :3]), teste.in_piedi(v, "z")
        sul_modello = []
        for g in {round(r["davanti"][0] + 90), round(-r["davanti"][0] - 90)}:
            for L in teste.guarda(w, f, det, g)[1]:
                L = L[:468] @ teste.gira(g)
                sul_modello.append(np.stack([L[:, 0], -L[:, 2], L[:, 1]], 1))     # come la mesh: Z in alto
    H, W = im.shape[:2]
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    DX, DY, fatti, occhi = np.zeros_like(X), np.zeros_like(Y), 0, []
    for p in nella_foto:
        a, lar = p[:468, :2], teste.largo(p)
        meglio = None
        for L in sul_modello:
            k = np.isfinite(L).all(1)
            if k.sum() < 200:
                continue
            dist, i = dove.query(L[k])
            b = np.full((468, 2), np.nan)
            b[k] = np.where((dist < .03)[:, None], q[i, 3:5], np.nan)
            e = float(np.nanmean(np.linalg.norm(b - a, axis=1))) / lar
            if e < .3 and (meglio is None or e < meglio[0]):
                meglio = (e, b)
        if meglio is None:
            continue
        b = meglio[1]
        k = np.isfinite(b).all(1)
        dd = a[k] - b[k]
        k2 = np.linalg.norm(dd - np.median(dd, axis=0), axis=1) < .12 * lar       # via i punti finiti altrove
        pb, dd = b[k][k2], dd[k2]
        if len(pb) < 150:
            continue
        x0, x1 = [int(np.clip(t, 0, W)) for t in (pb[:, 0].min() - .6 * lar, pb[:, 0].max() + .6 * lar)]
        y0, y1 = [int(np.clip(t, 0, H)) for t in (pb[:, 1].min() - .6 * lar, pb[:, 1].max() + .6 * lar)]
        passo = max(1, int(lar / 60))
        gx, gy = np.meshgrid(np.arange(x0, x1, passo), np.arange(y0, y1, passo))
        d2 = (gx[..., None] - pb[:, 0]) ** 2 + (gy[..., None] - pb[:, 1]) ** 2
        peso = np.exp(-d2 / (2 * (.05 * lar) ** 2))
        largo2 = np.exp(-d2 / (2 * (.16 * lar) ** 2))      # lontano dai punti: la media larga, che si spegne ai bordi
        s1, s2 = peso.sum(-1), largo2.sum(-1)
        campo = (peso @ dd + .02 * (largo2 @ dd)) / (s1 + .02 * s2 + .05)[..., None]
        campo = cv2.resize(campo.astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)
        DX[y0:y1, x0:x1] += campo[..., 0]
        DY[y0:y1, x0:x1] += campo[..., 1]
        fatti += 1
        occhi += [(*b[i], .07 * lar) for i in OCCHI if np.isfinite(b[i]).all()]
    if not fatti:
        return False
    scrivi_argb(d / "foto_0.argb", Image.fromarray(cv2.remap(im, X + DX, Y + DY, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), "RGBA"))
    np.asarray(occhi, "<f4").tofile(d / "occhi.f32")      # accanto a una ciocca o agli occhiali la foto non varrebbe: qui è già agganciata al viso, e vale
    return True


# ------------------------------------------------------------------ colori dalle foto
def foto_sui_vertici(cfg, d: Path, v, f, foto: Path, dillo=lambda t, p: None):
    """Dove cade ogni vertice nella foto del soggetto (già scontornata): (foto su bianco, x, y, quanto si vede). None se non combacia."""
    import teste
    from scipy.spatial import cKDTree
    d.mkdir(parents=True, exist_ok=True)
    v = np.asarray(v, np.float64)
    z = (v - (v.min(0) + v.max(0)) / 2) / (np.ptp(v, axis=0).max() / 2)
    scrivi_bin(d / "prima.bin", z, f)
    im = Image.open(foto).convert("RGBA")
    im.thumbnail((1024, 1024), Image.LANCZOS)
    scrivi_argb(d / "foto_0.argb", im)
    try:
        esegui(cfg, d, "colora", dillo, viste="0", mappa=1)
    except RuntimeError:
        return None
    q = np.fromfile(d / "mappa.f32", "<f4").reshape(-1, 6)
    dist, i = cKDTree(q[:, :3]).query(z, workers=-1)
    shutil.rmtree(d, ignore_errors=True)
    return teste.su_bianco(np.asarray(im)), q[i, 3], q[i, 4], np.where(dist < .02, q[i, 5], 0)


def colora(cfg, d: Path, grezzo: Path, su: str, foto: list, viste: list, esce: Path, gia=None, dillo=lambda t, p: None, ombre=False) -> dict:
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
        g = trimesh.load(str(gia), file_type="glb", force="mesh", process=False)      # si chiama .glb.pronto
        col = trasporta(g, m)
    scrivi_bin(d / "prima.bin", (z - c) / r, m.faces, col)
    for k, f in enumerate(foto):
        scrivi_argb(d / f"foto_{k}.argb", sfrangia(senza_buchi_di_fondo(Image.open(f))))
    visi = False
    (d / "occhi.f32").unlink(missing_ok=True)
    try:
        visi = aggancia_visi(cfg, d, (z - c) / r, np.asarray(m.faces), foto[0], viste, dillo)
    except Exception as e:      # è un di più: senza, i colori vengono come prima
        print(f"aggancio dei visi: {e}", flush=True)
    ris = esegui(cfg, d, "colora", dillo, viste=",".join(map(str, viste)), ombre=int(ombre), lato=4096)
    v2, f2, _ = leggi_bin(d / "leggera.bin")
    # ogni triangolo legge un soffio (0,7 pixel) dentro i suoi bordi: a cavallo si mescolava col vicino nell'atlante, e uscivano puntini scuri
    t = np.fromfile(d / "uv.f32", "<f4").reshape(-1, 3, 2)
    lati = np.linalg.norm(t - np.roll(t, -1, axis=1), axis=2)
    p, q = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    area = np.abs(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0])
    raggio = area / np.maximum(lati.sum(1), 1e-9)
    uv = (t + (t.mean(1, keepdims=True) - t) * np.minimum(.6, .7 / 4096 / np.maximum(raggio, 1e-9))[:, None, None]).reshape(-1, 2)
    normali = trimesh.Trimesh(v2, f2, process=False).vertex_normals[f2].reshape(-1, 3)
    z2 = v2[f2].reshape(-1, 3) * r + c
    if str(su).lower() == "y":
        z2, normali = su_y(z2), su_y(normali)
    jpg = d / "pelle.jpg"
    pelle(leggi_argb(d / "pelle.argb")).save(jpg, quality=94, subsampling=0)
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.open(jpg), metallicFactor=0.0, roughnessFactor=0.85)
    t = trimesh.Trimesh(z2, np.arange(len(z2)).reshape(-1, 3), vertex_normals=normali, process=False,
                        visual=trimesh.visual.TextureVisuals(uv=np.stack([uv[:, 0], 1 - uv[:, 1]], 1), material=mat))
    esce.write_bytes(senza_mip(t.export(file_type="glb", include_normals=True)))
    for n in ("prima.bin", "leggera.bin", "uv.f32", "pelle.argb", "mappa.f32", "occhi.f32", *(f"foto_{k}.argb" for k in range(len(foto)))):
        (d / n).unlink(missing_ok=True)
    ris["visi"] = visi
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
        usati = np.unique(f)      # i punti che nessun triangolo usa hanno un colore a caso, e stanno negli stessi posti di quelli buoni
        c = c[usati][cKDTree(v[usati]).query(s.vertices, workers=-1)[1]]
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

    def nuovo(self, nome, dati: bytes = None, da=None, scala_mm=None, foto=None, grezzo=False, fondi=False, pelle_da=None):
        """[pelle_da] = lo stesso modello a colori ma con meno triangoli: la forma resta quella piena, da lì arrivano solo i colori.
        [dati] = file caricato, oppure [da] = percorso di un modello già qui (un lavoro). [scala_mm] = lato lungo voluto."""
        bid = uuid.uuid4().hex[:12]
        d = self.dove / bid
        d.mkdir()
        est = Path(nome).suffix.lower()
        try:
            if est not in FORMATI and est != ".bin":
                raise RuntimeError(f"Formato {est or '?'} non supportato: {', '.join(x[1:].upper() for x in FORMATI)}")
            src = d / ("origine" + est)
            src.write_bytes(dati) if dati is not None else shutil.copyfile(da, src)
            tinte, note, a_strati, con_bocca, con_naso, con_orecchie, con_peli = None, [], False, False, False, False, False
            if est == ".bin":
                v, t, tinte = libreria.leggi(src.read_bytes())
                if fondi:
                    fuso = None
                    try:
                        fuso = unisci(v, t, tinte)
                    except Exception as e:
                        print(f"unione delle parti: {e}", flush=True)
                    if fuso:
                        v, t, tinte = fuso
                    else:
                        note.append("Una delle parti è aperta: restano separate, e il programma di stampa le salda da solo. Non togliere i pezzetti staccati.")
                m = trimesh.Trimesh(v, t, process=False)
            elif est == ".glb" and occhi.gia_fatti(src.read_bytes()):
                a_strati, con_bocca, con_naso, con_orecchie, con_peli = occhi.che_cosa(src.read_bytes())
                # in una superficie sola cornea e ciglia coprirebbero l'iride: si lavora sul modello com'era, e gli occhi tornano sul risultato
                M = occhi.Modello(occhi.Glb(src.read_bytes()), a_strati=False)
                usati, f = np.unique(M.f, return_inverse=True)
                m, tinte = trimesh.Trimesh(M.v[usati], f.reshape(-1, 3), process=False), M.colori_vertici()[usati]
            else:
                m = trimesh.load(src, force="mesh", process=False)
            if not len(getattr(m, "faces", [])):
                raise RuntimeError("Il file non contiene una superficie")
            v = np.asarray(m.vertices, np.float64)
            if est in (".glb", ".gltf"):
                v = su_z(v)
            lato = float(np.ptp(v, axis=0).max())
            if scala_mm is None and lato < 5:      # i GLB dei motori IA sono in metri o in unità a caso: 100 mm come fanno i nostri motori
                scala_mm = 100.0
                note.append("Il file non dice la misura: portato a 100 mm di lato lungo.")
            if scala_mm:
                v = v * (scala_mm / lato)
            v = v - [*((v.min(0) + v.max(0)) / 2)[:2], v[:, 2].min()]
            if pelle_da is not None:
                try:
                    a_strati, con_bocca, con_naso, con_orecchie, con_peli = occhi.che_cosa(Path(pelle_da).read_bytes())
                    M = occhi.Modello(occhi.Glb(Path(pelle_da).read_bytes()), a_strati=False)
                    P, N, C = M.punti()
                    m = trimesh.Trimesh(v, m.faces, process=False)
                    m.merge_vertices()
                    v, w = np.asarray(m.vertices), su_z(M.v)
                    a, b = np.ptp(v, axis=0), np.ptp(w, axis=0)
                    k = float(a.max() / b.max())
                    if np.abs(b * k - a).max() < .03 * a.max():
                        tinte = trasporta(((su_z(P) - (w.min(0) + w.max(0)) / 2) * k + (v.min(0) + v.max(0)) / 2, su_z(N), C), m)
                except Exception as e:
                    print(f"colori del lavoro: {e}", flush=True)
            scrivi_bin(d / "prima.bin", v, m.faces, colori(m) if tinte is None else tinte)
            b = {"id": bid, "nome": Path(nome).stem, "stato": "pronto", "passo": "", "avanti": 0, "errore": None, "note_apertura": note,
                 "misure": [round(float(x), 1) for x in np.ptp(v, axis=0)], "fatto": None, "confronto": None, "foto": None, "grezzo": grezzo, "separati": bool(fondi and note), "occhi": a_strati, "bocca": con_bocca, "naso": con_naso, "orecchie": con_orecchie, "peli": con_peli}
            b["diagnosi"] = esegui(self.cfg, d, "diagnosi")
            b["sciolti"] = b["diagnosi"].get("doppi", 0)
            if b["sciolti"] and sana(d / "prima.bin"):
                b["diagnosi"] = esegui(self.cfg, d, "diagnosi")
            if foto:
                shutil.copyfile(foto, d / "foto.png")
                b["foto"] = "foto.png"
        except Exception:
            shutil.rmtree(d, ignore_errors=True)
            raise
        self.vivi[bid] = b
        self.salva(b)
        del m, v
        gc.collect()        # le mesh grosse tornano subito libere: servono ai motori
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
            gc.collect()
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
            self.consegna(d, r, v, t, c, [(b["nome"], v, t, None)])
            if c is not None and self.occhi_veri(b, d, dillo):
                ci = occhi.che_cosa((d / "dopo.glb").read_bytes())      # si dice quello che c'è davvero, non quello che si è chiesto
                r["note"].append("Nel GLB sono tornati " + " e ".join(x for x, si in zip(("gli occhi a strati (iride, cornea, ciglia, sopracciglia)", "la bocca vera", "il naso vero", "le orecchie vere", "capelli e barba a ciocche"), ci) if si) +
                                 ". STL e 3MF hanno la forma sola.")
            b.update(fatto=dict(r, cosa=cosa), confronto=None)
        return self.fai(b, cosa, f)

    def occhi_veri(self, b, d, dillo) -> bool:
        """Rimette gli occhi a strati, la bocca e il naso veri nel GLB del risultato, se il modello li aveva. La pulizia lavora su una superficie sola e non li può portare con sé."""
        import teste
        strati, bocca, naso, orecchi, peli = (bool(b.get(k)) and self.cfg.get(c, True) for k, c in (("occhi", "occhi_a_strati"), ("bocca", "bocca_vera"), ("naso", "naso_vero"), ("orecchie", "orecchie_vere"), ("peli", "peli_veri")))
        if not (strati or bocca or naso or orecchi or peli) or teste.manca():
            return False
        try:
            fatto, note, _ = occhi.rifai(d / "dopo.glb", d / "occhi.parte", d / b["foto"] if b.get("foto") else None, lambda x, p: dillo(x, .96 + .03 * p), strati=strati, con_bocca=bocca, con_naso=naso, con_forma=False, con_orecchie=orecchi, con_peli=peli)      # la fisionomia sta già nei vertici
            if note:
                (d / "occhi.parte").replace(d / "dopo.glb")
            (d / "occhi.parte").unlink(missing_ok=True)
            return bool(note)
        except Exception as e:      # è un di più: il risultato della pulizia c'è già
            print(f"occhi sul risultato: {e}", flush=True)
            (d / "occhi.parte").unlink(missing_ok=True)
            return False

    @staticmethod
    def consegna(d, r, v, t, c, pezzi):
        """I file da scaricare. Il 3MF si scrive quando lo si chiede, col profilo scelto lì: qui restano i pezzi."""
        r["misure"] = [round(float(x), 1) for x in np.ptp(v, axis=0)]
        trimesh.Trimesh(v, t, process=False).export(d / "dopo.stl")
        y = trimesh.Trimesh(su_y(v), t, process=False, vertex_colors=None if c is None else (np.c_[c, np.ones(len(c))] * 255).round().clip(0, 255).astype(np.uint8))
        occhi.scrivi_colorato(d / "dopo.glb", su_y(v), t, c)
        y.export(d / "dopo.obj")
        for x in d.glob("dopo*.3mf"):
            x.unlink()
        np.savez(d / "pezzi.npz", nomi=np.array([p[0] for p in pezzi]), **{f"{k}{i}": x for i, p in enumerate(pezzi) for k, x in (
            ("v", np.asarray(p[1], np.float32)), ("t", np.asarray(p[2], np.int32)), ("d", np.zeros(0, bool) if p[3] is None else np.asarray(p[3], bool)))})

    def tremf(self, b, profilo="standard"):
        d = self.dove / b["id"]
        if profilo not in ("standard", *stampa.PROFILI):
            raise RuntimeError("Profilo sconosciuto")
        p = d / f"dopo_{profilo}.3mf"
        if not p.exists():
            z = np.load(d / "pezzi.npz")
            t = p.with_suffix(".parte")
            stampa.scrivi_3mf(t, [(str(n), z[f"v{i}"], z[f"t{i}"], z[f"d{i}"] if len(z[f"d{i}"]) else None) for i, n in enumerate(z["nomi"])], profilo)
            t.replace(p)
        return p

    def ripara(self, d, v, f):
        """Chiude i buchi e separa le pareti che si toccano, senza rifare la superficie: serve a tagliare i modelli aperti."""
        q = d / "ripara"
        q.mkdir(exist_ok=True)
        scrivi_bin(q / "prima.bin", v, f)
        esegui(self.cfg, q, "pulisci", rifai=0, buchi=2, superficie=0, pezzetti=1)
        sana(q / "dopo.bin")
        v2, f2, _ = leggi_bin(q / "dopo.bin")
        shutil.rmtree(q, ignore_errors=True)
        return v2.astype(np.float64), f2

    def stampa(self, b, che, altezza=.5, basamento=True, quanto=1.7, capelli=False):
        """Teste staccate col perno, taglio a un'altezza, busto, mini figura, o il modello com'è; con i capelli nel secondo filamento se si vuole."""
        d = self.dove / b["id"]

        def f(dillo):
            import teste
            from scipy.spatial import cKDTree
            v, t, c = leggi_bin(d / "prima.bin")
            v = v.astype(np.float64)
            if che != "intero" or capelli:
                if (perche := teste.manca()):
                    raise RuntimeError(f"Non posso: {perche}")
            giro = lambda x, p: dillo(x, p * .7)
            tagli = {"teste": lambda: stampa.stacca_teste(v, t, c, giro, rip), "altezza": lambda: stampa.taglia_a(v, t, altezza, giro, rip),
                     "busto": lambda: stampa.busto(v, t, c, basamento, giro, rip), "mini": lambda: stampa.mini(v, t, c, quanto, giro, rip),
                     "intero": lambda: ([("modello", v, t, v)], [])}
            rip = lambda a, q: self.ripara(d, a, q)
            if che not in tagli:
                raise RuntimeError("Lavorazione sconosciuta")
            pezzi, note = tagli[che]()
            dove = cKDTree(v)
            lontani, vicini = zip(*(dove.query(p[3], workers=-1) for p in pezzi))
            chiome = None
            if capelli:
                dillo("Cerco i capelli", .72)
                vista = None
                if b.get("foto"):
                    vista = foto_sui_vertici(self.cfg, d / "vista", v, t, senza_sfondo(self.motori, [d / b["foto"]], lambda *_: None)[0])
                chiome = stampa.capelli(v, t, c, vista, ROOT / "pc" / "capelli.tflite", lambda x, p: dillo(x, .74 + .16 * p))
                note.append("Capelli: non li riconosco, il 3MF resta di un colore solo." + ("" if vista else " Serve la foto del soggetto: sceglila qui sotto in «Confronto con la foto», poi riprova.") if chiome is None else
                            f"Capelli: {chiome.mean() * 100:.0f}% della superficie, dipinti per il filamento 2 nel 3MF. Nel programma di stampa dai al filamento 2 il colore dei capelli.")
            dillo("Salvo i file", .93)
            due = [None] * len(pezzi)
            if chiome is not None:
                lab = np.zeros(len(v), bool)
                lab[t[chiome].ravel()] = True
                due = [lab[q][p[2]].sum(1) >= 2 for p, q in zip(pezzi, vicini)]
            base = np.cumsum([0] + [len(p[1]) for p in pezzi])
            V, T = np.concatenate([p[1] for p in pezzi]), np.concatenate([p[2] + k for p, k in zip(pezzi, base)])
            C = None if c is None else np.concatenate([np.where((q > .015 * np.ptp(v, axis=0).max())[:, None], .62, c[k]) for q, k in zip(lontani, vicini)])      # perni e basamento: grigi
            scrivi_bin(d / "dopo.bin", V, T, C)
            (d / "filamenti.bin").unlink(missing_ok=True)
            if chiome is not None:      # come esce dalla stampante, per vederlo: un vertice per angolo, il bordo resta netto
                D = np.concatenate(due)
                scrivi_bin(d / "filamenti.bin", V[T].reshape(-1, 3), np.arange(len(T) * 3).reshape(-1, 3), np.repeat(np.where(D[:, None], [[.23, .16, .12]], [[.86, .84, .8]]), 3, 0))
            r = esegui(self.cfg, d, "diagnosi", file="dopo.bin")
            if not r["chiusa"] and sana(d / "dopo.bin"):
                r = esegui(self.cfg, d, "diagnosi", file="dopo.bin")
            v2, t2, c2 = leggi_bin(d / "dopo.bin")
            if len(pezzi) > 1:
                note.append(f"Nel 3MF i {len(pezzi)} pezzi sono oggetti separati, già appoggiati sul piatto.")
            r.update(note=note, cambio=[], filamenti=chiome is not None, pezzi=[p[0] for p in pezzi])
            self.consegna(d, r, v2, t2, c2, [(p[0], p[1], p[2], q) for p, q in zip(pezzi, due)])
            b.update(fatto=dict(r, cosa="stampa", che=che), confronto=None)
        return self.fai(b, "stampa", f)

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


def installa(app, cfg, motori, dove: Path, lavoro, lib=None):
    """Gli indirizzi per la pagina. [lavoro](jid) → (percorso del modello, mm del lato lungo, nome, foto senza sfondo o None, forma grezza sì/no,
    lo stesso a colori o None)."""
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
    async def apri(modello: UploadFile = File(None), da: str = Form(""), mm: str = Form(""), voce: str = Form(""), fondi: str = Form("")):
        lato = float(mm) if mm.strip() else None
        if da:
            p, scala, nome, foto, grezzo, pelle_da = await prova(lavoro, da)
            return await prova(banchi.nuovo, nome + p.suffix, None, p, lato or scala, foto, grezzo, False, pelle_da)
        if voce.isdigit() and lib is not None:      # un modello della Libreria
            p = await prova(lib.modello, int(voce))
            return await prova(banchi.nuovo, lib.voce(int(voce))["nome"][:80].replace("/", "-").replace(".", " ") + ".bin", None, p, lato)
        if modello is None:
            raise HTTPException(400, "Scegli un file 3D")
        return await prova(banchi.nuovo, modello.filename or "modello.stl", await modello.read(), None, lato, None, False, fondi == "si")

    @app.get("/api/officina/{bid}")
    def stato(bid: str):
        b = prendi(bid)
        return dict(b, secondi=int(time.time() - b["da"]) if b["stato"] == "lavora" else None)

    @app.post("/api/officina/{bid}/{cosa}")
    async def fai(bid: str, cosa: str, rifai: str = Form("0"), res: int = Form(256), superficie: int = Form(0), buchi: int = Form(1), triangoli: int = Form(0),
                  che: str = Form("intero"), altezza: float = Form(.5), basamento: str = Form("1"), quanto: float = Form(1.7), capelli: str = Form("0"),
                  pezzetti: str = Form("1"), definizione: int = Form(1), pulizia: int = Form(1), fine: str = Form("1"), posa: str = Form(""), foto: UploadFile = File(None)):
        b = prendi(bid)
        if cosa == "pulisci":
            return await prova(banchi.modifica, b, cosa, rifai=rifai, res=res, superficie=superficie, buchi=buchi, triangoli=triangoli, pezzetti=pezzetti)
        if cosa == "statua":
            return await prova(banchi.modifica, b, cosa, res=res, definizione=definizione, pulizia=pulizia, triangoli=triangoli, fine=fine)
        if cosa == "stampa":
            return await prova(banchi.stampa, b, che, min(.98, max(.02, altezza)), basamento == "1", min(2.4, max(1.1, quanto)), capelli == "1")
        if cosa == "usa":
            return await prova(banchi.usa, b)
        if cosa == "confronta":
            return await prova(banchi.confronta, b, await foto.read() if foto else None, foto.filename if foto else "", posa or None)
        raise HTTPException(404, "Comando sconosciuto")

    @app.get("/api/officina/{bid}/file/{nome}")
    def scarica(bid: str, nome: str, profilo: str = "standard"):
        b = prendi(bid)
        if nome == "dopo.3mf" and b.get("fatto") and (dove / bid / "pezzi.npz").exists():
            return FileResponse(banchi.tremf(b, profilo if profilo in stampa.PROFILI else "standard"))
        p = dove / bid / nome
        if p.parent != dove / bid or not p.is_file() or not (nome.startswith("cfr_") or nome.split(".")[0] in ("prima", "dopo", "differenze", "filamenti")):
            raise HTTPException(404, "File non trovato")
        return FileResponse(p)

    return banchi
