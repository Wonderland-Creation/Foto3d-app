"""Dalle forme grezze di TripoSG al modello finito, tutto sul PC: gli stessi passaggi dell'app, col codice dell'app.

rifinitura.jar (sorgente in server/rifinitura/, più mesh/ ed engine/ dell'app) fa gusci vuoti, superficie, allineamento con la foto, rilievo
dalle normali, controllo della nuca e voto. Qui c'è quello che gli serve: la foto preparata, i punti dei visi (visi.py), le normali della foto
(rete MoGe-2) e il campo del motore, che la scheda video calcola nei punti che il jar chiede.

Il server passa nell'ambiente: FOTO3D_JAVA, FOTO3D_NORMALI (la rete), FOTO3D_PY_SERVER (il Python con MediaPipe) e FOTO3D_VISI.
"""
import json
import os
import struct
import subprocess
import threading
from pathlib import Path

import numpy as np
from PIL import Image

QUI = Path(__file__).resolve().parent
JAR = QUI / "rifinitura.jar"
LATO, OCCUPA = 512, 0.85     # la foto preparata dell'app (Segmenter.prepare)
VISO_GRANDE = 0.30           # viso / soggetto: da qui in su è un ritratto (HeadGraft.MAX_FACE)
RETE = dict(ingresso="image", uscita="normal", h=966, w=728, extra={"num_tokens": 3600})   # moge2_vitb_normal.onnx


def manca():
    """Perché la rifinitura non si può fare, o None."""
    if not JAR.exists():
        return "manca rifinitura.jar"
    if not Path(os.environ.get("FOTO3D_JAVA") or "nessuno").exists():
        return "manca Java"
    return None


# ------------------------------------------------------------------ la foto
class Visi:
    """I punti dei visi, chiesti a visi.py col Python del server. Se non parte, nessun viso: il resto va avanti."""

    def __init__(self, cartella: Path):
        self.d, self.p = cartella, None
        py, task = os.environ.get("FOTO3D_PY_SERVER"), os.environ.get("FOTO3D_VISI")
        if py and task and Path(task).exists():
            self.p = subprocess.Popen([py, str(QUI / "visi.py"), task], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=(cartella / "visi.log").open("wb"), text=True, encoding="utf-8")

    def __call__(self, im: Image.Image, soglia=0.5):
        if not self.p:
            return []
        try:
            im.save(self.d / "viso.png")
            self.p.stdin.write(json.dumps([str(self.d / "viso.png"), round(float(soglia), 3)]) + "\n")
            self.p.stdin.flush()
            for riga in self.p.stdout:
                if riga.startswith("@VISI "):
                    return [np.array(f, np.float32).reshape(-1, 3) for f in json.loads(riga[6:])]
        except OSError:
            pass
        self.p = None
        return []

    def chiudi(self):
        if self.p:
            self.p.kill()


class Foto:
    """Quello che il jar deve sapere della foto. [rgba] = foto intera, sagoma nella trasparenza."""

    def __init__(self, rgba: Image.Image, d: Path):
        self.d = d
        a = np.asarray(rgba)
        self.rgb, al = a[..., :3].astype(np.float32) / 255, a[..., 3].astype(np.float32) / 255
        H, W = al.shape
        ys, xs = np.nonzero(al > 0.03)
        x0, y0, cw, ch = int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1
        lato = int(round(max(cw, ch) / OCCUPA))
        (d / "foto.txt").write_text(f"{LATO} {x0} {y0} {cw} {ch} {lato} {W} {H}")
        q = np.zeros((lato, lato), np.float32)
        ox, oy = (lato - cw) // 2, (lato - ch) // 2
        q[oy:oy + ch, ox:ox + cw] = al[y0:y0 + ch, x0:x0 + cw]
        m = Image.fromarray((q * 255).astype(np.uint8)).resize((LATO, LATO), Image.BILINEAR)
        (np.asarray(m).astype("<f4") / 255).tofile(d / "maschera.f32")
        b = 0.04 * max(cw, ch)
        self.zona = (x0 - b, y0 - b, x0 + cw + b, y0 + ch + b)
        self.riquadri = []
        self.visi = Visi(d)
        k = min(1.0, 1600 / max(W, H))
        visi = [f / k for f in self.visi(rgba.convert("RGB").resize((max(1, round(W * k)), max(1, round(H * k))), Image.LANCZOS))]
        grandi = []
        for f in visi:
            lo, hi = f[:, :2].min(0), f[:, :2].max(0)
            c, s = (lo + hi) / 2, float((hi - lo).max())
            if self.zona[0] <= c[0] <= self.zona[2] and self.zona[1] <= c[1] <= self.zona[3]:
                self.riquadri.append((c[0] - .8 * s, c[1] - .8 * s, c[0] + .8 * s, c[1] + .8 * s))
                if s >= VISO_GRANDE * max(cw, ch):
                    grandi.append(f)
        if len(grandi) == 1:     # ritratto: si controlla anche la nuca
            grandi[0].astype("<f4").tofile(d / "viso.f32")


# ------------------------------------------------------------------ le normali della foto (come NormalEngine.kt)
def _rete(ses, rgb, b):
    H, W = RETE["h"], RETE["w"]
    h, w = rgb.shape[:2]
    passo = max((b[2] - b[0]) / W, (b[3] - b[1]) / H)
    ox, oy = (b[0] + b[2]) / 2 - W * passo / 2, (b[1] + b[3]) / 2 - H * passo / 2
    rag = int(np.clip(int(passo / 2), 0, 3))
    som, con = np.zeros((H, W, 3), np.float32), np.zeros((H, W, 1), np.float32)
    jj, ii = np.mgrid[0:H, 0:W]
    for dy in range(-rag, rag + 1):
        for dx in range(-rag, rag + 1):
            X = np.trunc(ox + (ii + .5) * passo + dx * passo / (2 * rag + 1)).astype(int)
            Y = np.trunc(oy + (jj + .5) * passo + dy * passo / (2 * rag + 1)).astype(int)
            ok = (X >= 0) & (Y >= 0) & (X < w) & (Y < h)
            som[ok] += rgb[Y[ok], X[ok]]
            con[ok] += 1
    x = (som / np.maximum(con, 1)).transpose(2, 0, 1)[None].astype(np.float32)
    o = ses.run([RETE["uscita"]], {RETE["ingresso"]: x, **{k: np.array(v, np.int64) for k, v in RETE["extra"].items()}})[0]
    o = o[0].transpose(1, 2, 0) if o.shape[1] == 3 else o[0]
    l = np.linalg.norm(o, axis=-1, keepdims=True)
    n = np.where(l > 1e-6, o / np.maximum(l, 1e-6), np.nan).astype("<f4")
    return dict(x0=ox, y0=oy, passo=passo * W / n.shape[1], n=n)


def _incolla(m, v, b):
    """La mappa del solo viso, a piena risoluzione, sfumata dentro quella della figura."""
    from scipy.ndimage import map_coordinates
    h, w = m["n"].shape[:2]
    j, i = np.mgrid[0:h, 0:w]
    X, Y = m["x0"] + (i + .5) * m["passo"], m["y0"] + (j + .5) * m["passo"]
    r = np.hypot((X - (b[0] + b[2]) / 2) / ((b[2] - b[0]) / 2), (Y - (b[1] + b[3]) / 2) / ((b[3] - b[1]) / 2))
    t = np.clip((1 - r) / .3, 0, 1)
    g = (t * t * (3 - 2 * t))[..., None]
    fx, fy = (X - v["x0"]) / v["passo"] - .5, (Y - v["y0"]) / v["passo"] - .5
    vh, vw = v["n"].shape[:2]
    s = np.stack([map_coordinates(v["n"][..., c], [fy, fx], order=1, mode="nearest") for c in range(3)], -1)
    g = np.where(((fx >= 0) & (fy >= 0) & (fx <= vw - 1.001) & (fy <= vh - 1.001))[..., None], g, 0)
    n = m["n"] * (1 - g) + s * g
    m["n"] = (n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)).astype("<f4")


def normali(foto: Foto):
    """Scrive normali.f32. Gira sul processore mentre la scheda video fa le forme."""
    rete = os.environ.get("FOTO3D_NORMALI")
    if not (rete and Path(rete).exists()):
        return "rilievo dalla foto saltato: manca la rete delle normali"
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.enable_cpu_mem_arena = so.enable_mem_pattern = False
    ses = ort.InferenceSession(rete, so, providers=["CPUExecutionProvider"])
    m = _rete(ses, foto.rgb, foto.zona)
    for b in foto.riquadri:
        _incolla(m, _rete(ses, foto.rgb, b), b)
    h, w = m["n"].shape[:2]
    np.concatenate([np.array([m["x0"], m["y0"], m["passo"], w, h], "<f4"), m["n"].reshape(-1)]).astype("<f4").tofile(foto.d / "normali.f32")
    return None


class Sfondo(threading.Thread):
    """[f] in un filo a parte; aspetta() torna quello che torna lei, o il motivo per cui non è riuscita."""

    def __init__(self, f, *a):
        super().__init__(daemon=True)
        self.f, self.a, self.esito = f, a, None
        self.start()

    def run(self):
        try:
            self.esito = self.f(*self.a)
        except Exception as e:
            self.esito = f"rilievo dalla foto saltato ({e.__class__.__name__}: {str(e)[:150]})"

    def aspetta(self):
        self.join()
        return self.esito


# ------------------------------------------------------------------ il campo del motore
def griglia(campo, n, bordo):
    """n³ valori (positivo = dentro), indici [x, y, z] di TripoSG: griglia grossa, poi fitta dove passa la superficie o dove una parete
    sottile potrebbe essere sfuggita; il resto si interpola (lontano conta solo il segno)."""
    from scipy import ndimage
    k = next((k for k in (8, 4, 2) if (n - 1) % k == 0 and (n - 1) // k >= 64), 1)
    m = (n - 1) // k + 1
    asse = np.linspace(-bordo, bordo, m, dtype=np.float32)
    G = campo(np.stack(np.meshgrid(asse, asse, asse, indexing="ij"), -1).reshape(-1, 3)).reshape(m, m, m)
    if k == 1:
        return G
    ang = [G[i:m - 1 + i, j:m - 1 + j, l:m - 1 + l] for i in (0, 1) for j in (0, 1) for l in (0, 1)]
    alto, basso = np.maximum.reduce(ang), np.minimum.reduce(ang)
    vicino = np.minimum.reduce([np.abs(a) for a in ang]) < 1 + .75 * k / 2     # come TripoSgEngine.grid
    celle = ndimage.binary_dilation(((alto > 0) & (basso <= 0)) | vicino, np.ones((3, 3, 3), bool))
    F = ndimage.zoom(G, n / m, output=np.float32, order=1)     # lati di n nodi, gli estremi coincidono
    fitti = np.zeros((n, n, n), bool)
    for i in range(k + 1):
        for j in range(k + 1):
            for l in range(k + 1):
                fitti[i:i + (m - 1) * k:k, j:j + (m - 1) * k:k, l:l + (m - 1) * k:k] |= celle
    fine = np.linspace(-bordo, bordo, n, dtype=np.float32)
    F[fitti] = campo(fine[np.argwhere(fitti)])
    return F


def app(p):   # TripoSG (x, y, z) → app (z, x, y)
    return p[:, [2, 0, 1]]


def sg(p):
    return p[:, [1, 2, 0]]


# ------------------------------------------------------------------ il jar
def _leggi(f, n):
    b = f.read(n)
    if len(b) != n:
        raise RuntimeError("la rifinitura si è fermata")
    return b


def rifinisci(foto: Foto, campo, modo, n, bordo, triangoli, avanti, avviso):
    """Una forma: [campo](punti TripoSG) → valori, positivi dentro. Torna (vertici TripoSG, facce, voto, sagoma)."""
    d = foto.d
    F = griglia(campo, n, bordo)
    F.transpose(1, 0, 2).astype("<f4").tofile(d / "campo.f32")   # [y, x, z] di TripoSG = [Z, Y, X] dell'app
    del F
    log = d / f"rifinitura_{modo}.log"
    with log.open("wb") as err:
        p = subprocess.Popen([os.environ["FOTO3D_JAVA"], "-Xmx6g", "-Xss16m", "-cp", str(JAR), "RifinituraKt", str(d), modo, str(n), str(bordo), str(triangoli)],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err)
        try:
            while True:
                c = p.stdout.read(1)
                if c == b"Q":
                    k, = struct.unpack("<i", _leggi(p.stdout, 4))
                    P = np.frombuffer(_leggi(p.stdout, k * 12), "<f4").reshape(-1, 3)
                    p.stdin.write(campo(sg(P).copy()).astype("<f4").tobytes())
                    p.stdin.flush()
                elif c == b"V":
                    s, soglia = struct.unpack("<if", _leggi(p.stdout, 8))
                    im = Image.frombytes("RGB", (s, s), _leggi(p.stdout, s * s * 3))
                    v = foto.visi(im, soglia)
                    b = v[0].astype("<f4").tobytes() if v else b""
                    p.stdin.write(struct.pack("<i", len(b) // 4) + b)
                    p.stdin.flush()
                elif c == b"P":
                    f, k = struct.unpack("<fi", _leggi(p.stdout, 8))
                    avanti(f, _leggi(p.stdout, k).decode("utf-8", "replace"))
                elif c == b"A":
                    k, = struct.unpack("<i", _leggi(p.stdout, 4))
                    avviso(_leggi(p.stdout, k).decode("utf-8", "replace"))
                elif c == b"F":
                    voto, sagoma = struct.unpack("<ff", _leggi(p.stdout, 8))
                    break
                else:
                    p.wait()
                    righe = [r for r in log.read_text("utf-8", "replace").splitlines() if "Exception" in r or "Error" in r]
                    raise RuntimeError("rifinitura: " + (righe[0][:250] if righe else f"codice {p.returncode}"))
        finally:
            if p.poll() is None:
                p.stdin.close()
                try:
                    p.wait(20)
                except subprocess.TimeoutExpired:
                    p.kill()
    b = (d / "mesh.bin").read_bytes()
    nv, nt = np.frombuffer(b, "<i4", 2)
    v = sg(np.frombuffer(b, "<f4", nv * 3, 8).reshape(-1, 3))
    return v, np.frombuffer(b, "<i4", nt * 3, 8 + nv * 12).reshape(-1, 3), voto, sagoma


# ------------------------------------------------------------------ da guardare
def creta(v, f, gradi=0, S=480):
    """La forma in creta vista di fronte (o girata), per il confronto fra le forme provate."""
    a = np.radians(gradi)
    p = v @ np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]], np.float32)
    lo, hi = p.min(0), p.max(0)
    t = p[f]
    nr = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    ar = np.linalg.norm(nr, axis=1)
    g = np.random.default_rng(0)
    i = np.searchsorted(np.cumsum(ar) / max(ar.sum(), 1e-12), g.random(1_500_000)).clip(0, len(f) - 1)
    r1, r2 = np.sqrt(g.random(len(i)))[:, None], g.random(len(i))[:, None]
    P = (1 - r1) * t[i, 0] + r1 * (1 - r2) * t[i, 1] + r1 * r2 * t[i, 2]
    k = S * .94 / float((hi - lo)[:2].max())
    x = (S / 2 + (P[:, 0] - (lo[0] + hi[0]) / 2) * k).astype(int).clip(0, S - 1)
    y = (S / 2 - (P[:, 1] - (lo[1] + hi[1]) / 2) * k).astype(int).clip(0, S - 1)
    o = np.argsort(P[:, 2])
    im = np.full((S, S), 245, np.uint8)
    luce = np.array([-.35, .5, .8]) / 1.006
    im[y[o], x[o]] = 55 + 185 * np.clip(nr[i[o]] @ luce / np.maximum(ar[i[o]], 1e-20), 0, 1)
    from PIL import ImageFilter
    return Image.fromarray(im).filter(ImageFilter.MedianFilter(3))
