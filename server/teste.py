"""Teste a parte: nelle foto con il corpo o con più persone il viso è piccolo e il motore lo fa povero.
La testa si ritaglia dalla foto, lo stesso motore la genera da sola e torna sul corpo. Vale per qualunque motore: si lavora sulle mesh.

  1. MediaPipe trova i visi nella foto; la sagoma del soggetto (la manda l'app) si sovrappone a quella del modello visto da più lati:
     così si sa da che parte guarda il modello e dov'è ogni viso, senza sapere niente del motore. Senza sagoma si cercano gli
     stessi visi sul modello reso in creta;
  2. la testa ritagliata passa dal motore; sulla testa nuova si ritrovano gli stessi punti;
  3. si confrontano viso vecchio e viso nuovo con i punti 3D della foto: se quello nuovo torna chiaramente peggio, resta il vecchio;
  4. la testa nuova prende il posto della vecchia con un taglio e un'unione fra solidi: il resto del modello non si tocca.

Librerie in più: mediapipe (con opencv) e manifold3d; il modello dei punti del viso è «face_landmarker.task».
Se manca qualcosa il lavoro finisce come prima, con un avviso.
"""
from __future__ import annotations

import importlib
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
MODELLO = Path(os.environ.get("FOTO3D_VISI", ROOT / "face_landmarker.task"))
MANI = MODELLO.with_name("hand_landmarker.task")
URL_MANI = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
MIN_VISO, MAX_VISO = 0.04, 0.33   # viso / lato lungo del modello: più grande il motore lo vede già bene
MAX_TESTE = 4
MIN_SAGOMA = 0.72                 # sotto, la sagoma della foto e quella del modello non sono la stessa cosa
# il voto (478 punti) vede la forma larga, non il dettaglio: su una testa nota di TripoSG dava torto alla testa nuova (0,049 contro
# 0,038) quando la distanza dalla forma vera diceva il contrario (1,39% contro 1,60%). Perciò decide solo i casi chiari.
BUONO = 0.06                      # sotto, è un viso con la forma di quello della foto
MARGINE = 0.015                   # quanto può stare sopra quello vecchio
MAX_ERRORE = 0.09                 # oltre, quello generato non è il viso della foto
PIENA = 0.72                      # volume della testa / involucro convesso: sotto è una maschera vuota e si riempie
MAX_FUORI = 0.10                  # quanto la testa rimessa può uscire dalla sagoma, in larghezze di viso al quadrato
MAX_PERSO = 0.10                  # quanta figura può sparire (un sonaglio, la coda di un cappello), nella stessa misura
MAX_COPERTO = 0.06                # quanta parte del viso può finire dietro a qualcosa che prima non c'era
MIGLIORA = 0.92                   # fra BUONO e MAX_ERRORE deve essere più vicino di quello vecchio, in questa misura
OVALE = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150,
         136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]


def scarica(url, dove: Path):
    tmp = dove.with_suffix(".parte")
    with urllib.request.urlopen(url, timeout=60) as r:
        tmp.write_bytes(r.read())
    tmp.replace(dove)


def librerie():
    import cv2  # noqa: F401
    import manifold3d  # noqa: F401
    import mediapipe  # noqa: F401


def manca() -> str | None:
    """Perché non si può fare qui (None = tutto pronto). La prima volta installa le librerie e scarica il modello dei visi."""
    try:
        librerie()
    except Exception as e:
        if not (ROOT / ".teste_provate").exists():
            (ROOT / ".teste_provate").write_text("installazione tentata: cancella questo file per riprovare")
            print("Teste a parte: installo le librerie (una volta sola)…", flush=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(ROOT / "requirements-teste.txt")])
            importlib.invalidate_caches()
        try:
            librerie()
        except Exception:
            return f"mancano le librerie di requirements-teste.txt ({e})"
    if not MODELLO.exists():
        try:
            scarica(URL, MODELLO)
        except Exception as e:
            return f"non riesco a scaricare il modello dei punti del viso ({e})"
    return None


# ------------------------------------------------------------------ MediaPipe
class Visi:
    """478 punti per viso, in pixel (x, y) e nella stessa unità z (negativo = verso chi guarda)."""

    def __init__(self, quanti=6):
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision
        b = mpp.BaseOptions(model_asset_buffer=MODELLO.read_bytes())
        self.det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=b, num_faces=quanti))

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.det.close()

    def __call__(self, rgb):
        import mediapipe as mp
        h, w = rgb.shape[:2]
        r = self.det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))).face_landmarks
        return [np.array([[p.x * w, p.y * h, p.z * w] for p in f], np.float64) for f in r]

    def cerca(self, rgb, divisioni=(2, 3)):
        """Visi sulla foto intera e a riquadri, poi i punti rifatti sul ritaglio ingrandito."""
        import cv2
        H, W = rgb.shape[:2]
        riq = [(0, 0, W, H)]
        for d in divisioni:
            t = max(W, H) // d
            st = max(1, t // 2)
            riq += [(x, y, min(t, W - x), min(t, H - y)) for y in range(0, max(0, H - t) + 1, st)
                    for x in range(0, max(0, W - t) + 1, st)]
        trovati = []
        for x, y, w, h in riq:
            for p in self(rgb[y:y + h, x:x + w]):
                lo, hi = p[:, :2].min(0), p[:, :2].max(0)
                c, s = (lo + hi) / 2 + (x, y), float((hi - lo).max())
                if all(np.hypot(*(c - o[0])) > 0.5 * max(s, o[1]) for o in trovati):
                    trovati.append((c, s))
        out = []
        for c, s in trovati[:8]:
            lato = max(16.0, 1.9 * s)
            o = c - lato / 2
            z = cv2.warpAffine(rgb, np.float32([[512 / lato, 0, -o[0] * 512 / lato], [0, 512 / lato, -o[1] * 512 / lato]]), (512, 512),
                               flags=cv2.INTER_LINEAR if lato < 512 else cv2.INTER_AREA, borderValue=(255, 255, 255))
            f = self(z)
            if f:
                q = min(f, key=lambda p: np.hypot(*(p[:, :2].mean(0) - 256))) * lato / 512
                q[:, :2] += o
                out.append(q)
        return out


def mani_nella_foto(rgb):
    """21 punti per mano. Il modello è facoltativo: senza, le mani vicine al viso si trattano come il resto del corpo."""
    if not MANI.exists():
        try:
            scarica(URL_MANI, MANI)
        except Exception:
            return []
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    h, w = rgb.shape[:2]
    b = mpp.BaseOptions(model_asset_buffer=MANI.read_bytes())
    with vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(base_options=b, num_hands=6)) as det:
        r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))).hand_landmarks
    return [np.array([[p.x * w, p.y * h, p.z * w] for p in q], np.float64) for q in r]


def largo(p):
    """Lato lungo del viso."""
    return float((p[:468, :2].max(0) - p[:468, :2].min(0)).max())


# ------------------------------------------------------------------ il modello visto da un lato
def in_piedi(v, su):
    """Assi dell'immagine: x a destra, y in alto, z verso chi guarda."""
    return np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1) if str(su).lower() == "z" else np.asarray(v, np.float64)


def gira(gradi):
    a = np.radians(gradi)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def punti(v, f, n, seme=0):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    k = np.cross(b - a, c - a)
    ar = np.linalg.norm(k, axis=1)
    if ar.sum() <= 0:
        return np.zeros((0, 3)), np.zeros((0, 3))
    g = np.random.default_rng(seme)
    i = np.searchsorted(np.cumsum(ar) / ar.sum(), g.random(n)).clip(0, len(f) - 1)
    r1, r2 = np.sqrt(g.random(n)), g.random(n)
    return ((1 - r1)[:, None] * a[i] + (r1 * (1 - r2))[:, None] * b[i] + (r1 * r2)[:, None] * c[i],
            k[i] / np.maximum(ar[i], 1e-20)[:, None])


class Creta:
    """Il modello reso in creta con la luce dall'alto, e la profondità di ogni pixel."""

    def __init__(self, v, f, centro, lato, S=640, n=1_500_000):
        import cv2
        self.o, self.k, self.S = np.array([centro[0] - lato / 2, centro[1] + lato / 2]), S / lato, S
        m = 0.02 * lato
        x, y = v[:, 0], v[:, 1]
        dentro = (x > self.o[0] - m) & (x < self.o[0] + lato + m) & (y < self.o[1] + m) & (y > self.o[1] - lato - m)
        g = f[dentro[f].any(1)]
        P, N = punti(v, g, n) if len(g) else (np.zeros((0, 3)), np.zeros((0, 3)))
        a, b = ((P[:, 0] - self.o[0]) * self.k).astype(int), ((self.o[1] - P[:, 1]) * self.k).astype(int)
        q = (a >= 0) & (b >= 0) & (a < S) & (b < S)
        a, b, P, N = a[q], b[q], P[q], N[q]
        # Fra un punto e l'altro si vedeva il retro, e in TRELLIS.2 anche le pareti interne: il viso usciva a macchie e non si riconosceva.
        # Resta solo la superficie davanti: prima a quadretti larghi, poi i punti vicini a quella, girati verso chi guarda.
        if len(P):
            T = S // 4 + 1
            alto = np.full(T * T, -np.inf)
            casella = (b // 4) * T + a // 4
            np.maximum.at(alto, casella, P[:, 2])
            davanti = P[:, 2] > alto[casella] - .04 * lato
            verso = np.sign(np.median(N[davanti, 2])) or 1.  # una mesh con le facce rovesciate vale lo stesso
            q = davanti & (N[:, 2] * verso > 0)
            a, b, P, N = a[q], b[q], P[q], N[q] * verso
        s = np.argsort(P[:, 2])
        z = np.full((S, S), -np.inf)
        z[b[s], a[s]] = P[s, 2]
        lu = np.array([-.35, .5, .8]) / 1.006
        im = np.full((S, S), 40, np.uint8)
        im[b[s], a[s]] = (np.clip(N[s] @ lu, 0, 1) * 188 + 47).astype(np.uint8)
        # i buchi fra un punto e l'altro
        pieno = cv2.morphologyEx(np.isfinite(z).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
        zz = cv2.dilate(np.where(np.isfinite(z), z, -1e9).astype(np.float32), np.ones((3, 3), np.uint8))
        self.z = np.where(pieno & (zz > -1e8), zz, np.nan)
        buco = pieno & ~np.isfinite(z)
        im = cv2.medianBlur(np.where(buco, cv2.dilate(im, np.ones((3, 3), np.uint8)), im).astype(np.uint8), 5)
        self.rgb = (im[..., None] * np.array([1., .85, .77])).astype(np.uint8)

    def nel_modello(self, p):
        """Punti in pixel → punti sulla superficie (nan dove non c'è)."""
        i, j = np.floor(p[:, 0]).astype(int), np.floor(p[:, 1]).astype(int)
        ok = (i >= 0) & (j >= 0) & (i < self.S) & (j < self.S)
        z = np.full(len(p), np.nan)
        z[ok] = self.z[j[ok], i[ok]]
        return np.stack([self.o[0] + p[:, 0] / self.k, self.o[1] - p[:, 1] / self.k, z], 1)


def simile(a, b, giri=3):
    """Similitudine (scala, rotazione, spostamento) che porta a su b ai minimi quadrati, senza i punti peggiori."""
    k = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    d = a.shape[1]
    for _ in range(giri):
        A, B = a[k], b[k]
        ma, mb = A.mean(0), B.mean(0)
        U, S, Vt = np.linalg.svd((B - mb).T @ (A - ma) / len(A))
        D = np.eye(d)
        D[-1, -1] = np.sign(np.linalg.det(U @ Vt))
        R = U @ D @ Vt
        s = float((S * np.diag(D)).sum() / ((A - ma) ** 2).sum(1).mean())
        t = mb - s * R @ ma
        e = np.linalg.norm(s * a @ R.T + t - b, axis=1)
        k = np.isfinite(e) & (e <= np.nanquantile(e, 0.9))
    return s, R, t


def errore(foto, sopra):
    """Quanto i punti ritrovati sul modello ([sopra], 3D) sono lontani dalla forma del viso nella foto, in larghezze di viso."""
    b = np.stack([foto[:468, 0], -foto[:468, 1], -foto[:468, 2]], 1)
    a = sopra[:468]
    if np.isfinite(a).all(1).sum() < 300:
        return np.inf
    s, R, t = simile(a, b)
    e = np.linalg.norm(s * a @ R.T + t - b, axis=1)
    return float(np.nanmean(e)) / largo(foto)


def guarda(v, f, det, gradi, vicino=None):
    """I visi sul modello girato di [gradi]: lista di punti 3D. [vicino] = (centro, lato) se si sa già dove."""
    w = v @ gira(gradi).T
    if vicino is None:
        lo, hi = w.min(0), w.max(0)
        c = Creta(w, f, (lo[:2] + hi[:2]) / 2, float((hi - lo)[:2].max()) * 1.05, 900)
        visti = det.cerca(c.rgb)
        zone = [(c.nel_modello(p)[:468, :2], p) for p in visti]
        zone = [(((q.min(0) + q.max(0)) / 2), float((q.max(0) - q.min(0)).max()) * 1.9) for q, _ in zone]
    else:
        zone = [vicino]
    out = []
    for centro, lato in zone:
        c = Creta(w, f, centro, lato, 640)
        p = det(c.rgb)
        if p:
            out.append(c.nel_modello(min(p, key=lambda q: np.hypot(*(q[:, :2].mean(0) - 320)))))
    return w, out


def aggancia(foto, v, f, det, W, H):
    """Da che lato guarda il modello e quale viso del modello è quale viso della foto."""
    ext = float((v.max(0) - v.min(0)).max())

    def prova(g):
        w, visti = guarda(v, f, det, g)
        best = None
        for p in foto:
            a = np.stack([p[:468, 0], -p[:468, 1]], 1)
            for q in visti:
                s, R, t = simile(a, q[:468, :2])
                # il soggetto non può essere più grande della foto, e la foto è dritta
                if s * max(W, H) * 1.3 < ext or R[0, 0] < 0.8:
                    continue
                coppie, tot = [], 0.0
                for n, p2 in enumerate(foto):
                    a2 = s * np.stack([p2[:468, 0], -p2[:468, 1]], 1) @ R.T + t
                    e = [float(np.nanmean(np.linalg.norm(a2 - q2[:468, :2], axis=1))) / (s * largo(p2)) for q2 in visti]
                    m = int(np.argmin(e))
                    if e[m] < 0.35:
                        coppie.append((n, visti[m]))
                        tot += e[m]
                voto = (len(coppie), -tot / max(1, len(coppie)))
                if coppie and (best is None or voto > best[0]):
                    best = (voto, g, w, coppie, (s, R, t))
        return best
    giri = [b for b in map(prova, range(-180, 180, 30)) if b]
    if not giri:
        return None
    m = max(giri, key=lambda b: b[0])
    for d in (-15, 15):
        b = prova(m[1] + d)
        if b and b[0] > m[0]:
            m = b
    return m


def accetta(nuovo, vecchio):
    """Si tiene la testa nuova? [vecchio] può essere infinito: sul modello intero non si riconosce nemmeno un viso."""
    if nuovo < BUONO and nuovo < vecchio + MARGINE:
        return True
    return nuovo < MAX_ERRORE and nuovo < vecchio * MIGLIORA


def sagoma(v, f, n=250_000):
    """Punti sulla superficie: bastano per la sagoma da qualunque lato."""
    return punti(v, f, n)[0]


def riempi(P, o, k, S):
    import cv2
    m = np.zeros((S, S), np.uint8)
    a, b = ((P[:, 0] - o[0]) * k).astype(int), ((o[1] - P[:, 1]) * k).astype(int)
    q = (a >= 0) & (b >= 0) & (a < S) & (b < S)
    m[b[q], a[q]] = 1
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def sovrapponi(alpha, v, f, fronte):
    """Il lato da cui il modello ha la sagoma della foto: (accordo, gradi, scala, spostamento) con foto (x, -y)·scala + t = modello.
    Una figura dritta ha la stessa sagoma davanti e dietro: a quasi parità vince il davanti del motore ([fronte], gradi)."""
    import cv2
    S = 224
    ys, xs = np.nonzero(alpha > 127)
    if len(xs) < 100:
        return None
    bx = np.array([xs.min(), xs.max() + 1, ys.min(), ys.max() + 1], float)
    lato = max(bx[1] - bx[0], bx[3] - bx[2]) * 1.12
    cx, cy = (bx[0] + bx[1]) / 2, (bx[2] + bx[3]) / 2
    kf = S / lato
    M = np.float32([[kf, 0, S / 2 - cx * kf], [0, kf, S / 2 - cy * kf]])
    foto = cv2.warpAffine((alpha > 127).astype(np.uint8) * 255, M, (S, S), flags=cv2.INTER_AREA) > 127
    P = sagoma(v, f)

    def accordo(Q, s, tx, ty):
        # pixel della foto → modello: s per pixel; il centro del riquadro della foto cade in (tx, ty)
        m = riempi(Q, (tx - lato * s / 2, ty + lato * s / 2), S / (lato * s), S) > 0
        return (m & foto).sum() / max(1, (m | foto).sum())
    prove = []
    for g in range(0, 360, 15):
        g = (g + fronte + 180) % 360 - 180
        Q = P @ gira(g).T
        lo, hi = Q.min(0), Q.max(0)
        c = (lo + hi) / 2
        bonus = .06 if abs((g - fronte + 180) % 360 - 180) <= 60 else 0
        for s in {(hi[1] - lo[1]) / (bx[3] - bx[2]), (hi[0] - lo[0]) / (bx[1] - bx[0])}:
            prove.append((accordo(Q, s, c[0], c[1]) + bonus, bonus, g, s, c[0], c[1]))
    prove.sort(key=lambda x: -x[0])
    finali = []
    for _, bonus, g, s, tx, ty in prove[:4]:
        b = accordo(P @ gira(g).T, s, tx, ty)
        pg, ps, pt = 8., .04, .03 * lato * s
        while pg > .8:
            meglio = False
            for dg, ds, dx, dy in ((pg, 0, 0, 0), (-pg, 0, 0, 0), (0, ps, 0, 0), (0, -ps, 0, 0), (0, 0, pt, 0), (0, 0, -pt, 0), (0, 0, 0, pt), (0, 0, 0, -pt)):
                x = accordo(P @ gira(g + dg).T, s * (1 + ds), tx + dx, ty + dy)
                if x > b + 1e-4:
                    b, g, s, tx, ty, meglio = x, g + dg, s * (1 + ds), tx + dx, ty + dy, True
            if not meglio:
                pg, ps, pt = pg / 2, ps / 2, pt / 2
        finali.append((b + bonus, b, g, s, tx - cx * s, ty + cy * s))
    _, b, g, s, tx, ty = max(finali)
    return b, g, s, np.array([tx, ty])


# ------------------------------------------------------------------ il ritaglio
def liscio(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def dal_segmento(x, y, a, b):
    d = b - a
    t = np.clip(((x - a[0]) * d[0] + (y - a[1]) * d[1]) / max(1e-6, float(d @ d)), 0, 1)
    return np.hypot(x - a[0] - d[0] * t, y - a[1] - d[1] * t)


class Sagoma:
    """La forma della testa nella foto (come HeadPatch.Shape nell'app): ovale di viso e capelli, nel verso in cui è inclinata, più il
    collo. Dove la foto finisce o c'è una mano, un altro viso o un oggetto accostato l'ovale si stringe: con un taglio dritto i motori
    fanno una cartolina con il viso in rilievo, e un megafono preso a metà torna sul corpo storpiato. Misure in larghezze di viso [w].
    [alfa] = la trasparenza della foto scontornata, se c'è."""

    def __init__(self, p, W, H, mani, altri, alfa=None):
        a = p[10, :2] - p[152, :2]
        self.a = a / np.linalg.norm(a)
        self.r = np.array([-self.a[1], self.a[0]])
        o = p[OVALE, :2]
        s, t = o @ self.r, o @ self.a
        self.w, self.cs, self.t0, self.t1 = w, cs, t0, t1 = s.max() - s.min(), (s.max() + s.min()) / 2, t.min(), t.max()

        def dentro(u, z):
            x, y = (cs + u) * self.r + z * self.a
            return .004 * W <= x <= .996 * W and .004 * H <= y <= .996 * H

        def accostato(lato):
            """All'altezza del viso, dove di fianco dovrebbe esserci lo sfondo, la figura continua: un oggetto tenuto accanto alla testa."""
            if alfa is None or alfa.min() > 250:
                return False
            u, z = np.meshgrid(np.linspace(.8, 1., 9) * w * lato, np.linspace(t0, t1, 25))
            x, y = (cs + u) * self.r[0] + z * self.a[0], (cs + u) * self.r[1] + z * self.a[1]
            i, j = np.round(x).astype(int), np.round(y).astype(int)
            q = (i >= 0) & (j >= 0) & (i < W) & (j < H)
            return bool(q.any() and (alfa[j[q], i[q]] > 127).mean() > .15)

        def occupato(lato):
            """0 libero, 1 la foto finisce, 2 una mano o un altro viso, 3 un oggetto accostato"""
            for q in list(mani) + list(altri):
                u, z = (q[:, :2] @ self.r - cs) * lato, q[:, :2] @ self.a
                if ((u > .3 * w) & (u < w) & (z > t0 - .1 * w) & (z < t1 + .9 * w)).any():
                    return 2
            if not all(dentro(lato * w, z) for z in (t0 + .2 * w, (t0 + t1) / 2, t1)):
                return 1
            return 3 if accostato(lato) else 0
        sx, dx = occupato(-1), occupato(1)
        self.sx, self.dx = (.6 if sx else 1.), (.6 if dx else 1.)
        self.oggetto = sx == 3, dx == 3
        # dal lato dove finisce la foto i resti della testa vecchia si tolgono fino al bordo
        self.via_sx, self.via_dx = (99. if sx == 1 else self.sx + .12), (99. if dx == 1 else self.dx + .12)
        su = .95 * w
        while su > .25 * w and not dentro(0, t1 + su):
            su -= .02 * w
        self.cima_stretta = su < .9 * w
        self.alto, self.basso = t1 + su, t0 - .06 * w
        self.mani = [m for m in mani]

    def assi(self, x, y):
        return x * self.r[0] + y * self.r[1] - self.cs, x * self.a[0] + y * self.a[1]

    def largo(self, u, z, sx, dx, pieno):
        """Mezza larghezza a sinistra o a destra. Un oggetto sta accanto al viso, non sopra: dalla fronte in su si torna alla misura [pieno],
        se no un cappello o i capelli si spaccherebbero in due."""
        k = np.clip((z - self.t1 + .1 * self.w) / (.3 * self.w), 0, 1)
        k = k * k * (3 - 2 * k)
        a, b = (q + k * (pieno - q) if o else q for q, o in zip((sx, dx), self.oggetto))
        return np.where(u < 0, a, b) * self.w

    def ovale(self, x, y):
        """Quanto si è dentro ovale e collo, in pixel (negativo fuori)."""
        u, z = self.assi(x, y)
        w = self.w
        c, h = (self.alto + self.basso) / 2, (self.alto - self.basso) / 2
        lato = self.largo(u, z, self.sx, self.dx, 1.)
        d = (1 - ((np.abs(u) / lato) ** 2.3 + (np.abs(z - c) / h) ** 2.3) ** (1 / 2.3)) * np.minimum(lato, h)
        giu = self.t0 + .25 * w - z
        collo = np.where(giu > 0, np.minimum(np.minimum(giu, z - (self.t0 - .5 * w)), w * .36 - .05 * giu - np.abs(u)), -1e9)
        return np.maximum(d, collo)

    def taglia(self, x, y):
        """Il ritaglio per il motore: con i lati liberi anche le spalle."""
        d = self.ovale(x, y)
        if self.sx < 1 or self.dx < 1:
            return d
        u, z = self.assi(x, y)
        w = self.w
        return np.maximum(d, np.minimum(1.3 * w - np.abs(u), np.minimum(self.t0 + .3 * w - z, z - self.t0 + 1.4 * w)))

    def via(self, x, y):
        """Dove la testa vecchia sparisce (sopra il collo), senza toccare le mani."""
        u, z = self.assi(x, y)
        w = self.w
        si = self.ovale(x, y) > -.05 * w
        arriva = self.largo(u, z, self.via_sx, self.via_dx, 1.12)
        si |= (np.abs(u) < arriva) & (z > self.t0 + .27 * w)
        for m in self.mani:
            d = np.full(np.shape(x), 1e9)
            for q in range(1, len(m)):
                for o in {q - 1, 0 if q in (5, 9, 13, 17) else q - 1}:
                    d = np.minimum(d, dal_segmento(x, y, m[o, :2], m[q, :2]))
            d = np.minimum(d, dal_segmento(x, y, m[0, :2], m[0, :2] + (m[0, :2] - m[9, :2]) * 1.6))   # l'avambraccio
            si &= (d > .19 * w) | (self.ovale(x, y) > .05 * w)
        return si


def ritaglio(rgba, sg):
    """La testa sola, su fondo trasparente, con la forma di [sg]."""
    import cv2
    H, W = rgba.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    al = (np.clip(sg.taglia(xx, yy) + .5, 0, 1) * rgba[..., 3]).astype(np.uint8)
    al = cv2.GaussianBlur(al, (3, 3), 0)
    ys, xs = np.nonzero(al > 8)
    if len(xs) < 400:
        return None
    m = max(2, int(.03 * sg.w))
    x0, x1, y0, y1 = max(0, xs.min() - m), min(W, xs.max() + m + 1), max(0, ys.min() - m), min(H, ys.max() + m + 1)
    # fuori dal ritaglio bianco, non la foto: un motore che ignora la trasparenza rivedrebbe lo sfondo
    out = np.dstack([np.where(al[..., None] > 0, rgba[..., :3], 255).astype(np.uint8), al])[y0:y1, x0:x1]
    k = 1024 / max(out.shape[:2])
    if k > 1:   # i motori lavorano a 512-1024: ingrandire bene qui evita che lo facciano male loro
        out = cv2.resize(out, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    return out


# ------------------------------------------------------------------ l'innesto
def solido(v, f):
    """La superficie come solido da tagliare e unire, o None. I motori lasciano spigoli doppi e briciole, e la libreria non dice «no»: si ferma."""
    import manifold3d as M
    import trimesh
    m = trimesh.Trimesh(v, f, process=True)
    m.merge_vertices()
    for giro in range(3):
        if m.volume < 0:
            m.invert()
        try:
            s = M.Manifold(M.Mesh(vert_properties=np.asarray(m.vertices, np.float32), tri_verts=np.asarray(m.faces, np.uint32)))
            if s.status() == M.Error.NoError and not s.is_empty():
                return s
        except Exception:
            pass
        if giro == 0:        # quasi chiusa: si riparano normali e buchi e si riprova
            trimesh.repair.fix_normals(m)
            trimesh.repair.fill_holes(m)
            m.update_faces(m.nondegenerate_faces())
            m.remove_unreferenced_vertices()
        elif giro == 1:      # spigoli con quattro facce e briciole
            import post
            m = post.drop_crumbs(post.sciogli(m), [])
    return None


def dietro(testa, a, mento, w, u0):
    """Alcuni motori fanno la testa come una maschera, vuota dietro. Se manca molto rispetto all'involucro convesso si riempie: un
    guscio appena più piccolo dell'involucro, arretrato perché non copra il viso e bombato sulla nuca. Torna (testa, quanto era piena).
    Si guarda solo dentro l'ovale della testa: un colletto alto o le spalle allargherebbero l'involucro e verrebbe un sacco."""
    import manifold3d as M
    g = float(np.degrees(np.arctan2(a[1], a[0]))) - 90
    m = testa.to_mesh()
    V = np.asarray(m.vert_properties, np.float64)[:, :3]
    q = 6 * float(np.abs(V).max() + w)
    o = a * (mento + .1 * w)
    capo = testa ^ M.CrossSection([[(-q, 0.), (q, 0.), (q, q), (-q, q)]]).rotate(g).translate((float(o[0]), float(o[1]))).extrude(2 * q).translate((0., 0., -q))
    if capo.is_empty():
        return testa, 1.
    r = np.array([a[1], -a[0]])
    cima = float((np.asarray(capo.to_mesh().vert_properties, np.float64)[:, :2] @ a).max())
    k, h = np.linspace(0, 2 * np.pi, 64, endpoint=False), (cima - mento) / 2 + .06 * w
    giro = (u0 + .8 * w * np.cos(k))[:, None] * r + (mento - .06 * w + h + h * np.sin(k))[:, None] * a
    (x1, y1), (x2, y2) = giro[1] - giro[0], giro[2] - giro[1]
    giro = giro if x1 * y2 - y1 * x2 > 0 else giro[::-1]      # antiorario
    capo = capo ^ M.CrossSection([giro]).extrude(2 * q).translate((0., 0., -q))
    if capo.is_empty():
        return testa, 1.
    guscio = capo.hull()
    pieno = float(capo.volume() / max(guscio.volume(), 1e-12))
    if pieno > PIENA:
        return testa, pieno
    x0, y0, z0, x1, y1, z1 = guscio.bounding_box()
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    # la nuca: la testa è profonda circa quanto è alta
    fondo = min(z0, z1 - .95 * (y1 - y0))
    nuca = M.Manifold.sphere(1., 64).scale((.42 * (x1 - x0), .42 * (y1 - y0), .5 * (z1 - fondo))).translate((float(c[0]), float(c[1]), float((z1 + fondo) / 2 - .06 * w)))
    tappo = (guscio + nuca).hull()
    b = tappo.bounding_box()
    cz = (b[2] + b[5]) / 2
    k = .93
    tappo = tappo.translate((-float(c[0]), -float(c[1]), -float(cz))).scale((k, k, k)).translate((float(c[0]), float(c[1]), float(cz - .1 * w)))
    tappo = dietro_al_viso(tappo, testa, w)
    if tappo is None or tappo.is_empty():
        return testa, 1.
    return testa + tappo, pieno


def davanti(v, f, o, passo, nx, ny, n=600_000):
    """La superficie vista dalla foto: per ogni cella la quota più vicina a chi guarda, -inf dove non c'è niente. [o] = angolo in basso a sinistra."""
    P = punti(v, f, n)[0]
    i, j = np.floor((P[:, 0] - o[0]) / passo).astype(int), np.floor((P[:, 1] - o[1]) / passo).astype(int)
    q = (i >= 0) & (j >= 0) & (i < nx) & (j < ny)
    Z = np.full((ny, nx), -np.inf)
    np.maximum.at(Z, (j[q], i[q]), P[q, 2])
    return Z


def dietro_al_viso(tappo, testa, w):
    """Toglie da [tappo] tutto quello che starebbe davanti alla testa o fuori dalla sua sagoma, viste dalla foto. Il 28/12/2026 un elfo con
    il megafono accanto alla guancia: l'involucro convesso arrivava dal cappello al megafono e copriva il viso."""
    import cv2
    import manifold3d as M
    me = testa.to_mesh()
    V, F = np.asarray(me.vert_properties, np.float64)[:, :3], np.asarray(me.tri_verts, np.int64)
    b = tappo.bounding_box()
    passo = .025 * w
    o = np.array([b[0] - 2 * passo, b[1] - 2 * passo])
    nx, ny = int(np.ceil((b[3] - o[0]) / passo)) + 2, int(np.ceil((b[4] - o[1]) / passo)) + 2
    Z = davanti(V, F, o, passo, nx, ny)
    c = np.isfinite(Z)
    chiusa = cv2.morphologyEx(c.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    basso = b[2] - w
    # il punto più arretrato fra i vicini, meno un margine: anche fra una cella e l'altra il tappo resta sotto la pelle
    alta = np.where(c, Z, np.inf)
    alta = np.where(np.isfinite(alta), alta, np.where(chiusa, 1e9, basso + .08 * w))
    limite = np.maximum(cv2.erode(alta.astype(np.float32), np.ones((3, 3), np.uint8)).astype(np.float64) - .08 * w, basso)
    limite[limite > 1e8] = basso
    # ai bordi della testa la quota scende a picco: si addolcisce, sempre verso il basso, così il riempimento non esce dentellato
    dolce = cv2.erode(limite.astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    limite = np.maximum(np.minimum(limite, cv2.GaussianBlur(dolce, (0, 0), 2.5).astype(np.float64)), basso)
    # il volume davanti a [limite], come prisma sulla griglia dei centri delle celle
    cima = max(b[5], float(V[:, 2].max())) + w
    gx, gy = np.meshgrid(o[0] + (np.arange(nx) + .5) * passo, o[1] + (np.arange(ny) + .5) * passo)
    sotto = np.stack([gx.ravel(), gy.ravel(), limite.ravel()], 1)
    sopra = np.stack([gx.ravel(), gy.ravel(), np.full(nx * ny, cima)], 1)
    N = nx * ny
    q = (np.arange(ny - 1)[:, None] * nx + np.arange(nx - 1)[None]).ravel()
    su = np.concatenate([np.stack([q, q + 1, q + nx + 1], 1), np.stack([q, q + nx + 1, q + nx], 1)])
    giro = np.concatenate([np.arange(nx), nx * np.arange(1, ny) + nx - 1, N - 2 - np.arange(nx - 1), nx * np.arange(ny - 2, 0, -1)])
    g2 = np.roll(giro, -1)
    lati = np.concatenate([np.stack([giro, g2, g2 + N], 1), np.stack([giro, g2 + N, giro + N], 1)])
    prisma = M.Manifold(M.Mesh(vert_properties=np.concatenate([sotto, sopra]).astype(np.float32),
                               tri_verts=np.concatenate([su[:, ::-1], su + N, lati]).astype(np.uint32)))
    if prisma.status() != M.Error.NoError or prisma.is_empty():
        return None
    return tappo - prisma


def coperto(prima, dopo, testa, p3, w):
    """Quanta parte del viso (da 0 a 1) nel modello finito ha davanti qualcosa che non c'era: né sulla testa nuova né sul corpo di prima."""
    import cv2
    ov = p3[OVALE, :2]
    ov = ov[np.isfinite(ov).all(1)]
    lo, hi = ov.min(0), ov.max(0)
    passo = .03 * w
    nx, ny = (np.ceil((hi - lo) / passo).astype(int) + 1).tolist()
    dentro = np.zeros((ny, nx), np.uint8)
    cv2.fillPoly(dentro, [np.round((ov - lo) / passo).astype(np.int32)], 1)
    dentro = cv2.erode(dentro, np.ones((3, 3), np.uint8)) > 0
    zc = float(np.nanmedian(p3[OVALE, 2]))

    def vista(v, f):
        # solo i triangoli attorno al viso: così i punti sono fitti
        c = v[f].mean(1)
        q = (np.abs(c[:, :2] - (lo + hi) / 2) < (hi - lo) / 2 + .3 * w).all(1) & (c[:, 2] > zc - .6 * w)
        return davanti(v, f[q], lo, passo, nx, ny, 300_000) if q.sum() > 20 else np.full((ny, nx), -np.inf)
    A, B, C = vista(*prima), vista(*dopo), vista(*testa)
    vedo = dentro & np.isfinite(B)
    if not vedo.any():
        return 1.
    return float((vedo & (B > np.maximum(A, C) + .05 * w)).sum() / vedo.sum())


def raccorda(v, f, tv, tf, a, mento, taglio, w, u0):
    """Il collo della testa nuova si sposta e si allarga, scendendo dal mento al taglio, fino alla sezione del collo che c'è sul corpo:
    altrimenti fra i due resta uno scalino. Torna anche dove finisce davanti il collo del corpo."""
    r = np.array([a[1], -a[0]])

    def sezione(P, giu=0.):
        t, u = P[:, :2] @ a, P[:, :2] @ r
        q = (np.abs(t - taglio + giu * w) < .05 * w) & (np.abs(u - u0) < .75 * w)
        if q.sum() < 60:
            return None
        return np.array([np.percentile(u[q], [2, 98]), np.percentile(P[q, 2], [2, 98])])
    z = tv[:, 2]
    vicino = (v[:, 2] > z.min() - .4 * w) & (v[:, 2] < z.max() + .4 * w) & (np.abs(v[:, :2] @ a - taglio) < .6 * w) & (np.abs(v[:, :2] @ r - u0) < 1.5 * w)
    fv = f[vicino[f].any(1)]
    if len(fv) < 20:
        return tv, None
    # sul corpo conta anche un poco più sotto, dove la testa nuova finisce: all'altezza del taglio può esserci ancora la mascella vecchia
    Pc = punti(v, fv, 400_000)[0]
    q0, q1, qt = sezione(Pc), sezione(Pc, .16), sezione(punti(tv, tf, 600_000)[0])
    if q0 is None or q1 is None or qt is None:
        return tv, None
    qc = np.stack([np.maximum(q0[:, 0], q1[:, 0]), np.minimum(q0[:, 1], q1[:, 1])], 1)
    if (qc[:, 1] - qc[:, 0] < .2 * w).any():
        return tv, None
    t, u = tv[:, :2] @ a, tv[:, :2] @ r
    k = np.clip((mento + .05 * w - t) / (mento + .05 * w - taglio), 0, 1)
    k = k * k * (3 - 2 * k)
    dentro = 1 - .1 * np.clip((taglio - t) / (.18 * w), 0, 1)     # sotto il taglio un poco più stretto: sta dentro il corpo
    out = tv.copy()
    nuovi = []
    for x, c, h in ((u, qc[0], qt[0]), (z, qc[1], qt[1])):
        largo_c, largo_h = c[1] - c[0], max(h[1] - h[0], 1e-9)
        # spalle o capelli larghi: la testa ci affonda dentro, non serve allargarla fin lì
        s = np.clip(largo_c / largo_h, .7, 1.35)
        mc, mh = (c[0] + c[1]) / 2, (h[0] + h[1]) / 2
        margine = max(0., (largo_c - s * largo_h) / 2)
        mc = np.clip(mh, mc - margine, mc + margine)
        nuovi.append(x + k * ((mc + (x - mh) * s * dentro) - x))
    out[:, :2] += (nuovi[0] - u)[:, None] * r
    out[:, 2] = nuovi[1]
    return out, float(qc[1, 1])


def innesta(v, f, tv, tf, p3, w, zona=None):
    """[v],[f] corpo e [tv],[tf] testa nuova già al suo posto, visti dalla foto. [p3] = punti del viso, [w] = larghezza del viso,
    [zona](x, y) = dove la testa vecchia sparisce.
    Torna (v, f) o None se i due solidi non sono chiusi."""
    import cv2
    import manifold3d as M
    a = p3[10, :2] - p3[152, :2]
    a = a / np.linalg.norm(a)
    mento = float(np.nanmin(p3[OVALE, :2] @ a))
    taglio = mento - .25 * w
    r = np.array([a[1], -a[0]])
    u0 = float(np.nanmean(p3[OVALE, :2] @ r))
    tv, gola = raccorda(v, f, tv, tf, a, mento, taglio, w, u0)
    corpo, testa = solido(v, f), solido(tv, tf)
    if corpo is None or testa is None:
        return None
    testa, pieno = dietro(testa, a, mento, w, u0)
    if pieno <= PIENA:
        me = testa.to_mesh()
        tv, tf = np.asarray(me.vert_properties, np.float64)[:, :3], np.asarray(me.tri_verts, np.int64)
    lo, hi = tv.min(0), tv.max(0)
    vl, vh = v.min(0), v.max(0)
    S, lato = 900, float((hi - lo)[:2].max()) + 2.4 * w
    c0 = np.array([(lo[0] + hi[0]) / 2 - lato / 2, (lo[1] + hi[1]) / 2 + lato / 2])
    kk = S / lato
    j, i = np.mgrid[0:S, 0:S]
    X, Y = c0[0] + (i + .5) / kk, c0[1] - (j + .5) / kk
    fondo, cima = float(lo[2]) - .5 * w, float(hi[2]) + .3 * w
    nuova = riempi(sagoma(tv, tf, 600_000), c0, kk, S) > 0
    tondo = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, int(round(r * w * kk))) + 1,) * 2)
    m = zona(X, Y) if zona is not None else cv2.dilate(nuova.astype(np.uint8), tondo(.07)) > 0
    m = (m | nuova) & (X * a[0] + Y * a[1] > taglio)
    # quello che del corpo continua oltre la zona (un braccio, una spalla) non si stacca: lì il taglio passa sotto la testa nuova
    Pc = sagoma(v, f, 1_500_000)
    Pc = Pc[(Pc[:, 2] > fondo) & (Pc[:, 2] < cima)]
    resta = riempi(Pc, c0, kk, S).astype(bool) & ~m & (X * a[0] + Y * a[1] > taglio - .1 * w)
    resta = cv2.morphologyEx(resta.astype(np.uint8), cv2.MORPH_OPEN, tondo(.04))
    m &= ~((cv2.dilate(resta, tondo(.1)) > 0) & ~(cv2.erode(nuova.astype(np.uint8), tondo(.06)) > 0))
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, tondo(.02))
    cont, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cont = [q[:, 0].astype(np.float64) for q in cont if len(q) > 8 and cv2.contourArea(q) > 50]
    if not cont:
        return None
    giri = [np.stack([c0[0] + (q[:, 0] + .5) / kk, c0[1] - (q[:, 1] + .5) / kk], 1) for q in cont]
    # in senso antiorario, come li vuole manifold3d
    giri = [q if (q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]).sum() > 0 else q[::-1] for q in giri]
    alto = M.CrossSection(giri)
    via = alto.extrude(cima - fondo).translate((0., 0., fondo))
    if gola is not None and gola + .05 * w < cima:
        # sotto il taglio può sporgere un orlo della mascella vecchia, davanti alla gola
        q = [(u0 + x * w) * r + (taglio + y * w) * a for x, y in ((-.6, -.15), (.6, -.15), (.6, .01), (-.6, .01))]
        if (q[1][0] - q[0][0]) * (q[2][1] - q[1][1]) - (q[1][1] - q[0][1]) * (q[2][0] - q[1][0]) < 0:
            q = q[::-1]
        via = via + M.CrossSection([np.array(q)]).extrude(cima - gola - .05 * w).translate((0., 0., gola + .05 * w))
    # la testa scende un po' dentro il collo, stringendosi: l'unione nasconde lo scalino
    q = 6 * float(np.abs(np.concatenate([lo, hi])).max() + w)
    mezzo = M.CrossSection([[(-q, 0.), (q, 0.), (q, q), (-q, q)]])
    g = float(np.degrees(np.arctan2(a[1], a[0]))) - 90
    sotto = a * (taglio - .18 * w)
    sopra = mezzo.rotate(g).translate((float(sotto[0]), float(sotto[1]))).extrude(2 * q).translate((0., 0., -q))
    resto = corpo - via
    pezzi = sorted(resto.decompose(), key=lambda x: -x.volume())
    if len(pezzi) > 1:      # schegge della testa vecchia (un orecchio, un ciuffo) rimaste sospese accanto a quella nuova
        vicino = lambda b: b[0] > lo[0] - w and b[3] < hi[0] + w and b[1] > lo[1] - w and b[4] < hi[1] + w
        resto = pezzi[0]
        for x in pezzi[1:]:
            if x.volume() > .05 * testa.volume() or not vicino(x.bounding_box()):
                resto += x
    u = resto + (testa ^ sopra)
    if u.is_empty() or u.status() != M.Error.NoError:
        return None
    u = u.refine_to_length(.05 * w)     # la cucitura si smussa solo se ha abbastanza vertici
    me = u.to_mesh()
    V, F = np.asarray(me.vert_properties, np.float64)[:, :3], np.asarray(me.tri_verts, np.int64)
    return leviga(V, F, a, taglio, w, X=(float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2), .75 * float((hi - lo)[:2].max())))


def leviga(V, F, a, taglio, w, X, giri=40):
    """Smussa solo la fascia della cucitura, sul collo."""
    import scipy.sparse as sp
    t = V[:, :2] @ a
    k = np.clip(1 - np.abs(t - taglio + .06 * w) / (.2 * w), 0, 1) * (np.hypot(V[:, 0] - X[0], V[:, 1] - X[1]) < X[2])
    if not (k > 0).any():
        return V, F
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    n = len(V)
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr()
    A.data[:] = 1
    g = np.maximum(1, np.asarray(A.sum(1)).ravel())
    V = V.copy()
    for _ in range(giri):
        V += .5 * k[:, None] * ((A @ V) / g[:, None] - V)
    return V, F


def fuori(prima, dopo, dentro, w):
    """Quanto il modello con la testa nuova esce, visto dalla foto, da quello di [prima] e dal ritaglio: area in larghezze di viso al
    quadrato. [dentro](x, y) = il ritaglio, nel piano del modello. Una testa rimessa bene non sporge da nessuna parte."""
    import cv2
    A, B = sagoma(*prima), sagoma(*dopo)
    lo, hi = np.minimum(A.min(0), B.min(0))[:2], np.maximum(A.max(0), B.max(0))[:2]
    S = 700
    k = S / (float((hi - lo).max()) * 1.02)
    o = np.array([lo[0], hi[1]])
    j, i = np.mgrid[0:S, 0:S]
    si = (riempi(A, o, k, S) > 0) | dentro(o[0] + (i + .5) / k, o[1] - (j + .5) / k)
    b = 2 * max(1, int(round(.06 * w * k))) + 1
    si = cv2.dilate(si.astype(np.uint8), np.ones((b, b), np.uint8)) > 0
    return float(((riempi(B, o, k, S) > 0) & ~si).sum() / (w * k) ** 2)


def perso(prima, dopo, soggetto, w):
    """Il contrario di [fuori]: quanta parte della figura che c'era [prima], e che nella foto c'è davvero ([soggetto](x, y)), manca [dopo]."""
    import cv2
    A, B = sagoma(*prima), sagoma(*dopo)
    lo, hi = np.minimum(A.min(0), B.min(0))[:2], np.maximum(A.max(0), B.max(0))[:2]
    S = 700
    k = S / (float((hi - lo).max()) * 1.02)
    o = np.array([lo[0], hi[1]])
    j, i = np.mgrid[0:S, 0:S]
    b = 2 * max(1, int(round(.06 * w * k))) + 1
    c_e = cv2.dilate((riempi(B, o, k, S) > 0).astype(np.uint8), np.ones((b, b), np.uint8)) > 0
    return float(((riempi(A, o, k, S) > 0) & ~c_e & soggetto(o[0] + (i + .5) / k, o[1] - (j + .5) / k)).sum() / (w * k) ** 2)


def foto_scontornata(foto, maschera=None):
    """La foto RGBA; se non ha la trasparenza la prende dalla [maschera] (soggetto bianco su nero, stesse proporzioni)."""
    import cv2
    im = cv2.imread(str(foto), cv2.IMREAD_UNCHANGED)
    im = im if im.ndim == 3 else cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    rgba = np.dstack([cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2RGB), im[..., 3] if im.shape[2] == 4 else np.full(im.shape[:2], 255, np.uint8)])
    H, W = rgba.shape[:2]
    if rgba[..., 3].min() > 250 and maschera and Path(maschera).exists():
        al = cv2.imread(str(maschera), cv2.IMREAD_GRAYSCALE)
        if al is not None and abs(al.shape[1] / al.shape[0] - W / H) < .02 * W / H:
            rgba[..., 3] = cv2.resize(al, (W, H), interpolation=cv2.INTER_LINEAR)
    return rgba


def su_bianco(rgba):
    return (rgba[..., :3] * (rgba[..., 3:] / 255.) + 255 * (1 - rgba[..., 3:] / 255.)).astype(np.uint8)


# ------------------------------------------------------------------ tutto insieme
def rifai(foto: Path, mesh: Path, su: str, cartella: Path, genera, fase=lambda t, p: None, maschera: Path | None = None, fronte=None, forza=False):
    """[genera](png, nome) → percorso della mesh fatta dal motore, o None. [maschera] = soggetto bianco su nero, grande come la foto o in
    proporzione. [fronte] = gradi per girare il modello verso chi guarda (di serie: +Z per Y in alto, +X per Z in alto, come TripoSR).
    [forza] = chiesta apposta: si prova anche se accanto al viso c'è un oggetto (di serie no: viene meglio il modello intero).
    Torna (nuova mesh o None, avvisi, rapporto)."""
    import cv2
    import trimesh
    avvisi, rap = [], []
    rgba = foto_scontornata(foto, maschera)
    H, W = rgba.shape[:2]
    if fronte is None:
        fronte = -90 if str(su).lower() == "z" else 0
    bianco = su_bianco(rgba)
    with Visi() as det:
        fase("Teste a parte: cerco i visi nella foto", 0.0)
        nella_foto = det.cerca(bianco)
        if not nella_foto:
            return None, avvisi, rap
        mani = mani_nella_foto(bianco)
        m = trimesh.load(str(mesh), force="mesh", process=False)
        v, f = in_piedi(np.asarray(m.vertices, np.float64), su), np.asarray(m.faces, np.int64)
        fase("Teste a parte: cerco gli stessi visi sul modello", 0.05)
        ext = float((v.max(0) - v.min(0)).max())
        ag = sovrapponi(rgba[..., 3], v, f, fronte) if rgba[..., 3].min() < 250 else None
        if ag and ag[0] >= MIN_SAGOMA:
            _, gradi, s, t = ag
            R = np.eye(2)
            visti = list(range(len(nella_foto)))
        else:
            rap.append({"sagoma": ag and round(float(ag[0]), 3)})
            ag = aggancia(nella_foto, v, f, det, W, H)
            if ag is None:
                rap.append({"visi": len(nella_foto), "esito": "visi non ritrovati sul modello"})
                avvisi.append("Il viso della foto non si ritrova sul modello: la testa a parte non si può rifare")
                return None, avvisi, rap
            _, gradi, _, coppie, (s, R, t) = ag
            visti = [n for n, _ in coppie]
        v = v @ gira(gradi).T
        piccoli = [n for n in visti if MIN_VISO * ext < s * largo(nella_foto[n]) < MAX_VISO * ext]
        piccoli = sorted(piccoli, key=lambda n: -largo(nella_foto[n]))[:MAX_TESTE]
        fatte = 0
        for k, n in enumerate(piccoli):
            p = nella_foto[n]
            # il viso della foto portato nel modello, e la superficie che c'è adesso in quel punto
            a2 = s * np.stack([p[:468, 0], -p[:468, 1]], 1) @ R.T + t
            zona = Creta(v, f, (a2.min(0) + a2.max(0)) / 2, 1.9 * s * largo(p), 640)
            li = zona.nel_modello(np.stack([(a2[:, 0] - zona.o[0]) * zona.k, (zona.o[1] - a2[:, 1]) * zona.k], 1))
            q = det(zona.rgb)
            prima = min((errore(p, zona.nel_modello(x)) for x in q), default=np.inf)
            r = {"viso_px": round(largo(p)), "gradi": round(float(gradi), 1), "errore_prima": None if np.isinf(prima) else round(prima, 4)}
            rap.append(r)
            sg = Sagoma(p, W, H, mani, [q for i, q in enumerate(nella_foto) if i != n], rgba[..., 3])
            r["oggetto"] = any(sg.oggetto)
            if r["oggetto"] and not forza:
                r["esito"] = "lasciata com'è: accanto al viso c'è un oggetto"
                avvisi.append("Testa a parte non fatta: accanto al viso c'è un oggetto e il modello intero viene meglio. Con «Sempre» si prova lo stesso")
                continue
            rit = ritaglio(rgba, sg)
            if rit is None:
                r["esito"] = "ritaglio vuoto"
                continue
            png = cartella / f"testa_{k}.png"
            cv2.imwrite(str(png), cv2.cvtColor(rit, cv2.COLOR_RGBA2BGRA))
            fase(f"Testa {k + 1} di {len(piccoli)}: la genera il motore", (k + .1) / len(piccoli))
            g = genera(png, f"testa_{k}")
            if g is None:
                r["esito"] = "il motore non l'ha fatta"
                continue
            tm = trimesh.load(str(g), force="mesh", process=False)
            tv, tf = in_piedi(np.asarray(tm.vertices, np.float64), su), np.asarray(tm.faces, np.int64)
            fase(f"Testa {k + 1} di {len(piccoli)}: la metto al suo posto", (k + .9) / len(piccoli))
            pr = [(errore(p, q[0]), g2, q[0]) for g2 in range(-180, 180, 30) for q in [guarda(tv, tf, det, g2)[1]] if q]
            if not pr:
                r["esito"] = "sulla testa nuova non c'è un viso"
                continue
            e, g2, q = min(pr, key=lambda x: x[0])
            r["errore_dopo"] = round(e, 4)
            if not accetta(e, prima):
                r["esito"] = "tenuta quella di prima: quella nuova torna peggio con la foto"
                continue
            # la posa giusta è quella dei punti 3D della foto, portati nel modello
            dove = np.column_stack([a2, -s * p[:468, 2]])
            s3, R3, t3 = simile(q[:468], dove)
            tv = s3 * (tv @ gira(g2).T) @ R3.T + t3
            q3 = s3 * q @ R3.T + t3
            dz = np.nanmedian(li[:, 2] - q3[:468, 2])
            tv[:, 2] += dz
            q3[:, 2] += dz
            indietro = lambda x, y: ((x - t[0]) * R[0, 0] / s + (y - t[1]) * R[1, 0] / s, -((x - t[0]) * R[0, 1] / s + (y - t[1]) * R[1, 1] / s))
            nuovo = innesta(v, f, tv, tf, q3, s * sg.w, lambda x, y: sg.via(*indietro(x, y)))
            if nuovo is None:
                r["esito"] = "superfici non chiuse: non si possono unire"
                continue

            def nel_ritaglio(x, y):
                X, Y = indietro(x, y)
                i, j = np.clip(X, 0, W - 1).astype(int), np.clip(Y, 0, H - 1).astype(int)
                return (sg.taglia(X, Y) > 0) & (rgba[j, i, 3] > 127) & (X >= 0) & (Y >= 0) & (X < W) & (Y < H)
            r["fuori"] = round(fuori((v, f), nuovo, nel_ritaglio, s * sg.w), 3)
            if r["fuori"] > MAX_FUORI:
                r["esito"] = "tenuta quella di prima: la testa rimessa esce dalla sagoma"
                continue

            def nella_foto_c_e(x, y):
                X, Y = indietro(x, y)
                i, j = np.clip(X, 0, W - 1).astype(int), np.clip(Y, 0, H - 1).astype(int)
                return (rgba[j, i, 3] > 127) & (X >= 0) & (Y >= 0) & (X < W) & (Y < H)
            r["perso"] = round(perso((v, f), nuovo, nella_foto_c_e, s * sg.w), 3) if rgba[..., 3].min() < 250 else 0.
            if r["perso"] > MAX_PERSO:
                r["esito"] = "tenuta quella di prima: con la testa nuova si perderebbe un pezzo della figura"
                continue
            r["coperto"] = round(coperto((v, f), nuovo, (tv, tf), q3, s * sg.w), 3)
            if r["coperto"] > MAX_COPERTO:
                r["esito"] = "tenuta quella di prima: il viso nuovo resterebbe coperto"
                continue
            v, f = nuovo
            r["esito"] = "rifatta"
            fatte += 1
    if not fatte:
        return None, avvisi, rap
    v = v @ gira(gradi)      # si torna agli assi del motore
    if str(su).lower() == "z":
        v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)
    dst = cartella / "grezzo_teste.glb"
    trimesh.Trimesh(v, f, process=False).export(str(dst))
    avvisi.append("Testa rifatta da sola dal ritaglio della foto e rimessa sul corpo" if fatte == 1 else
                  f"{fatte} teste rifatte da sole dai ritagli della foto e rimesse sui corpi")
    return dst, avvisi, rap
