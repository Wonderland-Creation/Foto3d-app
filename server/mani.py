"""Mani a parte: come le teste (teste.py), per le mani piccole nella foto, che i motori fanno spesso a «moffola».

  1. MediaPipe trova le mani (21 punti); la sagoma del soggetto dice dove cadono sul modello;
  2. una mano che tocca qualcosa (il viso, un fiore, l'altra mano) si lascia com'è: dal ritaglio il motore farebbe un pezzo unico, e
     per farle posto si scaverebbe in quello che ha dietro;
  3. la mano con un pezzo di avambraccio passa dal motore da sola, ingrandita; la sua sagoma si sovrappone a quella della foto, e così
     si sa quanto è grande e dove va;
  4. al polso si toglie la vecchia e si unisce la nuova, fra solidi. Se dalla foto si vede peggio di prima, resta la vecchia.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import teste as T

MAX_MANI = 4
MIN_MANO, MAX_MANO = 0.03, 0.40   # mano / lato lungo del modello: più grande il motore la vede già bene
TOCCA = 0.22                      # quota di soggetto attorno alle dita oltre la quale la mano è appoggiata a qualcosa
MIN_ACCORDO = 0.78                # sagoma della mano nuova contro quella della foto
MAX_FUORI = 0.35                  # quanto può uscire dalla sagoma, in palmi al quadrato
# ossa (punti di MediaPipe) e mezza larghezza in palmi: le stesse del telefono (HandParts.kt)
OSSA = [(1, 2, .150), (2, 3, .135), (3, 4, .120), (5, 6, .125), (6, 7, .112), (7, 8, .100), (9, 10, .128), (10, 11, .115), (11, 12, .102),
        (13, 14, .120), (14, 15, .108), (15, 16, .096), (17, 18, .108), (18, 19, .096), (19, 20, .086), (0, 1, .230), (0, 5, .200),
        (0, 9, .200), (0, 13, .200), (0, 17, .190), (5, 9, .165), (9, 13, .165), (13, 17, .160), (1, 5, .170)]


def cerca(rgb):
    """Le mani sulla foto intera e a riquadri (piccole, nella foto intera, MediaPipe le salta), poi i punti rifatti sul ritaglio."""
    import cv2
    H, W = rgb.shape[:2]
    riq = [(0, 0, W, H)]
    for d in (2, 3):
        t = max(W, H) // d
        st = max(1, t // 2)
        riq += [(x, y, min(t, W - x), min(t, H - y)) for y in range(0, max(0, H - t) + 1, st) for x in range(0, max(0, W - t) + 1, st)]
    trovate = []
    for x, y, w, h in riq:
        for p in T.mani_nella_foto(rgb[y:y + h, x:x + w]):
            c, s = p[[0, 5, 9, 13, 17], :2].mean(0) + (x, y), float((p[:, :2].max(0) - p[:, :2].min(0)).max())
            if s > 8 and all(np.hypot(*(c - o[0])) > .4 * max(s, o[1]) for o in trovate):
                trovate.append((c, s))
    out = []
    for c, s in trovate[:8]:
        lato = max(24., 2.4 * s)
        o = c - lato / 2
        z = cv2.warpAffine(rgb, np.float32([[512 / lato, 0, -o[0] * 512 / lato], [0, 512 / lato, -o[1] * 512 / lato]]), (512, 512),
                           flags=cv2.INTER_LINEAR if lato < 512 else cv2.INTER_AREA, borderValue=(255, 255, 255))
        q = T.mani_nella_foto(z)
        if q:
            q = min(q, key=lambda p: np.hypot(*(p[[0, 5, 9, 13, 17], :2].mean(0) - 256))) * lato / 512
            q[:, :2] += o
            if all(np.hypot(*(q[9, :2] - u[9, :2])) > .5 * s for u in out):
                out.append(q)
    return out


class Mano:
    """La mano nella foto. Misure in palmi: dalla nocca dell'indice a quella del mignolo."""

    def __init__(self, p):
        self.p = p
        self.palmo = max(float(np.linalg.norm(p[5] - p[17])), .8 * float(np.linalg.norm(p[0] - p[9])), 1e-6)
        d = p[9, :2] - p[0, :2]
        self.lunga = float(np.hypot(*d)) / self.palmo       # poca: la mano punta verso chi guarda, il polso non si vede
        self.a = d / max(1e-6, float(np.hypot(*d)))         # dal polso alle dita
        self.gomito = p[0, :2] - self.a * 1.5 * self.palmo

    def lungo(self, x, y):
        """Quanto si è oltre il polso verso le dita, in pixel."""
        return (x - self.p[0, 0]) * self.a[0] + (y - self.p[0, 1]) * self.a[1]

    def dita(self, x, y):
        """Quanto si è dentro la mano, in pixel (negativo fuori)."""
        d = np.full(np.shape(x), -1e9)
        for i, j, r in OSSA:
            d = np.maximum(d, r * self.palmo - T.dal_segmento(x, y, self.p[i, :2], self.p[j, :2]))
        return d

    def tutta(self, x, y):
        """Mano larga e avambraccio: il ritaglio per il motore."""
        q = self.palmo
        return np.maximum(self.dita(x, y) + .4 * q, .75 * q - T.dal_segmento(x, y, self.p[0, :2], self.gomito))

    def tocca(self, al):
        """Quota di soggetto nell'anello attorno alle dita: poca se dietro c'è lo sfondo, tanta se la mano è appoggiata a qualcosa."""
        H, W = al.shape
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d = -self.dita(xx, yy) / self.palmo
        anello = (d > .22) & (d < .6) & (self.lungo(xx, yy) > .35 * self.palmo)
        n = int(anello.sum())
        return 1. if n < 30 else float(((al > 127) & anello).sum() / n)


def ritaglio(rgba, m):
    """La mano sola su fondo trasparente, ingrandita: (immagine, x, y dell'angolo, ingrandimento)."""
    import cv2
    H, W = rgba.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    al = (np.clip(m.tutta(xx, yy) + .5, 0, 1) * rgba[..., 3]).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats((al > 127).astype(np.uint8))
    if n < 2:
        return None
    c = m.p[[0, 5, 9, 13, 17], :2].mean(0).round().astype(int)
    c = lab[min(H - 1, max(0, c[1])), min(W - 1, max(0, c[0]))]
    al[(lab != (c or 1 + int(np.argmax(st[1:, 4])))) & (al > 0)] = 0
    ys, xs = np.nonzero(al > 8)
    if len(xs) < 300:
        return None
    b = max(2, int(.1 * m.palmo))
    x0, x1, y0, y1 = max(0, xs.min() - b), min(W, xs.max() + b + 1), max(0, ys.min() - b), min(H, ys.max() + b + 1)
    out = np.dstack([np.where(al[..., None] > 0, rgba[..., :3], 255).astype(np.uint8), al])[y0:y1, x0:x1]
    k = max(1., 1024 / max(out.shape[:2]))
    if k > 1:
        out = cv2.resize(out, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    return out, int(x0), int(y0), float(k)


def vista(v, f, m, s, t, al):
    """Quanto la sagoma del modello, dal polso in su, è quella della foto: intersezione su unione attorno alla mano."""
    q, S = m.palmo, 420
    c, lato = m.p[9, :2], 4.4 * q
    P = T.sagoma(v, f, 900_000)
    x, y = (P[:, 0] - t[0]) / s, -(P[:, 1] - t[1]) / s
    si = T.riempi(np.stack([x, -y], 1), (c[0] - lato / 2, -(c[1] - lato / 2)), S / lato, S) > 0
    j, i = np.mgrid[0:S, 0:S]
    X, Y = c[0] - lato / 2 + (i + .5) * lato / S, c[1] - lato / 2 + (j + .5) * lato / S
    H, W = al.shape
    dentro = (X >= 0) & (Y >= 0) & (X < W) & (Y < H)
    foto = dentro & (al[np.clip(Y, 0, H - 1).astype(int), np.clip(X, 0, W - 1).astype(int)] > 127)
    zona = (m.lungo(X, Y) > 0) & (m.dita(X, Y) > -.6 * q)
    return float((si & foto & zona).sum() / max(1, ((si | foto) & zona).sum()))


def innesta(v, f, tv, tf, m, s, t):
    """[v],[f] corpo e [tv],[tf] mano nuova già al suo posto, visti dalla foto. Torna (v, f) o il motivo per cui non si può."""
    import cv2
    import manifold3d as M
    q = m.palmo * s
    a = np.array([m.a[0], -m.a[1]])
    r = np.array([a[1], -a[0]])
    polso = np.array([m.p[0, 0], -m.p[0, 1]]) * s + t
    su, u0, w = float(polso @ a), float(polso @ r), 1.25 * q
    taglio = su - .1 * q
    tv, _ = T.raccorda(v, f, tv, tf, a, su + .3 * q, taglio, w, u0)
    corpo, mano = T.solido(v, f), T.solido(tv, tf)
    if corpo is None or mano is None:
        return "superfici non chiuse: non si possono unire"
    lo, hi = tv.min(0), tv.max(0)
    S, lato = 700, float((hi - lo)[:2].max()) + 1.6 * q
    c0 = np.array([(lo[0] + hi[0]) / 2 - lato / 2, (lo[1] + hi[1]) / 2 + lato / 2])
    kk = S / lato
    j, i = np.mgrid[0:S, 0:S]
    X, Y = c0[0] + (i + .5) / kk, c0[1] - (j + .5) / kk
    fx, fy = (X - t[0]) / s, -(Y - t[1]) / s
    nuova = T.riempi(T.sagoma(tv, tf, 500_000), c0, kk, S) > 0
    zona = (nuova | (m.dita(fx, fy) > -.45 * m.palmo)) & (X * a[0] + Y * a[1] > taglio)
    d = 2 * max(1, int(round(.1 * q * kk))) + 1
    zona = cv2.dilate(zona.astype(np.uint8), np.ones((d, d), np.uint8)).astype(bool) & (X * a[0] + Y * a[1] > taglio)
    cont, _ = cv2.findContours(zona.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    giri = [np.stack([c0[0] + (g[:, 0, 0] + .5) / kk, c0[1] - (g[:, 0, 1] + .5) / kk], 1) for g in cont if len(g) > 8 and cv2.contourArea(g) > 50]
    if not giri:
        return "polso non trovato"
    giri = [g if (g[:, 0] * np.roll(g[:, 1], -1) - np.roll(g[:, 0], -1) * g[:, 1]).sum() > 0 else g[::-1] for g in giri]
    fondo, cima = float(lo[2]) - .45 * q, float(hi[2]) + .45 * q
    via = M.CrossSection(giri).extrude(cima - fondo).translate((0., 0., fondo))
    resto = corpo - via
    tolto = float(corpo.volume() - resto.volume())
    # la mano nuova scende un po' dentro l'avambraccio, dove si stringe: l'unione nasconde lo scalino
    g6 = 6 * float(np.abs(np.concatenate([lo, hi, v.min(0), v.max(0)])).max() + q)
    o = a * (taglio - .45 * q)
    mezzo = M.CrossSection([[(-g6, 0.), (g6, 0.), (g6, g6), (-g6, g6)]]).rotate(float(np.degrees(np.arctan2(a[1], a[0]))) - 90)
    mano = mano ^ mezzo.translate((float(o[0]), float(o[1]))).extrude(2 * g6).translate((0., 0., -g6))
    nuovo = float(mano.volume())
    if nuovo <= 0 or tolto > 2.2 * nuovo:
        return "per farle posto si scaverebbe nel corpo"
    # quello che della mano vecchia resta staccato (una punta di dito fuori zona) se ne va
    pezzi = sorted(resto.decompose(), key=lambda x: -x.volume())
    vicino = lambda b: b[0] > lo[0] - q and b[3] < hi[0] + q and b[1] > lo[1] - q and b[4] < hi[1] + q
    resto = pezzi[0]
    for x in pezzi[1:]:
        if x.volume() > .15 * nuovo or not vicino(x.bounding_box()):
            resto += x
    u = resto + mano
    if u.is_empty() or u.status() != M.Error.NoError:
        return "unione non riuscita"
    grande = max(u.decompose(), key=lambda x: x.volume())
    if (grande ^ mano).volume() < .5 * nuovo and resto.volume() > nuovo:
        return "la mano nuova resterebbe staccata dal braccio"
    u = u.refine_to_length(max(.05 * w, float((v.max(0) - v.min(0)).max()) / 500))
    me = u.to_mesh()
    V, F = np.asarray(me.vert_properties, np.float64)[:, :3], np.asarray(me.tri_verts, np.int64)
    return T.leviga(V, F, a, taglio, w, X=(float(polso[0]), float(polso[1]), 1.1 * q), giri=25)


def rifai(foto: Path, mesh: Path, su: str, cartella: Path, genera, fase=lambda t, p: None, maschera: Path | None = None, fronte=None):
    """Come teste.rifai, per le mani. Torna (nuova mesh o None, avvisi, rapporto)."""
    import cv2
    import trimesh
    avvisi, rap = [], []
    rgba = T.foto_scontornata(foto, maschera)
    H, W = rgba.shape[:2]
    if fronte is None:
        fronte = -90 if str(su).lower() == "z" else 0
    if rgba[..., 3].min() > 250:
        return None, avvisi, [{"esito": "serve la sagoma del soggetto"}]
    fase("Mani a parte: cerco le mani nella foto", 0.0)
    mani = [Mano(p) for p in cerca(T.su_bianco(rgba))]
    if not mani:
        return None, avvisi, rap
    tm = trimesh.load(str(mesh), force="mesh", process=False)
    v, f = T.in_piedi(np.asarray(tm.vertices, np.float64), su), np.asarray(tm.faces, np.int64)
    ag = T.sovrapponi(rgba[..., 3], v, f, fronte)
    if not ag or ag[0] < T.MIN_SAGOMA:
        return None, avvisi, [{"mani": len(mani), "esito": "la sagoma della foto non è quella del modello"}]
    _, gradi, s, t = ag
    v = v @ T.gira(gradi).T
    ext = float((v.max(0) - v.min(0)).max())
    buone, appoggiate = [], 0
    for m in sorted(mani, key=lambda m: -m.palmo):
        r = {"palmo_px": round(m.palmo), "tocca": round(m.tocca(rgba[..., 3]), 2)}
        rap.append(r)
        misura = float((m.p[:, :2].max(0) - m.p[:, :2].min(0)).max()) * s / ext
        lo, hi = m.p[:, :2].min(0), m.p[:, :2].max(0)
        if not MIN_MANO < misura < MAX_MANO:
            r["esito"] = "già grande nella foto" if misura >= MAX_MANO else "troppo piccola"
        elif lo.min() < 1 or hi[0] > W - 2 or hi[1] > H - 2:
            r["esito"] = "esce dalla foto"
        elif m.lunga < .55:
            r["esito"] = "punta verso chi guarda: il polso non si vede"
        elif r["tocca"] > TOCCA:
            r["esito"] = "tocca qualcosa: resta quella di prima"
            appoggiate += 1
        elif len(buone) < MAX_MANI:
            buone.append((m, r))
    fatte = 0
    for k, (m, r) in enumerate(buone):
        c = ritaglio(rgba, m)
        if c is None:
            r["esito"] = "ritaglio vuoto"
            continue
        im, x0, y0, ing = c
        png = cartella / f"mano_{k}.png"
        cv2.imwrite(str(png), cv2.cvtColor(im, cv2.COLOR_RGBA2BGRA))
        fase(f"Mano {k + 1} di {len(buone)}: la genera il motore", (k + .1) / len(buone))
        g = genera(png, f"mano_{k}")
        if g is None:
            r["esito"] = "il motore non l'ha fatta"
            continue
        fase(f"Mano {k + 1} di {len(buone)}: la metto al suo posto", (k + .9) / len(buone))
        nm = trimesh.load(str(g), force="mesh", process=False)
        nv, nf = T.in_piedi(np.asarray(nm.vertices, np.float64), su), np.asarray(nm.faces, np.int64)
        a2 = T.sovrapponi(im[..., 3], nv, nf, fronte)
        r["accordo"] = a2 and round(float(a2[0]), 2)
        if not a2 or a2[0] < MIN_ACCORDO or abs((a2[1] - fronte + 180) % 360 - 180) > 50:
            r["esito"] = "la mano nuova non ha la sagoma di quella della foto"
            continue
        _, g2, s2, t2 = a2
        nv = nv @ T.gira(g2).T
        # mano nuova → pixel del ritaglio → pixel della foto → modello
        q = s / (s2 * ing)
        tv = np.stack([(nv[:, 0] - t2[0]) * q + x0 * s + t[0], (nv[:, 1] - t2[1]) * q - y0 * s + t[1], nv[:, 2] * q], 1)
        # la profondità: davanti, sul polso e sul palmo, le due superfici devono coincidere
        pal = m.palmo * s
        centro = np.array([m.p[[0, 9], 0].mean(), -m.p[[0, 9], 1].mean()]) * s + t
        za, zb = T.Creta(v, f, centro, 2.2 * pal, 256, 400_000), T.Creta(tv, nf, centro, 2.2 * pal, 256, 400_000)
        d = za.z - zb.z
        if np.isfinite(d).sum() < 200:
            r["esito"] = "sul modello lì non c'è una mano"
            continue
        tv[:, 2] += np.nanmedian(d)
        prima = vista(v, f, m, s, t, rgba[..., 3])
        nuovo = innesta(v, f, tv, nf, m, s, t)
        if isinstance(nuovo, str):
            r["esito"] = nuovo
            continue
        dopo = vista(*nuovo, m, s, t, rgba[..., 3])
        r["foto_prima"], r["foto_dopo"] = round(prima, 3), round(dopo, 3)

        def dentro(x, y):
            X, Y = (x - t[0]) / s, -(y - t[1]) / s
            i, j = np.clip(X, 0, W - 1).astype(int), np.clip(Y, 0, H - 1).astype(int)
            return (rgba[j, i, 3] > 127) & (X >= 0) & (Y >= 0) & (X < W) & (Y < H)
        r["fuori"] = round(T.fuori((v, f), nuovo, dentro, pal), 3)
        if dopo < max(.6, prima - .03) or r["fuori"] > MAX_FUORI:
            r["esito"] = "tenuta quella di prima: quella nuova torna peggio con la foto"
            continue
        v, f = nuovo
        r["esito"] = "rifatta"
        fatte += 1
    if appoggiate and not fatte:
        avvisi.append("Mani lasciate com'erano: toccano qualcosa, e staccarle farebbe un buco" if appoggiate > 1 else
                      "Mano lasciata com'era: tocca qualcosa, e staccarla farebbe un buco")
    if not fatte:
        return None, avvisi, rap
    v = v @ T.gira(gradi)
    if str(su).lower() == "z":
        v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)
    dst = cartella / "grezzo_mani.glb"
    trimesh.Trimesh(v, f, process=False).export(str(dst))
    avvisi.append("Mano rifatta da sola dal ritaglio della foto e rimessa sul polso" if fatte == 1 else
                  f"{fatte} mani rifatte da sole dai ritagli della foto e rimesse sui polsi")
    return dst, avvisi, rap
