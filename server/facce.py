"""Puntini scuri sulla pelle dei modelli a colori di TRELLIS.2. Il motore fa un guscio a due pareti sottilissimo (28/12/2026: 0,2 mm fra fuori e dentro in un
busto da 200 mm) e in migliaia di punti le due pareti si toccano: lì il punto è uno solo e la sua normale è quella della parete interna. La luce sbaglia
sull'8% del viso, con texture e forma pulite. Qui si rifanno solo le normali che contraddicono il loro triangolo: niente si sposta, e il modello da
stampare non passa di qui."""
from __future__ import annotations

import numpy as np

CONTRO = .50       # coseno fra la normale di un angolo e quella del suo triangolo: sotto, si rifà
TROPPE = .35       # se quelle proprio al contrario sono più di così, sono fatte apposta in un altro modo: non si toccano
AMICI = .35        # i triangoli attorno che contano per rifarla: quelli che guardano dalla stessa parte


def angoli_storti(v, f, N):
    """(quali angoli, 3 per triangolo; le normali giuste di quegli angoli)."""
    k = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    area = np.linalg.norm(k, axis=1)
    u = k / np.maximum(area, 1e-30)[:, None]
    cos = (np.repeat(u, 3, 0) * N[f.ravel()]).sum(1)
    male = (cos < CONTRO) & np.repeat(area > 0, 3)
    if not male.any() or (cos < 0).mean() > TROPPE:
        male[:] = False
        return male, np.zeros((0, 3))
    i = np.unique(np.round((v - v.min(0)) / max(np.ptp(v, axis=0).max(), 1e-12) * 2e6).astype(np.int64), axis=0, return_inverse=True)[1].ravel()
    dove = i[f.ravel()]                                   # il punto di ogni angolo
    ordine = np.argsort(dove, kind="stable")
    capo = np.searchsorted(dove[ordine], np.arange(i.max() + 2))
    q = np.flatnonzero(male)
    da, quanti = capo[dove[q]], np.diff(capo)[dove[q]]
    mio = np.repeat(np.arange(len(q)), quanti)            # per ogni angolo sbagliato, tutti i triangoli che toccano il suo punto
    altri = ordine[np.repeat(da - np.r_[0, np.cumsum(quanti)[:-1]], quanti) + np.arange(quanti.sum())] // 3
    io = u[q // 3]
    w = np.where((io[mio] * u[altri]).sum(1) > AMICI, area[altri], 0)
    n = np.stack([np.bincount(mio, w * u[altri, c], len(q)) for c in range(3)], 1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    return male, np.where(np.linalg.norm(n, axis=1, keepdims=True) > .5, n, io)


def nel_glb(g) -> int:
    """Rifà le normali sbagliate in un GLB già aperto (occhi.Glb). Torna quante."""
    tot, visti = 0, set()
    for p, _, f, _, _ in list(g.pezzi()):
        at = p["attributes"]
        if id(p) in visti or "NORMAL" not in at or len(f) < 1000 or p.get("targets"):
            continue
        visti.add(id(p))
        a = {k: np.array(g.leggi(n)) for k, n in at.items()}
        if any(x.dtype.kind != "f" for x in a.values()):
            continue
        v, N = a["POSITION"].astype(np.float64), a["NORMAL"].astype(np.float64)
        male, giuste = angoli_storti(v, f, N)
        n = int(male.sum())
        if not n:
            continue
        # ogni angolo corretto prende un punto suo, uguale a quello di prima ma con la normale giusta; gli angoli vicini con (quasi) la stessa ne dividono uno
        angoli = np.c_[f.ravel()[male], np.round(giuste * 20).astype(np.int64)]
        _, primo, quale = np.unique(angoli, axis=0, return_index=True, return_inverse=True)
        vecchi, giuste = angoli[primo, 0], giuste[primo]
        nuove, tipo = {"POSITION": "VEC3", "NORMAL": "VEC3"}, {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4"}
        F = f.ravel().copy()
        F[male] = len(v) + quale.ravel()
        if "TANGENT" in a:      # il motore ne lascia qualcuna nulla: il file non sarebbe in regola
            t = a["TANGENT"]
            nulle = np.abs(np.linalg.norm(t[:, :3], axis=1) - 1) > .01
            x = np.cross(N[nulle], np.where(np.abs(N[nulle][:, :1]) < .9, [[1., 0, 0]], [[0, 1., 0]]))
            t[nulle, :3], t[nulle, 3] = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-20), 1
        for k, x in a.items():
            y = giuste if k == "NORMAL" else x[vecchi]
            at[k] = g.accessorio(np.concatenate([x, y]).astype("<f4"), nuove.get(k) or tipo[x.shape[1]], 5126, 34962, k == "POSITION")
        p["indices"] = g.accessorio(F.astype("<u4"), "SCALAR", 5125, 34963)
        tot += n
    return tot
