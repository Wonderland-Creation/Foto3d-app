"""Dal modello grezzo del motore al file da stampare: orientamento, pulizia, misura, base piana, STL e 3MF."""
from __future__ import annotations
import json
import shutil
from pathlib import Path

import numpy as np
import trimesh

DEFAULT_MM = 100.0   # lato più lungo se l'app non dà una quota
PLA = 1.24           # g/cm3


def params(dim_mm, dim_axis, flat_base, base_cut_mm, rotate):
    def f(x, d):
        try:
            return float(str(x).replace(",", "."))
        except ValueError:
            return d
    dm = f(dim_mm, None) if str(dim_mm).strip() else None
    return {
        "dim_mm": dm if dm and dm > 0 else None,
        "dim_axis": dim_axis or "altezza",
        "flat_base": str(flat_base).lower() in ("true", "1", "si", "sì"),
        "cut_mm": max(0.0, f(base_cut_mm, 1.0)),
        "rotate": rotate or "nessuna",
    }


ROT = {
    "x+90": ([1, 0, 0], 90), "x-90": ([1, 0, 0], -90), "x180": ([1, 0, 0], 180),
    "y+90": ([0, 1, 0], 90), "y-90": ([0, 1, 0], -90),
}


def load(path: Path) -> trimesh.Trimesh:
    m = trimesh.load(path, force="mesh", process=True)
    if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
        raise RuntimeError("Il motore ha prodotto un modello vuoto")
    return m


def lastra(mesh: Path, up: str, foto: tuple, maschera) -> bool:
    """Il motore ha preso tutta la foto per l'oggetto? Vero se da un lato il modello è un rettangolo pieno con le proporzioni della
    [foto] (larghezza, altezza) mentre il soggetto, nella [maschera] (vero = soggetto), non lo è. Lo spessore non basta a dirlo: il
    25/12/2026 una lastra con sotto uno zoccolo sporgente passava per una figura."""
    ys, xs = np.nonzero(maschera)
    if len(xs) < 100:
        return False
    pieno = len(xs) / float((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1))
    if pieno > 0.88 or maschera.mean() > 0.88:
        return False            # il soggetto stesso è un rettangolo (una scatola, un quadro)
    m = trimesh.load(mesh, force="mesh", process=False)
    p = trimesh.sample.sample_surface(m, 200_000, seed=0)[0]
    if str(up).lower() == "z":
        p = np.stack([p[:, 0], p[:, 2], -p[:, 1]], 1)
    for g in np.radians(np.arange(0, 180, 7.5)):
        x, y = p[:, 0] * np.cos(g) + p[:, 2] * np.sin(g), p[:, 1]
        w, h = float(np.ptp(x)), float(np.ptp(y))
        if min(w, h) <= 0 or abs(np.log((w / h) / (foto[0] / foto[1]))) > 0.12:
            continue
        q = np.zeros((64, 64), bool)
        q[np.minimum(63, ((y - y.min()) / h * 64).astype(int)), np.minimum(63, ((x - x.min()) / w * 64).astype(int))] = True
        if q.mean() > 0.95:
            return True
    return False


def drop_crumbs(m: trimesh.Trimesh, warn: list) -> trimesh.Trimesh:
    """Toglie le briciole staccate (pezzetti volanti che i motori lasciano intorno alla figura).
    Tiene ogni pezzo con almeno lo 0,2% delle facce o 200 facce: gli accessori veri restano."""
    try:
        parts = m.split(only_watertight=False)
    except Exception:
        return m
    if len(parts) <= 1:
        return m
    n = len(m.faces)
    keep = [p for p in parts if len(p.faces) >= max(200, 0.002 * n)]
    if not keep or len(keep) == len(parts):
        return m
    tolti = len(parts) - len(keep)
    warn.append(f"Tolti {tolti} pezzetti staccati (briciole del motore)")
    return trimesh.util.concatenate(keep)


def sciogli(m: trimesh.Trimesh, soffio: float = 2e-5) -> trimesh.Trimesh:
    """L'alleggerimento lascia qualche triangolo doppio e qualche spigolo con quattro facce: nessun buco, ma il modello risultava «non
    chiuso» e il volume non si misurava. I doppi si annullano a coppie; dove due pareti si toccano in uno spigolo le quattro facce si
    accoppiano secondo il pieno che racchiudono, e i vertici si separano di conseguenza."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    if m.is_watertight:
        return m
    f, v = np.asarray(m.faces), np.asarray(m.vertices, float)
    for giro in range(3):
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
        # due facce sugli stessi tre vertici chiudono un foglio senza spessore: via tutte e due; se sono dispari ne resta una
        _, primo, inv, quante = np.unique(np.sort(f, axis=1), axis=0, return_index=True, return_inverse=True, return_counts=True)
        f = f[np.sort(primo[quante % 2 == 1])]
        n = len(f)
        # mezzi spigoli: k-esimo di ogni faccia, dal vertice k al successivo
        faccia, k = np.tile(np.arange(n), 3), np.repeat(np.arange(3), n)
        da, a = f[faccia, k], f[faccia, (k + 1) % 3]
        chiave = np.minimum(da, a).astype(np.int64) * len(v) + np.maximum(da, a)
        ordine = np.argsort(chiave, kind="stable")
        inizio = np.nonzero(np.r_[True, np.diff(chiave[ordine]) != 0])[0]
        lung = np.diff(np.r_[inizio, len(ordine)])
        due = inizio[lung == 2]
        coppie = [np.stack([ordine[due], ordine[due + 1]], 1)]
        dubbi = []          # spigoli con quattro facce o più: le coppie scelte, da ricontrollare dopo
        for s0, q in zip(inizio[lung > 2], lung[lung > 2]):
            h = ordine[s0:s0 + q]
            p, r = v[min(da[h[0]], a[h[0]])], v[max(da[h[0]], a[h[0]])]
            e = (r - p) / max(np.linalg.norm(r - p), 1e-30)
            u = v[f[faccia[h], (k[h] + 2) % 3]] - p
            u = u - np.outer(u @ e, e)
            x = u[0] / max(np.linalg.norm(u[0]), 1e-30)
            ang = np.arctan2(u @ np.cross(e, x), u @ x) % (2 * np.pi)
            avanti = da[h] < a[h]
            libere, mie = set(np.nonzero(~avanti)[0].tolist()), []
            for i in np.nonzero(avanti)[0]:      # il pieno sta dalla parte opposta alla normale: la prima faccia che si incontra lo chiude
                if not libere:
                    break
                o = min(libere, key=lambda t: (ang[i] - ang[t]) % (2 * np.pi))
                libere.discard(o)
                mie.append((h[i], h[o]))
            if mie:
                coppie.append(np.array(mie))
                dubbi.append(np.array(mie))
        c = np.concatenate(coppie)
        # due facce accoppiate hanno in comune i due vertici dello spigolo: gli angoli di faccia uniti così sono i vertici nuovi
        ang0, ang1 = faccia * 3 + k, faccia * 3 + (k + 1) % 3
        x0, x1, y0, y1 = ang0[c[:, 0]], ang1[c[:, 0]], ang0[c[:, 1]], ang1[c[:, 1]]
        dritte = da[c[:, 0]] == da[c[:, 1]]      # di solito i due versi sono opposti
        i = np.concatenate([x0, x1])
        j = np.concatenate([np.where(dritte, y0, y1), np.where(dritte, y1, y0)])
        nv, di = connected_components(coo_matrix((np.ones(len(i), bool), (i, j)), shape=(3 * n, 3 * n)), directed=False)
        f2, vecchio = di.reshape(n, 3), np.empty(nv, np.int64)
        vecchio[di] = f.reshape(-1)
        v2 = v[vecchio].copy()
        # i vertici separati si spostano di un soffio (2 millesimi di mm su 10 cm) verso le loro facce: riletti dallo STL non si risaldano
        doppi = np.bincount(vecchio, minlength=len(v))[vecchio] > 1
        if doppi.any():
            centri, somma, conta = v2[f2].mean(1), np.zeros((nv, 3)), np.bincount(di, minlength=nv)
            for t in range(3):
                np.add.at(somma, f2[:, t], centri)
            verso = somma / conta[:, None] - v2
            verso /= np.maximum(np.linalg.norm(verso, axis=1, keepdims=True), 1e-30)
            v2[doppi] += soffio * float(np.ptp(v, axis=0).max()) * verso[doppi]
        # se le quattro facce restano unite a tutti e due i capi, lo spigolo è ancora di tutte: a una coppia si dà un vertice in mezzo
        aggiunte, tolte, punti = [], np.zeros(n, bool), []
        for mie in dubbi:
            for primo_h, altro in mie[1:]:
                p, r = f2[faccia[primo_h], k[primo_h]], f2[faccia[primo_h], (k[primo_h] + 1) % 3]
                base = f2[faccia[mie[0][0]], k[mie[0][0]]], f2[faccia[mie[0][0]], (k[mie[0][0]] + 1) % 3]
                if {p, r} != set(base) or tolte[faccia[primo_h]] or tolte[faccia[altro]]:
                    continue
                nuovo = nv + len(punti)
                punti.append((v2[p] + v2[r]) / 2)
                for h in (primo_h, altro):
                    t = f2[faccia[h]]
                    s, d, z = t[k[h]], t[(k[h] + 1) % 3], t[(k[h] + 2) % 3]
                    aggiunte += [(s, nuovo, z), (nuovo, d, z)]
                    tolte[faccia[h]] = True
        f, v = f2, v2
        if punti:
            f, v = np.concatenate([f2[~tolte], np.array(aggiunte)]), np.concatenate([v2, np.array(punti)])
        m = trimesh.Trimesh(v, f, process=False)
        if m.is_watertight:
            break
    return m


def fragments(m: trimesh.Trimesh):
    """Modello a pezzi: il motore non ha capito la figura e ha ricostruito brandelli staccati (16/12/2026: neonato
    fotografato dall'alto sulla coperta, TRELLIS.2 ha dato braccia-tubo e lastre di coperta separate).
    Una figura vera ha un pezzo principale; gli accessori staccati sono pochi e piccoli."""
    try:
        parts = m.split(only_watertight=False)
    except Exception:
        return None
    if len(parts) < 4:
        return None
    n = len(m.faces)
    big = max(len(p.faces) for p in parts) / n
    if big >= 0.5:
        return None
    return (f"Modello a pezzi: {len(parts)} parti staccate, la più grande ha solo il {big:.0%} della forma "
            "(il motore non ha riconosciuto la figura: di solito soggetto e sfondo si confondono)")


def flat_cut(m: trimesh.Trimesh, cut: float, warn: list) -> trimesh.Trimesh:
    """Base piana: taglio con chiusura; se mancano le librerie per chiudere il taglio, schiaccia il fondo
    (i vertici sotto la quota salgono alla quota: superficie chiusa com'era, fondo piatto)."""
    try:
        c = m.slice_plane([0, 0, cut], [0, 0, 1], cap=True)
        if c is not None and len(c.faces):
            c.apply_translation([0, 0, -cut])
            return c
    except Exception:
        pass
    v = m.vertices.copy()
    v[:, 2] = np.maximum(v[:, 2], cut) - cut
    out = trimesh.Trimesh(v, m.faces, process=True)
    warn.append("Base piana fatta schiacciando il fondo (taglio con chiusura non disponibile)")
    return out


def finish(d: Path, p: dict, raw: str = "grezzo.glb", up: str = "y", cfg: dict | None = None, viso=None) -> dict:
    """[viso](modello, T) = chi rifà naso, bocca e occhi nel modello finito (viso_stampa.py): torna (modello, avvisi). T porta dal posto del grezzo a quello del modello finito."""
    cfg = cfg or {}
    m = load(d / raw)
    warn, T = [], np.eye(4)

    def muovi(A):
        nonlocal T
        m.apply_transform(A)
        T = A @ T
    # glTF e i motori lavorano con Y in alto; per la stampa Z in alto
    if str(up).lower() == "y":
        muovi(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    if p["rotate"] in ROT:
        ax, deg = ROT[p["rotate"]]
        muovi(trimesh.transformations.rotation_matrix(np.radians(deg), ax))

    if cfg.get("togli_briciole", True):
        m = drop_crumbs(sciogli(m), warn)
    frag = fragments(m)
    if frag:
        warn.append(frag)
    try:
        trimesh.repair.fix_normals(m)
        trimesh.repair.fill_holes(m)
    except Exception:
        pass

    # misura
    ext = m.extents
    axis = {"larghezza": 0, "profondita": 1, "profondità": 1, "altezza": 2}.get(p["dim_axis"])
    ref = ext[axis] if axis is not None else ext.max()
    target = p["dim_mm"] or float(cfg.get("default_max_mm") or DEFAULT_MM)
    if p["dim_mm"] is None:
        ref = ext.max()
        warn.append(f"Nessuna quota: lato più lungo portato a {target:.0f} mm")
    # con la base piana il taglio toglie cut_mm in basso: per l'altezza si misura dopo il taglio
    if axis == 2 and p["dim_mm"] and p["flat_base"] and p["cut_mm"] > 0:
        muovi(np.diag([(target + p["cut_mm"]) / ref] * 3 + [1.0]))
    else:
        muovi(np.diag([target / ref] * 3 + [1.0]))

    # appoggio: centro in XY, fondo a Z=0
    b = m.bounds
    muovi(trimesh.transformations.translation_matrix([-(b[0][0] + b[1][0]) / 2, -(b[0][1] + b[1][1]) / 2, -b[0][2]]))

    if p["flat_base"] and p["cut_mm"] > 0:
        m = sciogli(flat_cut(m, p["cut_mm"], warn))
        T = trimesh.transformations.translation_matrix([0, 0, -p["cut_mm"]]) @ T

    mf = int(cfg.get("max_faces") or 0)
    if mf and len(m.faces) > mf:
        try:
            m = m.simplify_quadric_decimation(face_count=mf)
            warn.append(f"Facce ridotte a {mf} (max_faces in config.json)")
        except Exception:
            pass

    m.remove_unreferenced_vertices()
    if viso:
        m, avv = viso(m, T)
        warn = avv + warn
    (d / "posa.json").write_text(json.dumps(T.tolist()), encoding="utf-8")      # dal posto del grezzo a quello del modello finito: serve a chi viene dopo (occhi_su)
    m.export(d / "modello.stl")
    files = ["modello.stl"]
    try:
        m.export(d / "modello.3mf")
        files.append("modello.3mf")
    except Exception:
        pass
    # per gli altri programmi (visori, motori grafici, assistenti): Y in alto, in mm, e un'immagine da guardare senza aprire il modello
    try:
        y = m.copy()
        y.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
        y.export(d / "modello.glb")
        files.append("modello.glb")
        from pc.rifinisci import creta
        from PIL import Image
        viste = [creta(np.asarray(y.vertices, np.float32), np.asarray(y.faces), g) for g in (0, 90, 180)]
        foglio = Image.new("L", (sum(i.width for i in viste), viste[0].height))
        for k, i in enumerate(viste):
            foglio.paste(i, (k * i.width, 0))
        foglio.save(d / "anteprima.png")
        files.append("anteprima.png")
    except Exception as e:
        print(f"anteprima: {e}", flush=True)
    # il modello a colori, Y in alto: quello con i colori delle foto (officina.colora) o, se no, quello del motore (TRELLIS.2)
    for c in (d / "colorato.glb", d / "motore" / "colorato.glb.pronto"):
        if c.exists():
            shutil.copyfile(c, d / "modello_colori.glb")
            files.append("modello_colori.glb")
            break
    if (d / "motore" / "forme.png").exists():
        shutil.copyfile(d / "motore" / "forme.png", d / "forme.png")
        files.append("forme.png")

    closed = bool(m.is_watertight)
    vol = float(m.volume) / 1000.0 if closed else None
    if not closed:
        warn.append("Superficie non chiusa: il volume non si misura, controlla nello slicer")
    ext = sorted(float(x) for x in m.extents)
    if ext[2] > 0 and ext[0] / ext[2] < 0.12:
        warn.append("Modello piatto (lastra): di solito lo sfondo della foto non è stato tolto")
    # 16/12/2026: con la scheda video uscì una croce di piani che riempiva tutto il cubo (1% del suo ingombro):
    # il motore aveva prodotto numeri senza senso. Una figura vera occupa almeno qualche % del suo ingombro.
    if closed and m.volume > 0:
        riemp = float(m.volume) / float(m.extents.prod())
        if riemp < 0.025:
            warn.append(f"Modello degenere: occupa solo il {riemp:.1%} del suo ingombro (piani o lastre, non una figura)")
    res = {
        "files": files,
        "dimensioni_mm": [round(float(x), 1) for x in m.extents],
        "facce": int(len(m.faces)),
        "chiusa": closed,
        "volume_cm3": round(vol, 1) if vol else None,
        "grammi_pla_pieno": int(round(vol * PLA)) if vol else None,
        "avvisi": warn,
    }
    (d / "risultato.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    return res
