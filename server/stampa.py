"""Preparare alla stampa un modello qualsiasi (Z in alto, davanti verso −Y, in mm): teste staccate con il perno, taglio a un'altezza, busto con
il piedistallo, mini figura con la testa grande, e il 3MF con pezzi separati, secondo filamento e profilo di stampa.
Sul telefono la testa si stacca solo dai modelli fatti lì, rifacendoli; qui si taglia la mesh finita, di qualunque motore sia."""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np

GIOCO = .2      # mm fra perno e foro
PROFILI = {     # come nell'app (MeshIO.PROFILES): Bambu Studio e Orca li leggono, gli altri programmi li ignorano
    "miniatura": {"layer_height": "0.08", "initial_layer_print_height": "0.16", "wall_loops": "3", "sparse_infill_density": "15%", "enable_support": "1",
                  "support_type": "tree(auto)", "support_threshold_angle": "35", "seam_position": "back", "top_shell_layers": "6", "bottom_shell_layers": "4"},
    "dettaglio": {"layer_height": "0.12", "wall_loops": "3", "sparse_infill_density": "15%", "enable_support": "1", "support_type": "tree(auto)", "seam_position": "back"},
    "rapida": {"layer_height": "0.24", "wall_loops": "2", "sparse_infill_density": "10%", "enable_support": "1", "support_type": "tree(auto)"},
}


# ------------------------------------------------------------------ 3MF
def scrivi_3mf(dove: Path, pezzi, profilo="standard"):
    """[pezzi] = [(nome, vertici, triangoli, secondo filamento per triangolo o None)]: un oggetto per pezzo, tutti sullo stesso piatto."""
    pulito = lambda s: "".join(c for c in s if c not in "<>&\"'")
    with zipfile.ZipFile(dove, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        z.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
                   ' <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
                   ' <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>\n</Types>')
        z.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
                   ' <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\n</Relationships>')
        with z.open("3D/3dmodel.model", "w", force_zip64=True) as h:
            w = lambda s: h.write(s.encode("utf-8"))
            w('<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="it-IT" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n'
              ' <metadata name="Application">Foto3D</metadata>\n <resources>\n')
            for k, (nome, v, t, due) in enumerate(pezzi, 1):
                w(f'  <object id="{k}" type="model" name="{pulito(nome)}">\n   <mesh>\n    <vertices>\n')
                for q in np.array_split(np.asarray(v, np.float64), max(1, len(v) // 50_000)):
                    w("".join('<vertex x="%.4f" y="%.4f" z="%.4f"/>\n' % (a, b, c) for a, b, c in q.tolist()))
                w("    </vertices>\n    <triangles>\n")
                due = np.zeros(len(t), bool) if due is None else np.asarray(due, bool)
                for q, d in zip(np.array_split(np.asarray(t), max(1, len(t) // 50_000)), np.array_split(due, max(1, len(t) // 50_000))):
                    # paint_color di Bambu Studio e Orca: «8» = filamento 2
                    w("".join('<triangle v1="%d" v2="%d" v3="%d"%s/>\n' % (a, b, c, ' paint_color="8"' if x else "") for (a, b, c), x in zip(q.tolist(), d.tolist())))
                w("    </triangles>\n   </mesh>\n  </object>\n")
            w(" </resources>\n <build>\n" + "".join(f'  <item objectid="{k}"/>\n' for k in range(1, len(pezzi) + 1)) + " </build>\n</model>\n")
        if profilo in PROFILI:
            z.writestr("Metadata/model_settings.config", '<?xml version="1.0" encoding="UTF-8"?>\n<config>\n' + "".join(
                f'  <object id="{k}">\n    <metadata key="name" value="{pulito(p[0])}"/>\n    <metadata key="extruder" value="1"/>\n'
                + "".join(f'    <metadata key="{a}" value="{b}"/>\n' for a, b in PROFILI[profilo].items())
                + f'    <part id="{k}" subtype="normal_part">\n      <metadata key="name" value="{pulito(p[0])}"/>\n    </part>\n  </object>\n' for k, p in enumerate(pezzi, 1)) + "</config>\n")


# ------------------------------------------------------------------ dove sono le teste
class Testa:
    """In mm, assi del modello: [mento] punto sotto il mento, [centro] del cranio, [su] verso la cima, [alto] fronte-mento, [largo] viso."""
    def __init__(self, mento, centro, su, alto, largo, davanti):
        self.mento, self.centro, self.su, self.alto, self.largo, self.davanti = mento, centro, su, alto, largo, davanti


def dipingi(cr, P, col):
    """La creta con i colori del modello: un viso disegnato (avatar, cartoni) nella sola forma non si vede."""
    from scipy.spatial import cKDTree
    j, i = np.nonzero(np.isfinite(cr.z))
    q = np.stack([cr.o[0] + (i + .5) / cr.k, cr.o[1] - (j + .5) / cr.k, cr.z[j, i]], 1)
    c = np.asarray(col)[cKDTree(P).query(q, workers=-1)[1]]
    luce = cr.rgb[j, i, :1] / 235.
    im = np.full(cr.rgb.shape, 255, np.uint8)
    im[j, i] = (np.clip(c * (.6 + .5 * luce), 0, 1) * 255).astype(np.uint8)
    return im


def teste_del_modello(v, f, col=None):
    """Le teste, riconosciute dal viso nel modello reso in creta (o a colori). Si prova davanti; se non c'è niente si gira attorno."""
    import teste
    P0 = teste.in_piedi(np.asarray(v, np.float64), "z")
    for gradi in (0, 90, 180, 270):
        R = teste.gira(gradi)
        P = P0 @ R.T
        lo, hi = P.min(0), P.max(0)
        lato = float((hi - lo)[:2].max()) * 1.05
        cr = teste.Creta(P, f, ((lo + hi) / 2)[:2], lato, S=1280, n=4_000_000)
        with teste.Visi() as visi:
            trovati = visi.cerca(cr.rgb)
            if not trovati and col is not None:
                trovati = visi.cerca(dipingi(cr, P, col))
        fuori = []
        for p in trovati:
            q = cr.nel_modello(p)
            pari = lambda i: np.nanmean(q[i], 0) if np.isfinite(q[i]).any() else np.full(3, np.nan)
            mento, fronte, sin, des = pari([152, 148, 377]), pari([10, 109, 338]), q[234], q[454]
            alto, largo = float(np.hypot(*(p[10, :2] - p[152, :2]))) / cr.k, float(np.hypot(*(p[234, :2] - p[454, :2]))) / cr.k
            z = np.nanmedian(q[:468, 2])
            if not np.isfinite(mento).all():
                mento = np.array([cr.o[0] + p[152, 0] / cr.k, cr.o[1] - p[152, 1] / cr.k, z])
            asse = np.array([(p[10, 0] - p[152, 0]), -(p[10, 1] - p[152, 1]), 0.])
            asse /= np.linalg.norm(asse)
            mezzo = (p[234, :2] + p[454, :2]) / 2
            centro = np.array([cr.o[0] + mezzo[0] / cr.k, cr.o[1] - mezzo[1] / cr.k, z - .45 * alto])
            fuori.append((mento, centro, asse, alto, largo))
        fuori.sort(key=lambda t: -t[4])      # lo stesso viso riconosciuto due volte: resta il più grande
        fuori = [t for k, t in enumerate(fuori) if t[4] > .35 * fuori[0][4] and all(np.hypot(*(t[1] - o[1])[:2]) > .8 * o[4] for o in fuori[:k])]
        if fuori:
            torna = lambda p: (lambda q: np.array([q[0], -q[2], q[1]]))(R.T @ p)       # da «in piedi» agli assi del modello
            return [Testa(torna(m), torna(c), torna(a), h, w, torna(np.array([0., 0., 1.]))) for m, c, a, h, w in fuori]
    return []


# ------------------------------------------------------------------ tagliare
def _assi(n):
    n = np.asarray(n, np.float64) / np.linalg.norm(n)
    u = np.cross(n, [0., 1., 0.] if abs(n[1]) < .9 else [1., 0., 0.])
    u /= np.linalg.norm(u)
    return np.stack([u, np.cross(n, u), n])       # righe: la terza è la normale


def _gira(s, R, t=(0, 0, 0)):
    return s.transform(np.c_[np.asarray(R, np.float64), np.asarray(t, np.float64)])


def _sezioni(s, R, alto, chiudi=0.):
    """Le isole della sezione alla quota [alto] lungo la terza riga di R: [(contorno esterno, area piena)] in coordinate del piano. I buchi
    interni non contano (i motori fanno spesso gusci vuoti o doppi) e le fessure fino a due volte [chiudi] si richiudono."""
    import manifold3d as M
    cs = _gira(s, R).slice(float(alto))
    if chiudi and not cs.is_empty():
        cs = cs.offset(chiudi, M.JoinType.Round).offset(-chiudi, M.JoinType.Round)
    fuori = []
    for c in cs.decompose():
        p = max(c.to_polygons(), key=lambda q: abs(_area(q)), default=None)
        if p is not None and len(p) > 2:
            fuori.append((np.asarray(p, np.float64), abs(_area(p))))
    return fuori


def _fuori_di(contorno, punto):
    """Quanto [punto] sta fuori dal contorno, in mm (negativo = dentro)."""
    import cv2
    return -cv2.pointPolygonTest(np.asarray(contorno, np.float32)[:, None], (float(punto[0]), float(punto[1])), True)


def _isola(isole, punto, minima=0., tolleranza=0.):
    """L'isola del collo: la più piccola fra quelle che contengono il punto (attorno può esserci l'anello del colletto o della giacca)."""
    q = [i for i in isole if i[1] >= minima and _fuori_di(i[0], punto) <= tolleranza]
    return min(q, key=lambda i: i[1], default=None)


def _dentro(contorno, punto, raggio):
    """Il contorno, ma non più lontano di [raggio] dal punto."""
    import manifold3d as M
    k = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    giro = np.stack([punto[0] + raggio * np.cos(k), punto[1] + raggio * np.sin(k)], 1)
    c = M.CrossSection([contorno if _area(contorno) > 0 else contorno[::-1]]) ^ M.CrossSection([giro])
    return max((np.asarray(p, np.float64) for p in c.to_polygons()), key=lambda p: abs(_area(p)), default=None)


def _area(p):
    p = np.asarray(p)
    return float((p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1)).sum() / 2)


def _cerchio(contorno):
    """Il cerchio più grande che ci sta dentro: (centro, raggio)."""
    import cv2
    p = np.asarray(contorno, np.float64)
    lo, hi = p.min(0), p.max(0)
    k = 300 / max(1e-6, (hi - lo).max())
    im = np.zeros((int((hi - lo)[1] * k) + 5, int((hi - lo)[0] * k) + 5), np.uint8)
    cv2.fillPoly(im, [((p - lo) * k + 2).round().astype(np.int32)], 255)
    d = cv2.distanceTransform(im, cv2.DIST_L2, 5)
    j, i = np.unravel_index(int(d.argmax()), d.shape)
    return np.array([i - 2, j - 2]) / k + lo, float(d.max()) / k


def _perno(centro, r, sotto, sopra, gioco=0.):
    """Perno con una faccia piatta: la testa rientra solo diritta. In coordinate del piano di taglio."""
    import manifold3d as M
    p = M.Manifold.cylinder(sotto + sopra + gioco, r + gioco, r + gioco, 48)
    q = 4 * (r + 1)
    p = p ^ M.Manifold.cube((2 * q, q + .62 * r + gioco, 2 * q + 4 * (sotto + sopra))).translate((-q, -q, -q))
    if not gioco and sopra > 1.2:      # la punta smussata entra meglio
        punta = M.Manifold.cylinder(1., r, r - .5, 48).translate((0, 0, sotto + sopra - 1.)) + M.Manifold.cylinder(sotto + sopra - 1. + .001, r + 1, r + 1, 48)
        p = p ^ punta
    return p.translate((float(centro[0]), float(centro[1]), -float(sotto)))


def _collo(s, t: Testa):
    """Il piano di taglio al collo: dove la sezione sotto il mento è più stretta, un poco inclinato come la testa.
    (R, quota, punto dell'asse sul piano, contorno del collo)"""
    z = np.array([0., 0., 1.])
    meglio = None
    for quanto in (0., .5, 1.):
        n = z * (1 - quanto) + t.su * quanto
        n /= np.linalg.norm(n)
        if n[2] < .86:      # oltre 30° il pezzo sotto starebbe storto
            continue
        R = _assi(n)
        asse = R @ (t.centro - .55 * t.alto * t.su)      # il collo parte da sotto il cranio, non dalla punta del mento
        base = float((R @ t.mento)[2])
        for giu in np.arange(-.06, .66, .04):
            q = base - giu * t.alto
            i = _isola(_sezioni(s, R, q, .03 * t.largo), asse, .08 * t.largo ** 2, .12 * t.largo)
            if i is None:
                continue
            collo = _dentro(i[0], asse, .52 * t.largo)       # se dietro è fuso con la giacca, del bavero non si prende niente
            if collo is None:
                continue
            a = abs(_area(collo))
            voto = a * (1 + .8 * abs(giu - .1) + .1 * quanto)      # appena sotto il mento, se non è molto più largo
            if meglio is None or voto < meglio[0]:
                meglio = (voto, R, q, asse[:2], collo)
    return meglio and meglio[1:]


def _collo_dalla_forma(s):
    """Senza un viso riconoscibile: la strozzatura più netta fra la cima e la metà del modello. (R, quota, centro della testa) o None"""
    R, b = _assi([0, 0, 1]), s.bounding_box()
    h = b[5] - b[2]
    qq = np.arange(b[5] - .03 * h, b[2] + .4 * h, -.01 * h)
    aree, centri = [], []
    for q in qq:
        i = _sezioni(s, R, q)
        a, c = max(((x[1], x[0].mean(0)) for x in i), default=(0., np.zeros(2)), key=lambda x: x[0])
        aree.append(a)
        centri.append(c)
    aree = np.array(aree)
    meglio = None
    for k in range(5, len(aree) - 4):
        sopra, sotto = aree[:k].max(), aree[k + 1:].max()
        voto = aree[k] / max(min(sopra, sotto), 1e-9)
        if aree[k] > 0 and voto < .55 and (meglio is None or voto < meglio[0]):
            meglio = (voto, k)
    if meglio is None:
        return None
    k = meglio[1]
    g = int(aree[:k].argmax())
    return R, float(qq[k]), (R.T @ np.array([*centri[g], qq[g]]))


def _zona(t: Testa, R, q, collo, meno=0.):
    """Lo spazio di una testa sopra il taglio: dal contorno del collo si allarga fino al mento, poi segue il cranio. Fuori restano il colletto,
    il bavero alto e la spalla a cui la testa si appoggia. [meno] = più stretta di tanti mm: è il gioco fra le pareti."""
    import manifold3d as M
    c, m = R @ t.centro, float((R @ t.mento)[2])
    w, a, e = t.largo, t.alto, .01
    disco = lambda r, z, x=c: M.Manifold.cylinder(e, r - meno, r - meno, 64).translate((float(x[0]), float(x[1]), float(z)))
    base = M.CrossSection([collo if _area(collo) > 0 else collo[::-1]]).offset(.02 * w - meno, M.JoinType.Round).extrude(e).translate((0, 0, float(q)))
    su = max(m + .15 * a, q + .1 * a)
    return _gira((base + disco(.66 * w, su)).hull() + (disco(.66 * w, su) + disco(.8 * w, su + .35 * a)).hull()
                 + (disco(.8 * w, su + .35 * a) + disco(1.7 * w, su + 1.6 * a) + disco(1.7 * w, su + 4 * a)).hull(), R.T)


def _sopra(s, R, q, vicino, altri=(), zona=None, stretta=None):
    """La parte di [s] sopra il piano che contiene il punto [vicino]; gli [altri] punti restano dall'altra parte, divisi a metà strada."""
    n = R[2]
    p = s.trim_by_plane(tuple(map(float, n)), float(q))
    for a in altri:
        d = vicino - a
        d[2] = 0
        if np.linalg.norm(d) > 1e-6:
            d = d / np.linalg.norm(d)
            p = p.trim_by_plane(tuple(map(float, d)), float(d @ (vicino + a) / 2))
    pezzi = p.decompose()
    if not pezzi:
        return None, None

    def lontano(x):
        b = np.asarray(x.bounding_box())
        return float(np.linalg.norm(np.maximum(np.maximum(b[:3] - vicino, vicino - b[3:]), 0)))
    grossi = [x for x in pezzi if x.volume() > .02 * max(y.volume() for y in pezzi)]
    m = min(grossi, key=lambda x: (lontano(x), -x.volume()))
    fuori, intero = [], None
    if zona is not None and (m - zona).volume() > .01 * m.volume():
        dentro = sorted((m ^ zona).decompose(), key=lambda x: -x.volume())
        if not dentro:
            return None, None
        # quello che sporge dalla zona ma non arriva al taglio (capelli larghi, un cappello) è della testa; il resto è attaccato al corpo
        # anche i capelli lunghi, che partono più su del viso: se no resterebbero sul corpo come una lama
        def suo(x):
            h = np.asarray(x.to_mesh().vert_properties)[:, :3] @ n
            return h.min() > q + .02 or (h.max() > float(n @ vicino) and x.volume() < .3 * m.volume())      # più grande è una spalla
        fuori = (m - zona).decompose()
        m = dentro[0]
        fuori = [x for x in fuori if suo(x)]
        intero = m
        if stretta is not None:
            m = m ^ stretta
    # le schegge attorno (un ciuffo, un orecchino) vanno con la testa
    b = np.asarray(m.bounding_box())
    for x in fuori + [x for x in pezzi if x.volume() < .05 * m.volume()]:
        c = np.asarray(x.bounding_box())
        if x in fuori or ((c[:3] > b[:3] - .5).all() and (c[3:] < b[3:] + .5).all()):
            m = m + x
            intero = None if intero is None else intero + x
    return m, intero or m      # il pezzo e lo spazio che lascia nel corpo


def _mm(x):
    return f"{x:.1f}".replace(".", ",")


def _stacca(corpo, pezzo, R, q, note, nome, quanti=1, asse=None, posto=None):
    """Toglie [pezzo] da [corpo] e mette i perni. Torna (corpo, pezzo già coricato sul taglio)."""
    import manifold3d as M
    vol = pezzo.volume()
    # le scaglie rimaste per aria dove la testa toccava qualcos'altro se ne vanno
    resto = (corpo - (posto or pezzo)).decompose()
    aria = lambda x: x.volume() < .05 * vol and float((np.asarray(x.to_mesh().vert_properties)[:, :3] @ R[2]).min()) > q - .05
    corpo = M.Manifold.batch_boolean([x for x in resto if not aria(x)], M.OpType.Add)
    giu = _gira(pezzo, R).translate((0, 0, -float(q)))       # il taglio a quota 0
    isole = _sezioni(pezzo, R, q + .05, .6)
    fatti = 0
    dove = _isola(isole, asse, 1., 3.) if asse is not None else None
    for contorno, area in [dove] if dove else sorted(isole, key=lambda i: -i[1])[:quanti]:
        c, raggio = _cerchio(contorno)
        if raggio < 2.2:
            continue
        # dentro un guscio vuoto il perno non avrebbe a cosa attaccarsi: un tappo sopra e uno sotto il taglio, un poco più stretti della sezione
        pieno = M.CrossSection([contorno if _area(contorno) > 0 else contorno[::-1]])
        tappo = pieno.offset(-min(.6, .2 * raggio), M.JoinType.Round)
        vuoto = lambda z: 1 - (_gira(corpo if z < q else pezzo, R).slice(float(z)) ^ pieno).area() / max(area, 1e-9)
        r = float(np.clip(raggio * .45, 1.5, 4.))
        h = float(np.clip(r * 1.8, 3., 8.))
        while h >= 2:
            foro = _perno(c, r, .3, h + .4, GIOCO)
            guscio = foro.volume() - (foro ^ giu.hull()).volume()
            if guscio < .12 * foro.volume():      # il foro non esce dalla testa (restano fuori solo i 0,3 mm sotto il taglio)
                break
            h -= 1
        else:
            continue
        sotto = min(2. + r * .5, 4.)
        if vuoto(q + 1.) > .05:
            giu = giu + (tappo.extrude(h + 2.) ^ giu.hull())
        if vuoto(q - 1.) > .05:
            corpo = corpo + _gira(tappo.extrude(sotto + 1.).translate((0, 0, float(q) - sotto - 1.)), R.T)
        giu = giu - foro
        perno = _perno(c, r, sotto, h).translate((0, 0, float(q)))
        corpo = corpo + _gira(perno, R.T)
        fatti += 1
        note.append(f"{nome}: perno da {_mm(2 * r)} mm lungo {_mm(h)} mm, con una faccia piatta perché rientri dritta (foro più largo di {_mm(GIOCO)} mm per lato).")
    if not fatti:
        note.append(f"{nome}: il punto di taglio è troppo sottile per un perno, va incollata.")
    return corpo, giu


def _arr(s):
    """Vertici e triangoli, senza le briciole: pezzetti staccati che il taglio lascia attorno."""
    import manifold3d as M
    pezzi, b = s.decompose(), np.asarray(s.bounding_box())
    if len(pezzi) > 1:
        lato = lambda x: float((lambda c: (c[3:] - c[:3]).max())(np.asarray(x.bounding_box())))
        buoni = [x for x in pezzi if lato(x) > .06 * (b[3:] - b[:3]).max()]
        if len(buoni) < len(pezzi):
            s = M.Manifold.compose(buoni) if hasattr(M.Manifold, "compose") else M.Manifold.batch_boolean(buoni, M.OpType.Add)
    m = s.to_mesh()
    v, t = np.asarray(m.vert_properties, np.float64)[:, :3], np.asarray(m.tri_verts, np.int64)
    # Per manifold due pareti che si toccano sono vertici diversi nello stesso punto; chi riapre un STL li fonde, e trova spigoli con quattro
    # facce. Si tirano dentro di un soffio (qualche centomillesimo della misura), ognuno del suo.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    lato = float(np.ptp(v, axis=0).max())
    coppie = cKDTree(v).query_pairs(1e-5 * lato, output_type="ndarray")
    if len(coppie):
        doppi = np.unique(coppie)
        gruppo = connected_components(coo_matrix((np.ones(len(coppie)), (np.searchsorted(doppi, coppie[:, 0]), np.searchsorted(doppi, coppie[:, 1]))), shape=(len(doppi),) * 2), directed=False)[1]
        ordine = np.argsort(gruppo, kind="stable")
        inizio = np.r_[0, np.nonzero(np.diff(gruppo[ordine]))[0] + 1]
        turno = np.empty(len(doppi), int)
        turno[ordine] = np.arange(len(doppi)) - np.repeat(inizio, np.diff(np.r_[inizio, len(doppi)]))
        n, nf = np.zeros_like(v), np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        for k in range(3):
            np.add.at(n, t[:, k], nf)
        n = n[doppi] / np.maximum(np.linalg.norm(n[doppi], axis=1, keepdims=True), 1e-30)
        v[doppi] -= n * ((1 + turno) * 3e-5 * lato)[:, None]
    return v, t


def _solido(v, f, ripara=None):
    """Il modello come solido. [ripara](v, f) → (v, f) serve quando la superficie è aperta: quasi tutti i modelli di TRELLIS.2 lo sono."""
    import teste
    s = teste.solido(np.asarray(v, np.float64), np.asarray(f))
    if s is None and ripara:
        s = teste.solido(*ripara(v, f))
    if s is None:
        raise RuntimeError("La superficie è troppo rovinata per tagliarla: prima fai «Pulizia → Rifai la superficie», poi «Continua da questo risultato»")
    return s


def _affianca(corpo, staccati, distanza=8.):
    """I pezzi accanto al corpo, tutti appoggiati sul piatto: [(nome, vertici, triangoli, dov'erano i vertici nel modello)]. L'ultimo serve ai colori."""
    v, t = _arr(corpo)
    fuori = [("corpo", v - [0, 0, v[:, 2].min()], t, v)]
    x = float(v[:, 0].max()) + distanza
    for nome, s, R, q in staccati:
        a, b = _arr(s)
        prima = (a + [0, 0, q]) @ R
        a = a + [x - a[:, 0].min(), (v[:, 1].min() + v[:, 1].max()) / 2 - (a[:, 1].min() + a[:, 1].max()) / 2, -a[:, 2].min()]
        fuori.append((nome, a, b, prima))
        x = float(a[:, 0].max()) + distanza
    return fuori


def stacca_teste(v, f, col=None, dillo=lambda t, p: None, ripara=None):
    """[(nome, vertici, triangoli)], note."""
    dillo("Cerco le teste", .1)
    tt = sorted(teste_del_modello(v, f, col), key=lambda t: t.centro[0])
    dillo("Preparo il taglio", .3)
    s = _solido(v, f, ripara)
    corpo, staccati, note, tagli = s, [], [], []
    for k, t in enumerate(tt):
        nome = "testa" if len(tt) == 1 else f"testa {k + 1}"
        c = _collo(s, t)
        if c is None:
            note.append(f"{nome.capitalize()}: non trovo il collo, resta attaccata.")
        else:
            tagli.append((nome, c[0], c[1], c[2], t.centro.copy(), (_zona(t, c[0], c[1], c[3]), _zona(t, c[0], c[1], c[3], GIOCO)),
                          [o.centro for o in tt if o is not t and np.linalg.norm(o.centro - t.centro) < 4 * t.largo], .1 * t.largo ** 3))
    if not tt:
        c = _collo_dalla_forma(s)
        if c is None:
            raise RuntimeError("Non trovo né un viso né un collo: usa «Taglia a un'altezza» e scegli tu dove")
        note.append("Non vedo un viso: ho tagliato nella strozzatura più netta. Se non è il collo, usa «Taglia a un'altezza».")
        tagli.append(("testa", c[0], c[1], None, c[2], None, [], 0.))
    for k, (nome, R, q, asse, centro, zona, altri, minimo) in enumerate(tagli):
        dillo(f"Stacco la {nome}", .4 + .5 * k / len(tagli))
        p, posto = _sopra(corpo, R, q, centro, altri, *(zona or ()))
        if p is None or p.volume() <= minimo:
            note.append(f"{nome.capitalize()}: non riesco a separarla, resta attaccata.")
            continue
        corpo, giu = _stacca(corpo, p, R, q, note, nome.capitalize(), 1, asse, posto)
        staccati.append((nome, giu, R, q))
    if not staccati:
        raise RuntimeError(" ".join(note))
    return _affianca(corpo, staccati), note


def taglia_a(v, f, dove, dillo=lambda t, p: None, ripara=None):
    """Taglio orizzontale alla frazione [dove] dell'altezza, con i perni."""
    dillo("Preparo il taglio", .2)
    s = _solido(v, f, ripara)
    b = s.bounding_box()
    q = b[2] + float(np.clip(dove, .02, .98)) * (b[5] - b[2])
    note, R = [], _assi([0, 0, 1])
    sopra = s.trim_by_plane((0., 0., 1.), float(q))
    dillo("Taglio e metto i perni", .5)
    corpo, giu = _stacca(s, sopra, R, q, note, "parte di sopra", 4)
    return _affianca(corpo, [("parte di sopra", giu, R, q)]), note


# ------------------------------------------------------------------ busto e mini figura
def _basamento(contorno, sotto):
    """Un basamento ovale a gradini sotto la sezione [contorno], che arriva fino a quota [sotto]: si stampa senza supporti."""
    import manifold3d as M
    p = np.asarray(contorno, np.float64)
    c, r = (p.min(0) + p.max(0)) / 2, np.ptp(p, axis=0) / 2
    k = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    giro = np.stack([np.cos(k), np.sin(k)], 1)
    largo = max(1., float(np.sqrt((((p - c) / r) ** 2).sum(1)).max()))      # gli angoli della sezione stanno dentro
    ovale = lambda x: M.CrossSection([c + giro * (r * largo + x)])
    u = float(max(r)) / 45
    # dal basso: zoccolo, gola, gradino sotto il busto
    quote = [(4.2 * u, 5. * u), (2.6 * u, 2.4 * u), (3.6 * u, 1.8 * u), (1.2 * u, 2.2 * u)]
    alto = sum(h for _, h in quote)
    fuori, z = None, float(sotto) - alto
    for x, h in quote:
        s = ovale(x).extrude(h + .05).translate((0, 0, z))
        fuori = s if fuori is None else fuori + s
        z += h
    return fuori


def busto(v, f, col=None, basamento=True, dillo=lambda t, p: None, ripara=None):
    """Testa e spalle, tagliate diritte sul petto, sopra un basamento."""
    dillo("Cerco il viso", .1)
    tt = teste_del_modello(v, f, col)
    if not tt:
        raise RuntimeError("Non trovo un viso nel modello: usa «Taglia a un'altezza» e scegli tu dove")
    dillo("Preparo il taglio", .3)
    s, note = _solido(v, f, ripara), []
    b = s.bounding_box()
    q = max(min(float(t.mento[2] - 1.05 * t.alto) for t in tt), b[2])
    if q > b[2] + .02 * (b[5] - b[2]):
        pezzi = [p for p in s.trim_by_plane((0., 0., 1.), q).decompose()]
        grande = max(p.volume() for p in pezzi)
        tieni = [p for p in pezzi if p.volume() > .08 * grande]      # le mani e le punte rimaste per aria no
        s = tieni[0]
        for p in tieni[1:]:
            s = s + p
    else:
        note.append("Il modello finisce già sul petto: non ho tagliato niente.")
        q = b[2]
    if basamento:
        dillo("Metto il basamento", .7)
        isole = _sezioni(s, _assi([0, 0, 1]), q + .3, 1.)
        s = s + _basamento(np.concatenate([i[0] for i in isole if i[1] > .05 * max(x[1] for x in isole)]) @ _assi([0, 0, 1])[:2, :2], q + .15)
    v2, t2 = _arr(s)
    return [("busto", v2 - [0, 0, v2[:, 2].min()], t2, v2)], note


def mini(v, f, col=None, quanto=1.7, dillo=lambda t, p: None, ripara=None):
    """Mini figura: testa ingrandita e corpo accorciato, con il passaggio sfumato nel collo. La superficie resta quella del modello."""
    dillo("Cerco il viso", .1)
    tt = teste_del_modello(v, f, col)
    s, note = _solido(v, f, ripara), []
    v, f = _arr(s)
    dove = []
    for t in tt:
        c = _collo(s, t)
        if c is not None:
            R, q = c[0], c[1]
            dove.append((R[2], q, R.T @ np.array([*c[2], q]), t.centro, t.alto, t.largo))
    if not dove:
        c = _collo_dalla_forma(s)
        if c is None:
            raise RuntimeError("Non trovo né un viso né un collo: la testa da ingrandire non si riconosce")
        R, q, centro = c
        a = float(v[:, 2].max() - q)
        dove.append((R[2], q, np.array([centro[0], centro[1], q]), centro, .6 * a, .5 * a))
    dillo("Ingrandisco la testa", .6)
    p = v.copy()
    passo = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    # ogni vertice segue una testa sola: la più vicina
    chi = np.argmin([np.linalg.norm(v[:, :2] - d[3][:2], axis=1) / d[5] for d in dove], 0)
    for k, (n, q, perno, centro, alto, largo) in enumerate(dove):
        h = (v @ n - q) / alto
        # lontano dal collo (spalle, bavero, mani) non si tocca; più su la zona si allarga e prende capelli e cappelli
        lontano = np.linalg.norm(np.cross(v - perno, n), axis=1) / largo
        w = passo((h + .12) / .3) * (1 - passo((lontano - .7 - .8 * np.clip(h, 0, 3)) / .35)) * (chi == k)
        p += w[:, None] * (quanto - 1) * (v - perno)
        # il collo si allarga un poco: sotto una testa così grande, sottile com'era si spezzerebbe
        r = (v - perno) - ((v - perno) @ n)[:, None] * n
        p += r * (.45 * (quanto - 1) * np.exp(-((h + .05) / .22) ** 2) * (1 - passo((lontano - .3) / .25)) * (chi == k) * (1 - w))[:, None]
    alto = float(np.mean([d[4] for d in dove]))
    q = float(min(d[2][2] for d in dove))
    giu = q - float(v[:, 2].min())
    if giu > 2.2 * alto:      # figura intera: gambe e busto più corti (sotto il collo), se no la testa grande la fa cadere
        k = max(.62, 2.2 * alto * quanto / giu)
        if k < 1:
            p[:, 2] = np.where(v[:, 2] < q, p[:, 2], p[:, 2] - (1 - k) * giu)
            basso = v[:, 2] < q
            p[basso, 2] = v[:, 2].min() + (p[basso, 2] - v[:, 2].min()) * k
    else:
        note.append("Non è una figura intera: ho ingrandito solo la testa.")
    p *= np.ptp(v[:, 2]) / np.ptp(p[:, 2])      # stessa altezza di prima
    p -= [*((p.min(0) + p.max(0)) / 2)[:2], p[:, 2].min()]
    return [("mini figura", p, f, v)], note


# ------------------------------------------------------------------ capelli nel secondo filamento
def _maschera(seg, rgb):
    """Quanto ogni pixel è capelli (0..1)."""
    import mediapipe as mp
    r = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    return np.asarray(r.confidence_masks[1].numpy_view()).squeeze()


def _lab(c):
    import cv2
    return cv2.cvtColor(np.asarray(c, np.float32)[None], cv2.COLOR_RGB2LAB)[0]


def capelli(v, f, col=None, vista=None, modello: Path = None, dillo=lambda t, p: None):
    """Per ogni triangolo: è capelli? None se non se ne trovano. [vista] = (foto, x, y, quanto si vede) di ogni vertice nella foto del soggetto.
    Dove la foto (o, senza foto, il modello visto davanti) mostra i capelli si parte di lì; il resto della testa lo decidono la strada più corta
    sulla superficie e, se ci sono, i colori: la nuca e la coda seguono i capelli, il collo segue la pelle."""
    import teste
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    if vista is None and col is None:      # sulla forma grigia i capelli non si distinguono
        return None
    v, f = np.asarray(v, np.float64), np.asarray(f)
    si, no = np.zeros(len(v)), np.zeros(len(v))
    dillo("Cerco i capelli", .1)
    opz = vision.ImageSegmenterOptions(base_options=mpp.BaseOptions(model_asset_buffer=Path(modello).read_bytes()), output_confidence_masks=True)
    with vision.ImageSegmenter.create_from_options(opz) as seg:
        if vista is not None:
            rgb, x, y, vede = vista
            m = _maschera(seg, rgb)
            d = (x >= 0) & (y >= 0) & (x < rgb.shape[1]) & (y < rgb.shape[0]) & (vede > .5)
            k = m[y[d].astype(int), x[d].astype(int)]
            si[d], no[d] = k > .75, k < .25
        else:
            P0 = teste.in_piedi(v, "z")
            tt = teste_del_modello(v, f, col)
            if not tt:
                return None
            for t in tt:
                verso = np.degrees(np.arctan2(t.davanti[0], -t.davanti[1]))
                for g in (0, -45, 45):
                    R = teste.gira(-verso + g)
                    P = P0 @ R.T
                    lato = 3.4 * t.alto
                    cr = teste.Creta(P, f, (teste.in_piedi(t.centro[None], "z")[0] @ R.T)[:2], lato, S=640, n=1_500_000)
                    m = _maschera(seg, dipingi(cr, P, col) if col is not None else cr.rgb)
                    x, y = ((P[:, 0] - cr.o[0]) * cr.k).astype(int), ((cr.o[1] - P[:, 1]) * cr.k).astype(int)
                    d = (x >= 0) & (y >= 0) & (x < 640) & (y < 640)
                    d[d] = P[d, 2] > cr.z[y[d], x[d]] - .01 * lato
                    si[d] += m[y[d], x[d]] > .7
                    no[d] += m[y[d], x[d]] < .2
    a, b = (si > 0) & (si > no), (no > 0) & (no > si)
    if a.sum() < 40 or b.sum() < 40:
        return None
    dillo("Seguo i capelli dietro la testa", .5)
    e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)
    lungo = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    misura = float(np.ptp(v[a], axis=0).max())      # quanto è grande la chioma vista
    costo = np.maximum(lungo / misura, 1e-6)

    def strada(semi, peso):
        w = costo * (1 + (peso[e[:, 0]] + peso[e[:, 1]]) / 2)
        g = coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(v), len(v))).tocsr()
        return dijkstra(g, directed=False, indices=np.flatnonzero(semi), min_only=True)
    pa = pb = np.zeros(len(v))
    if col is not None:
        import cv2
        lab = _lab(col)

        def tinte(q, quante):
            i = np.flatnonzero(q)
            i = np.random.default_rng(0).choice(i, min(len(i), 20000), replace=False)
            _, _, c = cv2.kmeans(lab[i], min(quante, len(i)), None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, .5), 2, cv2.KMEANS_PP_CENTERS)
            return c
        vicino = np.linalg.norm(v - v[a].mean(0), axis=1) < 1.6 * misura
        da = np.min([np.linalg.norm(lab - c, axis=1) for c in tinte(a, 4)], 0)
        db = np.min([np.linalg.norm(lab - c, axis=1) for c in tinte(b & vicino if (b & vicino).sum() > 200 else b, 7)], 0)
        # quanto un colore stona con ognuno dei due gruppi, visto quanto stona con l'altro
        pa, pb = 12 * np.clip((da - db) / 18, 0, 1.5), 12 * np.clip((db - da) / 18, 0, 1.5)
        pa, pb = pa + 6 * np.clip(da / 40, 0, 2), pb
    lab2 = strada(a, pa) < (1.5 if col is None else 1.15) * strada(b, pb)      # dietro la testa i capelli scendono fino alla nuca
    g = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(v), len(v))).tocsr()
    quanti = np.asarray(g.sum(1)).ravel()
    for _ in range(4):
        lab2 = g @ lab2.astype(np.float64) + lab2 > .5 * (quanti + 1)
    # le macchie isolate: capelli lontani da quelli visti, o buchini in mezzo ai capelli
    from scipy.sparse.csgraph import connected_components
    for quale, semi in ((True, a), (False, b)):
        q = lab2[e[:, 0]] == lab2[e[:, 1]]
        n, isola = connected_components(coo_matrix((np.ones(q.sum()), (e[q, 0], e[q, 1])), shape=(len(v), len(v))), directed=False)
        grande, con = np.bincount(isola, minlength=n), np.bincount(isola, semi, n)
        via = (lab2[np.unique(isola, return_index=True)[1]] == quale) & ((con < 20) | (grande < .03 * lab2.sum())) & (grande < .5 * lab2.sum())
        lab2 = np.where(via[isola], not quale, lab2)
    t = lab2[f].sum(1) >= 2
    return t if .003 < float(t.mean()) < .85 else None
