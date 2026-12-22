package it.nik.foto3d.engine

import it.nik.foto3d.mesh.Mesh
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Guida della forma (Kotlin puro: si prova anche sul PC).
 *
 * Il motore (TripoSG o TripoSR) dà un volume. La foto principale è allineata al volume da PhotoColor, con una vista
 * ortografica: u, v nell'immagine preparata, «profondità» lungo la direzione di vista (grande = vicino a chi scatta).
 * Qui si spostano le superfici SOLO lungo la direzione di vista, quindi la sagoma vista dalla foto non cambia:
 *  - davanti: verso la profondità stimata dalla foto (Depth Anything), con più peso su viso e mani (dettaglio da un
 *    ritaglio ad alta risoluzione, scala del viso dai punti di MediaPipe);
 *  - dietro: verso il retro del modello trovato in libreria (dove il motore inventa), col peso della fiducia;
 *  - simmetria destra/sinistra se il modello di libreria è simmetrico e visto quasi di fronte o di schiena.
 * Lo spostamento è una deformazione continua del volume (Warp): vale per la griglia e anche per la rifinitura della
 * superficie, che interroga il motore nel punto «di partenza» corrispondente.
 */
object ShapeGuide {

    /** Vista della foto principale sul volume (stessi numeri di PhotoColor.Fit). size = lato dell'immagine preparata. */
    class View(val dx: Float, val dy: Float, val hx: Float, val hy: Float,
               val au: Float, val bu: Float, val av: Float, val bv: Float, val size: Int,
               /** Quanto la fotocamera guarda dall'alto (radianti) e quanto è vicina (1 / distanza dal centro del modello, 0 = lontanissima). */
               val pitch: Float = 0f, val persp: Float = 0f) {
        /** Inclinazione e prospettiva: chi usa u, v e depth deve prima portare i punti con [toView]. */
        val tilted: Boolean get() = pitch != 0f || persp != 0f

        /** Punti del modello (xyz piatti) come li vede la fotocamera: girati dell'inclinazione e con la prospettiva già dentro. */
        fun toView(p: FloatArray): FloatArray = if (tilted) FloatArray(p.size).also { toView(p, it) } else p

        fun toView(p: FloatArray, o: FloatArray) {
            if (!tilted) { p.copyInto(o); return }
            val c = kotlin.math.cos(pitch); val s = kotlin.math.sin(pitch)
            for (q in 0 until p.size / 3) {
                val x = p[q * 3]; val y = p[q * 3 + 1]; val z = p[q * 3 + 2]
                val d0 = x * dx + y * dy; val h = x * hx + y * hy
                val d = d0 * c + z * s
                val k = 1f / max(0.2f, 1f - persp * d)
                o[q * 3] = d * dx + h * k * hx; o[q * 3 + 1] = d * dy + h * k * hy; o[q * 3 + 2] = (z * c - d0 * s) * k
            }
        }

        /** Direzioni (normali) negli assi inclinati della fotocamera; [back] = dal verso della foto agli assi del modello. */
        fun turn(nor: FloatArray, back: Boolean = false): FloatArray {
            if (pitch == 0f) return nor
            val c = kotlin.math.cos(pitch); val s = if (back) -kotlin.math.sin(pitch) else kotlin.math.sin(pitch)
            val o = FloatArray(nor.size)
            for (q in 0 until nor.size / 3) {
                val x = nor[q * 3]; val y = nor[q * 3 + 1]; val z = nor[q * 3 + 2]
                val d0 = x * dx + y * dy; val h = x * hx + y * hy; val d = d0 * c + z * s
                o[q * 3] = d * dx + h * hx; o[q * 3 + 1] = d * dy + h * hy; o[q * 3 + 2] = z * c - d0 * s
            }
            return o
        }

        fun u(x: Float, y: Float) = au * (x * hx + y * hy) + bu
        fun v(z: Float) = av * z + bv
        fun depth(x: Float, y: Float) = x * dx + y * dy
        /** unità del modello per pixel dell'immagine preparata */
        val unit: Float get() = 1f / abs(au)
    }

    /**
     * Mappa sull'immagine preparata, sub volte più fitta (per il dettaglio del viso). NaN = niente.
     * Pixel (i, j) della mappa ↔ (u, v) = ((i + 0.5) / sub, (j + 0.5) / sub).
     */
    class Raster(val size: Int, val sub: Int) {
        val n = size * sub
        fun at(u: Float, v: Float) = Pair(u * sub - 0.5f, v * sub - 0.5f)
        fun u(i: Int) = (i + 0.5f) / sub
        fun v(j: Int) = (j + 0.5f) / sub
        fun nan() = FloatArray(n * n) { Float.NaN }

        /** Valore bilineare (NaN se tutti e quattro i vicini mancano; i mancanti non contano). */
        fun sample(a: FloatArray, u: Float, v: Float): Float {
            val x = u * sub - 0.5f; val y = v * sub - 0.5f
            val x0 = floor(x).toInt(); val y0 = floor(y).toInt()
            val fx = x - x0; val fy = y - y0
            var s = 0f; var w = 0f
            for (dy in 0..1) for (dx in 0..1) {
                val xi = x0 + dx; val yi = y0 + dy
                if (xi !in 0 until n || yi !in 0 until n) continue
                val t = a[yi * n + xi]; if (t.isNaN()) continue
                val k = (if (dx == 0) 1 - fx else fx) * (if (dy == 0) 1 - fy else fy)
                s += t * k; w += k
            }
            return if (w > 1e-4f) s / w else Float.NaN
        }
    }

    // ------------------------------------------------------------------ superfici del volume viste dalla foto
    /** Davanti (profondità massima) e dietro (minima) del volume per ogni pixel della mappa. */
    fun surfaces(field: FloatArray, n: Int, thr: Float, r: Float, view: View, ras: Raster): Pair<FloatArray, FloatArray> {
        val front = ras.nan(); val back = ras.nan()
        val cell = 2f * r / (n - 1)
        val half = ceil(abs(view.au) * cell * ras.sub / 2f).toInt().coerceIn(0, 6)
        for (k in 0 until n) {
            val z = -r + k * cell
            val vr = view.v(z) * ras.sub - 0.5f
            for (j in 0 until n) {
                val y = -r + j * cell
                for (i in 0 until n) {
                    if (field[i + n * (j + n * k)] <= thr) continue
                    val x = -r + i * cell
                    val ur = view.u(x, y) * ras.sub - 0.5f
                    val d = view.depth(x, y)
                    val ci = Math.round(ur); val cj = Math.round(vr)
                    for (b in cj - half..cj + half) {
                        if (b !in 0 until ras.n) continue
                        for (a in ci - half..ci + half) {
                            if (a !in 0 until ras.n) continue
                            val q = b * ras.n + a
                            val f = d + cell / 2; val bb = d - cell / 2
                            if (front[q].isNaN() || f > front[q]) front[q] = f
                            if (back[q].isNaN() || bb < back[q]) back[q] = bb
                        }
                    }
                }
            }
        }
        refine(field, n, thr, r, view, ras, front, true)
        refine(field, n, thr, r, view, ras, back, false)
        return front to back
    }

    /**
     * Posizione vera della superficie, sotto la cella. Le celle danno davanti e dietro a gradini di mezza cella:
     * spostando il volume verso una profondità liscia, i gradini restavano impressi come «curve di livello»
     * (anelli su fronte e petto). Qui per ogni pixel si percorre il raggio di vista attorno al valore a gradini,
     * con il volume interpolato, e si prende il punto esatto in cui si passa da fuori a dentro.
     */
    fun refine(field: FloatArray, n: Int, thr: Float, r: Float, view: View, ras: Raster, surf: FloatArray, isFront: Boolean) {
        val cell = 2f * r / (n - 1)
        val len = sqrt(view.dx * view.dx + view.dy * view.dy).coerceAtLeast(1e-6f)
        val ux = view.dx / len; val uy = view.dy / len
        val hl = sqrt(view.hx * view.hx + view.hy * view.hy).coerceAtLeast(1e-6f)
        val hx = view.hx / hl; val hy = view.hy / hl
        val step = cell / 4f
        val reach = 2f * cell
        val nSteps = (2 * reach / step).toInt()
        for (q in surf.indices) {
            val d0 = surf[q]; if (d0.isNaN()) continue
            val s = (ras.u(q % ras.n) - view.bu) / view.au / hl
            val z = (ras.v(q / ras.n) - view.bv) / view.av
            fun at(d: Float): Float {
                val x = s * hx + d * ux; val y = s * hy + d * uy
                return trilinear(field, n, (x + r) / cell, (y + r) / cell, (z + r) / cell)
            }
            // davanti: dall'esterno (verso chi scatta) all'interno; dietro: dall'esterno opposto
            val dir = if (isFront) -1f else 1f
            var dPrev = d0 - dir * reach
            var vPrev = at(dPrev)
            if (vPrev > thr) continue  // già dentro: il valore a gradini resta
            for (k in 1..nSteps) {
                val d = d0 - dir * reach + dir * k * step
                val v = at(d)
                if (v > thr) {
                    val t = ((thr - vPrev) / (v - vPrev)).coerceIn(0f, 1f)
                    surf[q] = dPrev + dir * step * t
                    break
                }
                dPrev = d; vPrev = v
            }
        }
    }

    // ------------------------------------------------------------------ profondità dalla foto
    /** Risultato dell'adattamento: profondità vera ≈ a · stima + b; corr = quanto la stima segue il modello. */
    class DepthFit(val a: Float, val b: Float, val corr: Float, val used: Int)

    /**
     * Adatta la stima (relativa, grande = vicino) alle profondità del modello sui pixel buoni (ok = true), due passate
     * (la seconda senza i pixel che sbagliano di più). null se la stima va al contrario o non c'entra.
     */
    fun fitDepth(model: FloatArray, est: FloatArray, ok: BooleanArray): DepthFit? {
        var keep = ok.copyOf()
        var fit: DepthFit? = null
        for (pass in 0..1) {
            var n = 0; var sx = 0.0; var sy = 0.0; var sxx = 0.0; var syy = 0.0; var sxy = 0.0
            for (q in model.indices) {
                if (!keep[q]) continue
                val x = est[q].toDouble(); val y = model[q].toDouble()
                if (x.isNaN() || y.isNaN()) continue
                n++; sx += x; sy += y; sxx += x * x; syy += y * y; sxy += x * y
            }
            if (n < 50) return null
            val vx = sxx / n - (sx / n) * (sx / n); val vy = syy / n - (sy / n) * (sy / n)
            if (vx < 1e-12 || vy < 1e-12) return null
            val cov = sxy / n - (sx / n) * (sy / n)
            val a = cov / vx; val b = sy / n - a * sx / n
            val corr = cov / sqrt(vx * vy)
            fit = DepthFit(a.toFloat(), b.toFloat(), corr.toFloat(), n)
            if (pass == 0) {
                // scarto dei residui oltre 2,5 volte la deviazione mediana
                val res = ArrayList<Float>()
                for (q in model.indices) if (keep[q] && !est[q].isNaN() && !model[q].isNaN()) res.add(abs(model[q] - (a * est[q] + b).toFloat()))
                res.sort()
                val mad = res[res.size / 2].coerceAtLeast(1e-9f)
                val k2 = keep.copyOf()
                for (q in model.indices) if (k2[q] && !est[q].isNaN() && !model[q].isNaN() && abs(model[q] - (a * est[q] + b).toFloat()) > 2.5f * mad * 1.4826f) k2[q] = false
                keep = k2
            }
        }
        val f = fit ?: return null
        return if (f.a > 0f && f.corr >= minCorr) f else null
    }

    /** Accordo minimo fra stima di profondità e modello per usarla (sotto è rumore: illustrazioni, luce strana). */
    var minCorr = Thresholds.DEPTH_MIN_AGREEMENT

    /** Fiducia 0..1 in una stima di profondità dall'accordo col modello: piena da 0,85 in su. */
    fun trust(corr: Float) = ((corr - minCorr) / (Thresholds.DEPTH_FULL_TRUST - minCorr)).coerceIn(0f, 1f)

    /**
     * Freno sulle pendenze: lo spostamento non può cambiare più di [maxStep] fra due pixel vicini (due passate,
     * avanti e indietro). Toglie gli scalini netti dove la stima di profondità salta (mento → collo, bordo del
     * viso), che diventavano crepe nella superficie, senza ammorbidire il resto.
     */
    fun limitSlope(a: FloatArray, n: Int, maxStep: Float) {
        fun clampTo(q: Int, nb: Int) {
            val w = a[nb]; if (w.isNaN() || a[q].isNaN()) return
            if (a[q] > w + maxStep) a[q] = w + maxStep else if (a[q] < w - maxStep) a[q] = w - maxStep
        }
        for (j in 0 until n) for (i in 0 until n) {
            val q = j * n + i
            if (i > 0) clampTo(q, q - 1); if (j > 0) clampTo(q, q - n)
        }
        for (j in n - 1 downTo 0) for (i in n - 1 downTo 0) {
            val q = j * n + i
            if (i < n - 1) clampTo(q, q + 1); if (j < n - 1) clampTo(q, q + n)
        }
    }

    /** Pixel del soggetto lontani almeno «px» dal bordo (ai bordi la stima di profondità sbaglia). */
    fun eroded(mask: BooleanArray, n: Int, px: Int): BooleanArray {
        var cur = mask
        repeat(px) {
            val nx = BooleanArray(cur.size)
            for (j in 0 until n) for (i in 0 until n) {
                val q = j * n + i
                nx[q] = cur[q] && i > 0 && j > 0 && i < n - 1 && j < n - 1 && cur[q - 1] && cur[q + 1] && cur[q - n] && cur[q + n]
            }
            cur = nx
        }
        return cur
    }

    /** Distanza (in pixel della mappa) dal bordo del soggetto, dentro; 0 fuori. Due passate (3-4). */
    fun insideDistance(mask: BooleanArray, n: Int): FloatArray {
        val d = FloatArray(n * n) { if (mask[it]) 1e9f else 0f }
        for (j in 0 until n) for (i in 0 until n) {
            val q = j * n + i; if (!mask[q]) continue
            var v = d[q]
            if (i > 0) v = min(v, d[q - 1] + 3) else v = min(v, 3f)
            if (j > 0) { v = min(v, d[q - n] + 3); if (i > 0) v = min(v, d[q - n - 1] + 4); if (i < n - 1) v = min(v, d[q - n + 1] + 4) } else v = min(v, 3f)
            d[q] = v
        }
        for (j in n - 1 downTo 0) for (i in n - 1 downTo 0) {
            val q = j * n + i; if (!mask[q]) continue
            var v = d[q]
            if (i < n - 1) v = min(v, d[q + 1] + 3) else v = min(v, 3f)
            if (j < n - 1) { v = min(v, d[q + n] + 3); if (i < n - 1) v = min(v, d[q + n + 1] + 4); if (i > 0) v = min(v, d[q + n - 1] + 4) } else v = min(v, 3f)
            d[q] = v
        }
        for (q in d.indices) d[q] /= 3f
        return d
    }

    fun blur(a: FloatArray, n: Int, rad: Int): FloatArray {
        if (rad <= 0) return a
        val t = FloatArray(a.size) { Float.NaN }; val o = FloatArray(a.size) { Float.NaN }
        for (j in 0 until n) for (i in 0 until n) {
            if (a[j * n + i].isNaN()) continue
            var s = 0f; var c = 0
            for (k in -rad..rad) { val ii = i + k; if (ii in 0 until n) { val v = a[j * n + ii]; if (!v.isNaN()) { s += v; c++ } } }
            t[j * n + i] = s / c
        }
        for (j in 0 until n) for (i in 0 until n) {
            if (a[j * n + i].isNaN()) continue
            var s = 0f; var c = 0
            for (k in -rad..rad) { val jj = j + k; if (jj in 0 until n) { val v = t[jj * n + i]; if (!v.isNaN()) { s += v; c++ } } }
            o[j * n + i] = s / c
        }
        return o
    }

    /** Copia simmetrica destra/sinistra attorno alla colonna «centre» (pixel della mappa): media dei due lati. */
    fun symmetrize(a: FloatArray, n: Int, centre: Float): FloatArray {
        val o = a.copyOf()
        for (j in 0 until n) for (i in 0 until n) {
            val q = j * n + i; if (a[q].isNaN()) continue
            val im = Math.round(2 * centre - i)
            if (im !in 0 until n) continue
            val m = a[j * n + im]; if (m.isNaN()) continue
            o[q] = (a[q] + m) / 2
        }
        return o
    }

    // ------------------------------------------------------------------ modello di libreria visto come la foto
    /**
     * Davanti e dietro del modello di libreria (già girato: chi scatta guarda da −Y, destra = +X, su = +Z) sulla
     * mappa, adattato al riquadro del soggetto della foto (box = u0, v0, u1, v1 in pixel dell'immagine preparata).
     * Le profondità escono in unità del volume (scala presa dal riquadro), a meno di uno spostamento costante.
     */
    fun libSurfaces(m: Mesh, box: FloatArray, view: View, ras: Raster): Pair<FloatArray, FloatArray> {
        val front = ras.nan(); val back = ras.nan()
        var x0 = Float.MAX_VALUE; var x1 = -Float.MAX_VALUE; var z0 = Float.MAX_VALUE; var z1 = -Float.MAX_VALUE
        for (v in 0 until m.vCount) {
            x0 = min(x0, m.pos[v * 3]); x1 = max(x1, m.pos[v * 3]); z0 = min(z0, m.pos[v * 3 + 2]); z1 = max(z1, m.pos[v * 3 + 2])
        }
        val su = (box[2] - box[0]) / max(1e-6f, x1 - x0); val sv = (box[3] - box[1]) / max(1e-6f, z1 - z0)
        val kd = (su + sv) / 2f * view.unit  // unità di libreria → unità del volume
        val nv = m.vCount
        val px = FloatArray(nv); val py = FloatArray(nv); val pd = FloatArray(nv)
        for (v in 0 until nv) {
            px[v] = (box[0] + (m.pos[v * 3] - x0) * su) * ras.sub - 0.5f
            py[v] = (box[1] + (z1 - m.pos[v * 3 + 2]) * sv) * ras.sub - 0.5f
            pd[v] = -m.pos[v * 3 + 1] * kd
        }
        for (t in 0 until m.tCount) {
            val a = m.idx[t * 3]; val b = m.idx[t * 3 + 1]; val c = m.idx[t * 3 + 2]
            val xa = floor(minOf(px[a], px[b], px[c])).toInt().coerceAtLeast(0); val xb = ceil(maxOf(px[a], px[b], px[c])).toInt().coerceAtMost(ras.n - 1)
            val ya = floor(minOf(py[a], py[b], py[c])).toInt().coerceAtLeast(0); val yb = ceil(maxOf(py[a], py[b], py[c])).toInt().coerceAtMost(ras.n - 1)
            val den = (py[b] - py[c]) * (px[a] - px[c]) + (px[c] - px[b]) * (py[a] - py[c])
            if (abs(den) < 1e-9f) continue
            for (y in ya..yb) for (x in xa..xb) {
                val fx = x.toFloat(); val fy = y.toFloat()
                val w0 = ((py[b] - py[c]) * (fx - px[c]) + (px[c] - px[b]) * (fy - py[c])) / den
                val w1 = ((py[c] - py[a]) * (fx - px[c]) + (px[a] - px[c]) * (fy - py[c])) / den
                val w2 = 1 - w0 - w1
                if (w0 < -1e-4f || w1 < -1e-4f || w2 < -1e-4f) continue
                val d = w0 * pd[a] + w1 * pd[b] + w2 * pd[c]
                val q = y * ras.n + x
                if (front[q].isNaN() || d > front[q]) front[q] = d
                if (back[q].isNaN() || d < back[q]) back[q] = d
            }
        }
        return front to back
    }

    /** Mediana di a − b dove ci sono tutti e due (per sovrapporre il davanti della libreria a quello del volume). */
    fun medianOffset(a: FloatArray, b: FloatArray, ok: BooleanArray): Float? {
        val d = ArrayList<Float>()
        for (q in a.indices) if (ok[q] && !a[q].isNaN() && !b[q].isNaN()) d.add(a[q] - b[q])
        if (d.size < 50) return null
        d.sort(); return d[d.size / 2]
    }

    // ------------------------------------------------------------------ deformazione
    /**
     * Spostamenti lungo la direzione di vista: sF per il davanti, sB per il dietro (unità del volume, + = verso chi
     * scatta), su una mappa. Un punto a profondità d, fra il dietro e il davanti della sua colonna, si sposta in modo
     * graduale: tutto sF sul davanti, tutto sB sul dietro, niente a metà.
     */
    class Warp(val view: View, val ras: Raster, val front: FloatArray, val back: FloatArray, val sF: FloatArray, val sB: FloatArray) {
        private val len = sqrt(view.dx * view.dx + view.dy * view.dy).coerceAtLeast(1e-6f)
        private val ux = view.dx / len; private val uy = view.dy / len

        /** Spostamento (unità del volume) del punto (x, y, z) lungo la direzione di vista. */
        fun disp(x: Float, y: Float, z: Float): Float {
            val u = view.u(x, y); val v = view.v(z)
            val f = ras.sample(front, u, v); if (f.isNaN()) return 0f
            val b = ras.sample(back, u, v); if (b.isNaN()) return 0f
            val d = view.depth(x, y)  // stesse unità di front/back (la direzione di PhotoColor è unitaria)
            val mid = (f + b) / 2; val half = max((f - b) / 2, 1e-6f)
            return if (d >= mid) {
                val s = ras.sample(sF, u, v); if (s.isNaN()) 0f else s * smooth((d - mid) / half)
            } else {
                val s = ras.sample(sB, u, v); if (s.isNaN()) 0f else s * smooth((mid - d) / half)
            }
        }

        /** Punti → punti «di partenza» nel volume originale (per interrogare il motore dopo la deformazione). */
        fun source(pts: FloatArray): FloatArray {
            val o = pts.copyOf()
            for (k in 0 until pts.size / 3) {
                val s = disp(pts[k * 3], pts[k * 3 + 1], pts[k * 3 + 2])
                if (s != 0f) { o[k * 3] -= s * ux; o[k * 3 + 1] -= s * uy }
            }
            return o
        }

        /**
         * Il volume deformato, sul posto: ogni cella prende il valore del suo punto di partenza. Lo spostamento è
         * orizzontale (la direzione di vista), quindi si lavora una fetta Z alla volta con una sola fetta di appoggio:
         * niente seconda copia del volume (a 513³ sarebbero 540 MB in più).
         */
        fun applyInPlace(field: FloatArray, n: Int, r: Float): FloatArray {
            val cell = 2f * r / (n - 1)
            val tmp = FloatArray(n * n)
            for (k in 0 until n) {
                val z = -r + k * cell
                System.arraycopy(field, n * n * k, tmp, 0, n * n)
                for (j in 0 until n) {
                    val y = -r + j * cell
                    for (i in 0 until n) {
                        val x = -r + i * cell
                        val s = disp(x, y, z)
                        if (abs(s) < cell * 0.02f) continue
                        field[i + n * (j + n * k)] = bilinear(tmp, n, (x - s * ux + r) / cell, (y - s * uy + r) / cell)
                    }
                }
            }
            return field
        }

        private fun smooth(t: Float): Float { val c = t.coerceIn(0f, 1f); return c * c * (3 - 2 * c) }
    }

    fun bilinear(f: FloatArray, n: Int, x: Float, y: Float): Float {
        val xc = x.coerceIn(0f, n - 1.001f); val yc = y.coerceIn(0f, n - 1.001f)
        val i = xc.toInt(); val j = yc.toInt(); val fx = xc - i; val fy = yc - j
        val a = f[i + n * j] * (1 - fx) + f[i + 1 + n * j] * fx
        val b = f[i + n * (j + 1)] * (1 - fx) + f[i + 1 + n * (j + 1)] * fx
        return a * (1 - fy) + b * fy
    }

    fun trilinear(f: FloatArray, n: Int, x: Float, y: Float, z: Float): Float {
        val xc = x.coerceIn(0f, n - 1.001f); val yc = y.coerceIn(0f, n - 1.001f); val zc = z.coerceIn(0f, n - 1.001f)
        val i = xc.toInt(); val j = yc.toInt(); val k = zc.toInt()
        val fx = xc - i; val fy = yc - j; val fz = zc - k
        fun g(a: Int, b: Int, c: Int) = f[(i + a) + n * ((j + b) + n * (k + c))]
        val c00 = g(0, 0, 0) * (1 - fx) + g(1, 0, 0) * fx; val c10 = g(0, 1, 0) * (1 - fx) + g(1, 1, 0) * fx
        val c01 = g(0, 0, 1) * (1 - fx) + g(1, 0, 1) * fx; val c11 = g(0, 1, 1) * (1 - fx) + g(1, 1, 1) * fx
        return (c00 * (1 - fy) + c10 * fy) * (1 - fz) + (c01 * (1 - fy) + c11 * fy) * fz
    }

    // ------------------------------------------------------------------ tutto insieme
    /** Una zona con un suo dettaglio (viso, mano): stima di profondità fine, peso, scala dai punti (facoltativa). */
    class Region(val name: String, val box: FloatArray /* u0, v0, u1, v1 nell'immagine preparata */,
                 val est: FloatArray /* sulla mappa, NaN fuori */, val weight: Float,
                 /** punti (u, v, profondità in unità del volume, grande = vicino) per la scala, o null */
                 val anchors: FloatArray? = null)

    /** Modello di libreria per il retro: già girato come la foto, peso secondo la fiducia, simmetrico sì/no. */
    class LibGuide(val mesh: Mesh, val weight: Float, val symmetricLR: Boolean, val name: String)

    /** stats: numeri per il rapporto di prova (accordo della profondità, zone usate, peso del retro…). */
    class Result(val warp: Warp?, val notes: List<String>, val stats: Map<String, Any> = emptyMap())

    /**
     * mask = soggetto nell'immagine preparata (size × size, 0..1), est = profondità stimata della foto intera sulla
     * mappa (NaN fuori) o null, regions = viso e mani, lib = retro dalla libreria o null.
     * wDepth = peso generale della profondità (0..1).
     */
    fun build(field: FloatArray, n: Int, thr: Float, r: Float, view: View, mask: FloatArray, ras: Raster,
              est: FloatArray?, wDepth: Float, regions: List<Region>, lib: LibGuide?): Result {
        val notes = ArrayList<String>()
        val stats = LinkedHashMap<String, Any>()
        val N = ras.n
        val m = BooleanArray(N * N) { q ->
            val u = ras.u(q % N); val v = ras.v(q / N)
            val ui = u.toInt().coerceIn(0, view.size - 1); val vi = v.toInt().coerceIn(0, view.size - 1)
            mask[vi * view.size + ui] > 0.5f
        }
        val (front, back) = surfaces(field, n, thr, r, view, ras)
        var covered = 0; for (q in m.indices) if (m[q] && !front[q].isNaN()) covered++
        stats["pixel_coperti"] = covered
        if (covered < 200) return Result(null, listOf("Guida della forma saltata: il volume non combacia con la foto."), stats)
        val dist = insideDistance(m, N)
        val edge = 6f * ras.sub  // zona di raccordo vicino al bordo della sagoma
        val thick = FloatArray(N * N) { q -> if (front[q].isNaN() || back[q].isNaN()) 0f else front[q] - back[q] }
        val sF = FloatArray(N * N) { Float.NaN }; val sB = FloatArray(N * N) { Float.NaN }

        // ---- davanti: profondità stimata
        var target: FloatArray? = null
        if (est != null && wDepth > 0f) {
            val good = eroded(m, N, 3 * ras.sub)
            val fit = fitDepth(front, est, good)
            if (fit == null) { notes.add("Profondità dalla foto non usata: non segue la forma del modello."); stats["profondita"] = "scartata" }
            else {
                stats["profondita_accordo"] = fit.corr; stats["profondita_pixel"] = fit.used
                val tr = trust(fit.corr)
                stats["profondita_fiducia"] = tr
                val t = FloatArray(N * N) { q -> if (m[q] && !est[q].isNaN()) fit.a * est[q] + fit.b else Float.NaN }
                // zone fini: stima ad alta risoluzione, scala dai punti se ci sono, altrimenti dalla stima generale
                // peso secondo la fiducia: una stima che segue poco il modello sposta poco
                val wmap = FloatArray(N * N) { wDepth * tr }
                for (rg in regions) {
                    val inside = BooleanArray(N * N) { q -> m[q] && !rg.est[q].isNaN() && !t[q].isNaN() }
                    val f2 = fitDepth(t, rg.est, inside) ?: run {
                        notes.add("${rg.name.replaceFirstChar { it.uppercase() }}: profondità fine non usata (non segue il modello).")
                        null
                    } ?: continue
                    val rtr = trust(f2.corr)
                    var a = f2.a; var b = f2.b
                    rg.anchors?.let { an ->
                        // scala del rilievo dai punti 3D (MediaPipe): pendenza della stima fine contro la loro profondità
                        val k = an.size / 3
                        var sx = 0.0; var sy = 0.0; var sxx = 0.0; var sxy = 0.0; var c = 0
                        for (p in 0 until k) {
                            val e = ras.sample(rg.est, an[p * 3], an[p * 3 + 1]); if (e.isNaN()) continue
                            val y = an[p * 3 + 2].toDouble()
                            sx += e; sy += y; sxx += e.toDouble() * e; sxy += e * y; c++
                        }
                        if (c >= 20) {
                            val vx = sxx / c - (sx / c) * (sx / c)
                            if (vx > 1e-12) {
                                val al = ((sxy / c - (sx / c) * (sy / c)) / vx).toFloat()
                                if (al > 0f && al in a * 0.4f..a * 2.5f) {
                                    // stessa media della stima generale nella zona, rilievo coi punti
                                    var me = 0.0; var mt = 0.0; var cc = 0
                                    for (q in inside.indices) if (inside[q]) { me += rg.est[q]; mt += t[q]; cc++ }
                                    a = al; b = (mt / cc - al * me / cc).toFloat()
                                    notes.add("${rg.name.replaceFirstChar { it.uppercase() }}: rilievo in scala coi ${k} punti di riferimento.")
                                }
                            }
                        }
                    }
                    val bw = (rg.box[2] - rg.box[0]).coerceAtLeast(1f) * ras.sub
                    val bh = (rg.box[3] - rg.box[1]).coerceAtLeast(1f) * ras.sub
                    val cu = (rg.box[0] + rg.box[2]) / 2 * ras.sub; val cv = (rg.box[1] + rg.box[3]) / 2 * ras.sub
                    for (q in t.indices) {
                        if (!inside[q]) continue
                        // peso pieno al centro della zona, raccordato verso il bordo (ellisse)
                        val du = (q % N - cu) / (bw / 2); val dv = (q / N - cv) / (bh / 2)
                        val e = (1f - sqrt(du * du + dv * dv)).coerceIn(0f, 0.35f) / 0.35f
                        if (e <= 0f) continue
                        t[q] = t[q] * (1 - e) + (a * rg.est[q] + b) * e
                        wmap[q] = wDepth * tr + (rg.weight * rtr - wDepth * tr) * e
                    }
                    notes.add("${rg.name.replaceFirstChar { it.uppercase() }}: dettaglio dalla foto ad alta risoluzione.")
                    stats["zona_${rg.name}"] = "accordo ${"%.2f".format(java.util.Locale.ROOT, f2.corr)}, scala ${"%.4f".format(java.util.Locale.ROOT, a)}"
                }
                target = t
                for (q in sF.indices) {
                    if (t[q].isNaN() || front[q].isNaN() || thick[q] <= 0f) continue
                    val fall = (dist[q] / edge).coerceIn(0f, 1f)
                    val lim = 0.2f * thick[q]
                    sF[q] = ((t[q] - front[q]) * wmap[q] * fall).coerceIn(-lim, lim)
                }
                // al massimo ~0,6 pixel di rilievo per pixel di larghezza: niente scalini né crepe
                limitSlope(sF, N, 0.6f * view.unit / ras.sub)
                notes.add("Davanti corretto con la profondità della foto (accordo ${(fit.corr * 100).toInt()}%).")
            }
        }

        // ---- dietro: libreria
        if (lib != null && lib.weight > 0f) {
            var u0 = Float.MAX_VALUE; var u1 = -1f; var v0 = Float.MAX_VALUE; var v1 = -1f
            for (q in m.indices) if (m[q]) { val u = ras.u(q % N); val v = ras.v(q / N); u0 = min(u0, u); u1 = max(u1, u); v0 = min(v0, v); v1 = max(v1, v) }
            val (lf, lb) = libSurfaces(lib.mesh, floatArrayOf(u0, v0, u1, v1), view, ras)
            val off = medianOffset(front, lf, m)
            if (off == null) notes.add("Retro dalla libreria non usato: il modello «${lib.name}» non si sovrappone alla foto.")
            else {
                var bt = FloatArray(N * N) { q -> if (lb[q].isNaN()) Float.NaN else lb[q] + off }
                if (lib.symmetricLR) bt = symmetrize(bt, N, ((u0 + u1) / 2) * ras.sub - 0.5f)
                bt = blur(bt, N, ras.sub)
                var used = 0
                for (q in sB.indices) {
                    if (!m[q] || bt[q].isNaN() || back[q].isNaN() || thick[q] <= 0f) continue
                    val fall = (dist[q] / edge).coerceIn(0f, 1f)
                    val lim = 0.15f * thick[q]
                    // il retro non deve passare davanti al davanti (spessore minimo 20% di quello del motore)
                    val tgt = min(bt[q], front[q] - 0.2f * thick[q])
                    sB[q] = ((tgt - back[q]) * lib.weight * fall).coerceIn(-lim, lim); used++
                }
                stats["retro_libreria"] = lib.name; stats["retro_peso"] = lib.weight; stats["retro_simmetria"] = lib.symmetricLR
                notes.add("Retro guidato dal modello di libreria «${lib.name}» (peso ${(lib.weight * 100).toInt()}%)" +
                    (if (lib.symmetricLR) ", simmetria destra/sinistra" else "") + ".")
                if (used == 0) notes.removeAt(notes.size - 1)
            }
        }
        // simmetria anche sul davanti, se il modello è simmetrico e la foto lo vede di fronte o di schiena
        if (lib != null && lib.symmetricLR && target != null) {
            var u0 = Float.MAX_VALUE; var u1 = -1f
            for (q in m.indices) if (m[q]) { val u = ras.u(q % N); u0 = min(u0, u); u1 = max(u1, u) }
            val s2 = symmetrize(sF, N, ((u0 + u1) / 2) * ras.sub - 0.5f)
            s2.copyInto(sF)
        }
        val any = sF.any { !it.isNaN() && it != 0f } || sB.any { !it.isNaN() && it != 0f }
        if (!any) return Result(null, notes, stats)
        limitSlope(sB, N, 0.6f * view.unit / ras.sub)
        return Result(Warp(view, ras, front, back, blur(sF, N, 1), blur(sB, N, 2 * ras.sub)), notes, stats)
    }

    // ------------------------------------------------------------------ dita: niente «palmo palmato»
    /**
     * Nella zona box (immagine preparata) toglie il volume che, visto dalla foto, cade fuori dal soggetto secondo la
     * maschera fine inside(u, v) (alta risoluzione: lo spazio fra le dita). Se toglierebbe più di maxFrac del volume
     * della zona, l'allineamento è sbagliato: non tocca niente e torna −1. Altrimenti torna le celle tolte.
     */
    fun carveRegion(field: FloatArray, n: Int, thr: Float, r: Float, view: View, box: FloatArray,
                    maxFrac: Float = 0.3f, inside: (Float, Float) -> Boolean): Int {
        val cell = 2f * r / (n - 1)
        val cut = ArrayList<Int>(); var tot = 0
        for (k in 0 until n) {
            val v = view.v(-r + k * cell); if (v < box[1] || v > box[3]) continue
            for (j in 0 until n) for (i in 0 until n) {
                val q = i + n * (j + n * k)
                if (field[q] <= thr) continue
                val u = view.u(-r + i * cell, -r + j * cell); if (u < box[0] || u > box[2]) continue
                tot++
                if (!inside(u, v)) cut.add(q)
            }
        }
        if (tot == 0 || cut.size > maxFrac * tot) return -1
        for (q in cut) field[q] = thr - 1f
        return cut.size
    }
}
