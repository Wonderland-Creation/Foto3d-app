package it.nik.foto3d.engine

import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * Allineamento di una foto al modello (Kotlin puro: lo usano l'app e il banco di prova sul PC, stesso codice).
 */
object PhotoAlign {
    /** [view] = la vista migliore (con inclinazione e prospettiva se servono); [flat] = la migliore con la fotocamera orizzontale e lontana. */
    class Cand(val view: ShapeGuide.View, val iou: Float, val flat: ShapeGuide.View = view, val flatIou: Float = iou)

    /**
     * Per ogni direzione di [angles] (passi di 45° attorno a Z, 0 = davanti): proiezione ortografica con UNA sola scala,
     * partenza dai lati del riquadro che non toccano il bordo della foto, poi ricerca di scala e spostamento che
     * massimizza l'IoU fra sagoma del modello ([world], xyz piatti) e maschera [mask] (size×size), contata solo dentro
     * la foto ([inPhoto]). Con [oneScale] niente riquadro su riquadro (scale diverse in larghezza e altezza). La ricerca fine si fa sulle 3 direzioni più promettenti. Lista vuota = maschera vuota.
     */
    fun candidates(size: Int, mask: FloatArray, inPhoto: (Float, Float) -> Boolean, world: FloatArray, angles: List<Int>, oneScale: Boolean = false,
                   tilt: Boolean = false): List<Cand> {
        val n = world.size / 3
        var u0 = size; var u1 = -1; var v0 = size; var v1 = -1
        for (v in 0 until size) for (u in 0 until size) if (mask[v * size + u] > 0.5f) {
            u0 = min(u0, u); u1 = max(u1, u); v0 = min(v0, v); v1 = max(v1, v)
        }
        if (u1 < 0) return emptyList()
        // lati del soggetto tagliati dal bordo della foto
        val vm = (v0 + v1) / 2f; val um = (u0 + u1) / 2f
        val cutL = !inPhoto(u0.toFloat(), vm); val cutR = !inPhoto(u1.toFloat(), vm)
        val cutT = !inPhoto(um, v0.toFloat()); val cutB = !inPhoto(um, v1.toFloat())
        // griglia di confronto: maschera e zona valida (dentro la foto)
        val g = 96
        val valid = BooleanArray(g * g) { inPhoto(((it % g) + 0.5f) * size / g, ((it / g) + 0.5f) * size / g) }
        val msk = BooleanArray(g * g) {
            mask[(((it / g) + 0.5f) * size / g).toInt() * size + (((it % g) + 0.5f) * size / g).toInt()] > 0.5f
        }
        // punti diradati per la ricerca (la sagoma a 96×96 non ha bisogno di tutti i 60 000)
        val stride = max(1, n / 6000)
        val m = (n + stride - 1) / stride
        val px = FloatArray(m); val py = FloatArray(m); val pz = FloatArray(m)
        for (k in 0 until m) { val v = k * stride; px[k] = world[v * 3]; py[k] = world[v * 3 + 1]; pz[k] = world[v * 3 + 2] }
        var zA = Float.MAX_VALUE; var zB = -Float.MAX_VALUE
        for (v in 0 until n) { zA = min(zA, world[v * 3 + 2]); zB = max(zB, world[v * 3 + 2]) }
        val hit = BooleanArray(g * g); val row = BooleanArray(g * g); val occ = BooleanArray(g * g)
        val hy0 = FloatArray(m)
        fun iouOf(au: Float, bu: Float, av: Float, bv: Float): Float {
            java.util.Arrays.fill(hit, false)
            val k0 = g.toFloat() / size
            for (k in 0 until m) {
                val gu = ((au * hy0[k] + bu) * k0).toInt(); val gv = ((av * pz[k] + bv) * k0).toInt()
                if (gu in 0 until g && gv in 0 until g) hit[gv * g + gu] = true
            }
            close(hit, row, occ, g)
            var inter = 0; var uni = 0
            for (c in 0 until g * g) { if (!valid[c]) continue
                val mm = msk[c]; val o = occ[c]; if (mm && o) inter++; if (mm || o) uni++ }
            return inter.toFloat() / max(1, uni)
        }
        class Dir(val dx: Float, val dy: Float, val hx: Float, val hy: Float, val yA: Float, val yB: Float, var c: Cand)
        val dirs = ArrayList<Dir>()
        for (a in angles) {
            val t = a * Math.PI.toFloat() / 4
            val dx = cos(t); val dy = sin(t); val hx = -sin(t); val hy = cos(t)
            var yA = Float.MAX_VALUE; var yB = -Float.MAX_VALUE
            for (v in 0 until n) { val y = world[v * 3] * hx + world[v * 3 + 1] * hy; yA = min(yA, y); yB = max(yB, y) }
            for (k in 0 until m) hy0[k] = px[k] * hx + py[k] * hy
            // allineamento vecchio (riquadro su riquadro, scale separate): resta come candidato
            val auO = (u1 - u0) / max(1e-6f, yB - yA); val buO = u0 - auO * yA
            val avO = -(v1 - v0) / max(1e-6f, zB - zA); val bvO = v0 - avO * zB
            val q = if (oneScale) -1f else iouOf(auO, buO, avO, bvO)
            dirs.add(Dir(dx, dy, hx, hy, yA, yB, Cand(ShapeGuide.View(dx, dy, hx, hy, auO, buO, avO, bvO, size), q)))
        }
        // ricerca a scala unica solo sulle 3 direzioni più promettenti (il telefono non deve aspettare)
        for (d in dirs.sortedByDescending { it.c.iou }.take(3)) {
            val yA = d.yA; val yB = d.yB
            for (k in 0 until m) hy0[k] = px[k] * d.hx + py[k] * d.hy
            // partenza a scala unica dai lati non tagliati
            val sw = (u1 - u0) / max(1e-6f, yB - yA); val sh = (v1 - v0) / max(1e-6f, zB - zA)
            val hOk = !cutL && !cutR; val vOk = !cutT && !cutB
            val s0 = when { hOk && vOk -> kotlin.math.sqrt(sw * sh); hOk -> sw; vOk -> sh; else -> max(sw, sh) }
            fun buFor(s: Float) = when { !cutL -> u0 - s * yA; !cutR -> u1 - s * yB; else -> (u0 + u1) / 2f - s * (yA + yB) / 2f }
            fun bvFor(s: Float) = when { !cutT -> v0 + s * zB; !cutB -> v1 + s * zA; else -> (v0 + v1) / 2f + s * (zA + zB) / 2f }
            // con un lato tagliato la parte visibile è più piccola dell'oggetto: la scala vera può essere più grande
            val sLo = if (hOk || vOk) 0.85f else 0.95f; val sHi = if (hOk && vOk) 1.18f else 1.5f
            var bi = -1f; var sC = s0; var buC = buFor(s0); var bvC = bvFor(s0)
            for (si in 0..6) { val s = s0 * (sLo + (sHi - sLo) * si / 6f)
                for (iu in -3..3) for (iv in -3..3) {
                    val bu = buFor(s) + iu * 0.025f * size; val bv = bvFor(s) + iv * 0.025f * size
                    val q = iouOf(s, bu, -s, bv)
                    if (q > bi) { bi = q; sC = s; buC = bu; bvC = bv }
                } }
            // rifinitura: a scala diversa lo spostamento si riferisce al centro del modello, non all'origine
            val cu = (yA + yB) / 2f; val cz = (zA + zB) / 2f
            var fs = sC; var fbu = buC; var fbv = bvC
            for (si in -1..1) { val s = sC * (1f + 0.02f * si)
                val bu0 = buC + (sC - s) * cu; val bv0 = bvC - (sC - s) * cz
                for (iu in -2..2) for (iv in -2..2) {
                    val bu = bu0 + iu * 0.0075f * size; val bv = bv0 + iv * 0.0075f * size
                    val q = iouOf(s, bu, -s, bv)
                    if (q > bi) { bi = q; fs = s; fbu = bu; fbv = bv }
                } }
            if (bi > d.c.iou) d.c = Cand(ShapeGuide.View(d.dx, d.dy, d.hx, d.hy, fs, fbu, -fs, fbv, size), bi)
        }
        // ultimo passo, solo dove serve: a 256×256 con tutti i punti, fino al pixel. Da qui dipendono colori e rilievo: un errore
        // dell'1% sposta un occhio di mezzo millimetro
        val best = dirs.maxOf { it.c.iou }
        val fine = Fine(size, mask, inPhoto, world)
        for (d in dirs) if (d.c.iou >= best - 0.05f) d.c = fine.flat(d.c)
        if (!tilt) return dirs.map { it.c }
        // una foto vera è quasi sempre un po' dall'alto e da vicino, e il motore a volte inclina il pezzo: si cercano anche giro,
        // inclinazione e distanza della fotocamera (solo per le direzioni in gara)
        val top = dirs.maxOf { it.c.iou }
        for (d in dirs.sortedByDescending { it.c.iou }.take(4)) if (d.c.iou >= top - 0.10f) d.c = fine.tilted(d.c, s0(d.yA, d.yB, zA, zB, u0, u1, v0, v1))
        return dirs.map { it.c }
    }

    /** Scala unica di partenza dal riquadro del soggetto. */
    private fun s0(yA: Float, yB: Float, zA: Float, zB: Float, u0: Int, u1: Int, v0: Int, v1: Int): Float =
        kotlin.math.sqrt((u1 - u0) / max(1e-6f, yB - yA) * (v1 - v0) / max(1e-6f, zB - zA))

    /** Sagoma dai punti: allargata di una cella per chiudere i buchini fra un punto e l'altro, poi ristretta di una (se no è più grande del vero e la scala esce più piccola). */
    private fun close(hit: BooleanArray, tmp: BooleanArray, occ: BooleanArray, g: Int) {
        for (y in 0 until g) for (x in 0 until g) { val i = y * g + x
            tmp[i] = hit[i] || (x > 0 && hit[i - 1]) || (x < g - 1 && hit[i + 1]) }
        for (y in 0 until g) for (x in 0 until g) { val i = y * g + x
            occ[i] = tmp[i] || (y > 0 && tmp[i - g]) || (y < g - 1 && tmp[i + g]) }
        for (y in 0 until g) for (x in 0 until g) { val i = y * g + x
            tmp[i] = occ[i] && (x == 0 || occ[i - 1]) && (x == g - 1 || occ[i + 1]) }
        for (y in 0 until g) for (x in 0 until g) { val i = y * g + x
            occ[i] = tmp[i] && (y == 0 || tmp[i - g]) && (y == g - 1 || tmp[i + g]) }
        for (i in 0 until g * g) if (hit[i]) occ[i] = true
    }

    /** Ricerca fine della vista (256×256 con almeno 55 000 punti): discesa a passi sempre più piccoli sull'area in comune fra le due sagome. */
    private class Fine(val size: Int, mask: FloatArray, inPhoto: (Float, Float) -> Boolean, val world: FloatArray) {
        private val n = world.size / 3
        private val g = (1.1f * kotlin.math.sqrt(n.toFloat())).toInt().coerceIn(96, 256)   // con pochi punti una griglia fitta avrebbe buchi
        private val k0 = g.toFloat() / size
        private val valid = BooleanArray(g * g) { inPhoto(((it % g) + 0.5f) * size / g, ((it / g) + 0.5f) * size / g) }
        private val msk = BooleanArray(g * g) { mask[(((it / g) + 0.5f) * size / g).toInt() * size + (((it % g) + 0.5f) * size / g).toInt()] > 0.5f }
        private val hit = BooleanArray(g * g); private val tmp = BooleanArray(g * g); private val occ = BooleanArray(g * g)
        private val pt = world.copyOf()

        fun iou(v: ShapeGuide.View): Float {
            java.util.Arrays.fill(hit, false)
            v.toView(world, pt)
            for (q in 0 until n) {
                val gu = (v.u(pt[q * 3], pt[q * 3 + 1]) * k0).toInt(); val gv = (v.v(pt[q * 3 + 2]) * k0).toInt()
                if (gu in 0 until g && gv in 0 until g) hit[gv * g + gu] = true
            }
            close(hit, tmp, occ, g)
            var inter = 0; var uni = 0
            for (c in 0 until g * g) { if (!valid[c]) continue; if (msk[c] && occ[c]) inter++; if (msk[c] || occ[c]) uni++ }
            return if (uni == 0) 0f else inter.toFloat() / uni
        }

        /** [p]: 0 scala (fattore), 1-2 spostamento in pixel, 3 giro, 4 inclinazione (radianti), 5 vicinanza. */
        private fun make(v: ShapeGuide.View, p: FloatArray): ShapeGuide.View {
            val c = cos(p[3]); val s = sin(p[3])
            return ShapeGuide.View(v.dx * c - v.dy * s, v.dx * s + v.dy * c, v.hx * c - v.hy * s, v.hx * s + v.hy * c,
                v.au * p[0], v.bu + p[1], v.av * p[0], v.bv + p[2], size, p[4], p[5])
        }

        /** Giro, inclinazione e vicinanza costano un poco: a parità di sagoma si resta sulla vista semplice. */
        private fun value(v: ShapeGuide.View, p: FloatArray): Float {
            val w = make(v, p)
            return iou(w) - 0.02f * (kotlin.math.abs(p[3]) + kotlin.math.abs(p[4]) + p[5]) + (extra?.invoke(w) ?: 0f)
        }

        private fun search(v: ShapeGuide.View, p: FloatArray, use: Int, rounds: Int, step: FloatArray = floatArrayOf(0.02f, 0.012f * size, 0.012f * size, 0.12f, 0.12f, 0.1f)): Float {
            var b = value(v, p)
            repeat(rounds) {
                var again = true; var turns = 0
                while (again && turns++ < 6) {
                    again = false
                    for (a in 0 until use) for (s in floatArrayOf(-1f, 1f)) {
                        val old = p[a]; p[a] = old + s * step[a]
                        if (kotlin.math.abs(p[3]) > MAX_TURN || p[4] > MAX_UP || p[4] < -MAX_DOWN || p[5] < 0f || p[5] > MAX_NEAR) { p[a] = old; continue }
                        val q = value(v, p)
                        if (q > b) { b = q; again = true } else p[a] = old
                    }
                }
                for (a in step.indices) step[a] *= 0.5f
            }
            return b
        }

        /**
         * Rifinisce le viste [l] con le normali della rete e torna la migliore: la prima è quella scelta dalla sagoma, un'altra la
         * scalza solo se vince di [SWITCH]. La sagoma da sola non distingue un davanti da un dietro, o una testa girata di 45°
         * quando la foto la taglia a metà; le superfici viste sì.
         */
        fun withNormals(l: List<Cand>, mask: FloatArray, nor: FloatArray, nm: NormalMap, toPhoto: (Float, Float, FloatArray) -> Unit, weight: Float): Cand {
            val gd = 128; val kd = gd.toFloat() / size
            val zb = FloatArray(gd * gd); val cell = IntArray(n); val dep = FloatArray(n)
            var nn = nor; val s = FloatArray(3); val xy = FloatArray(2)
            var perm = intArrayOf(0, 1, 2); var sgn = floatArrayOf(1f, 1f, 1f)
            /** Intesa media fra normali del pezzo e della foto nei punti visti; [cross] riempito con le somme incrociate (serve per gli assi). */
            fun agree(v: ShapeGuide.View, cross: DoubleArray?): Float {
                v.toView(world, pt); nn = v.turn(nor)
                zb.fill(-Float.MAX_VALUE)
                for (q in 0 until n) {
                    val gu = (v.u(pt[q * 3], pt[q * 3 + 1]) * kd).toInt(); val gv = (v.v(pt[q * 3 + 2]) * kd).toInt()
                    dep[q] = v.depth(pt[q * 3], pt[q * 3 + 1])
                    cell[q] = if (gu in 0 until gd && gv in 0 until gd) gv * gd + gu else -1
                    if (cell[q] >= 0 && dep[q] > zb[cell[q]]) zb[cell[q]] = dep[q]
                }
                var sum = 0.0; var wt = 0.0
                for (q in 0 until n) {
                    val e = cell[q]; if (e < 0 || dep[q] < zb[e] - 0.04f) continue
                    val nd = nn[q * 3] * v.dx + nn[q * 3 + 1] * v.dy
                    if (nd < 0.15f) continue
                    val u = v.u(pt[q * 3], pt[q * 3 + 1]); val w = v.v(pt[q * 3 + 2])
                    if (mask[w.toInt().coerceIn(0, size - 1) * size + u.toInt().coerceIn(0, size - 1)] < 0.9f) continue
                    toPhoto(u, w, xy)
                    if (!nm.sample(xy[0], xy[1], s)) continue
                    val a0 = (if (v.au >= 0f) 1f else -1f) * (nn[q * 3] * v.hx + nn[q * 3 + 1] * v.hy); val a1 = (if (v.av >= 0f) 1f else -1f) * nn[q * 3 + 2]
                    if (cross != null) for (i in 0..2) { cross[i] += (a0 * s[i]).toDouble(); cross[3 + i] += (a1 * s[i]).toDouble(); cross[6 + i] += (nd * s[i]).toDouble() }
                    val g = nd * (a0 * sgn[0] * s[perm[0]] + a1 * sgn[1] * s[perm[1]] + nd * sgn[2] * s[perm[2]])
                    sum += g; wt += nd
                }
                return if (wt < 200) 0f else (sum / wt).toFloat()
            }
            // assi della rete: non sono noti a priori, ma sono gli stessi per tutte le viste. Li dà quella che va più d'accordo
            var top = -1f; var tp = perm; var ts = sgn
            for (c in l) {
                val cr = DoubleArray(9); agree(c.view, cr)
                var bs = -1.0
                for (p in listOf(intArrayOf(0, 1, 2), intArrayOf(0, 2, 1), intArrayOf(1, 0, 2), intArrayOf(1, 2, 0), intArrayOf(2, 0, 1), intArrayOf(2, 1, 0))) {
                    val t = kotlin.math.abs(cr[p[0]]) + kotlin.math.abs(cr[3 + p[1]]) + kotlin.math.abs(cr[6 + p[2]])
                    if (t > bs) { bs = t; perm = p; sgn = FloatArray(3) { if (cr[it * 3 + p[it]] < 0) -1f else 1f } }
                }
                val a = agree(c.view, null)
                if (a > top) { top = a; tp = perm; ts = sgn }
            }
            perm = tp; sgn = ts
            if (top < 0.5f) return l[0]
            extra = { v -> weight * agree(v, null) }
            var best = l[0]; var bv = 0f
            for ((k, c) in l.withIndex()) {
                var from = c.view; var p = floatArrayOf(1f, 0f, 0f, 0f, from.pitch, from.persp)
                val before = value(from, p)
                var after = search(from, p, 6, 6, floatArrayOf(0.01f, 3f, 3f, 0.08f, 0.08f, 0.06f))
                // arrivata in fondo alla corsa del giro: si riparte da lì (soggetto tagliato, sagoma che non dice da che lato si guarda)
                var more = 3
                while (more-- > 0 && kotlin.math.abs(p[3]) > 0.7f * MAX_TURN) {
                    from = make(from, p); p = floatArrayOf(1f, 0f, 0f, 0f, from.pitch, from.persp)
                    after = search(from, p, 6, 6, floatArrayOf(0.01f, 3f, 3f, 0.08f, 0.08f, 0.06f))
                }
                if (k > 0 && after < bv + SWITCH) continue
                val v = make(from, p); bv = after
                best = if (after > before) Cand(v, iou(v), c.flat, c.flatIou) else c
            }
            extra = null
            return best
        }

        private var extra: ((ShapeGuide.View) -> Float)? = null

        fun flat(c: Cand): Cand {
            val p = floatArrayOf(1f, 0f, 0f, 0f, 0f, 0f)
            search(c.view, p, 3, 5)
            val v = make(c.view, p); val q = iou(v)
            return if (q > 0f) Cand(v, q) else c
        }

        fun tilted(c: Cand, scale: Float): Cand {
            // scale diverse in larghezza e altezza sono un ripiego: con la fotocamera inclinata la scala è una sola
            val f = c.view
            val one = if (kotlin.math.abs(kotlin.math.abs(f.av) - f.au) < 1e-3f * f.au) f else {
                var hA = Float.MAX_VALUE; var hB = -Float.MAX_VALUE; var zA = Float.MAX_VALUE; var zB = -Float.MAX_VALUE
                for (q in 0 until n) { val h = world[q * 3] * f.hx + world[q * 3 + 1] * f.hy; hA = min(hA, h); hB = max(hB, h); zA = min(zA, world[q * 3 + 2]); zB = max(zB, world[q * 3 + 2]) }
                val ch = (hA + hB) / 2f; val cz = (zA + zB) / 2f
                ShapeGuide.View(f.dx, f.dy, f.hx, f.hy, scale, f.au * ch + f.bu - scale * ch, -scale, f.av * cz + f.bv + scale * cz, size)
            }
            var best = c.view; var bv = c.iou
            for (up in STARTS) {
                val p = floatArrayOf(1f, 0f, 0f, 0f, up, 0f)
                val q = search(one, p, 6, 5)
                if (q > bv + (if (best === c.view) 0.004f else 0f)) { bv = q; best = make(one, p) }
            }
            return if (best === c.view) c else Cand(best, iou(best), c.view, c.iou)
        }
    }

    /**
     * Ultima rifinitura con le normali della rete: la sagoma da sola dice poco su quanto il pezzo è inclinato, le superfici
     * viste sì. [list] = la vista scelta dalla sagoma e, dopo, le altre in gara (vedi [rivals]); [world], [nor] = punti e normali
     * della superficie; [weight] = quanto contano le normali rispetto alla sagoma. Se le normali non vanno d'accordo col pezzo,
     * o non migliora, torna la prima.
     */
    fun refine(list: List<Cand>, mask: FloatArray, inPhoto: (Float, Float) -> Boolean, world: FloatArray, nor: FloatArray, nm: NormalMap,
               toPhoto: (Float, Float, FloatArray) -> Unit, weight: Float = 3f): Cand =
        Fine(list[0].view.size, mask, inPhoto, world).withNormals(list, mask, nor, nm, toPhoto, weight)

    /** La scelta [first] seguita dalle altre direzioni che la sagoma non esclude (al massimo tre). */
    fun rivals(first: Cand, all: List<Cand>): List<Cand> =
        listOf(first) + all.filter { it !== first && it.iou >= first.iou - 0.12f }.sortedByDescending { it.iou }.take(3)

    private const val SWITCH = 0.05f      // di quanto un'altra direzione deve vincere per scalzare quella della sagoma
    private const val MAX_TURN = 0.45f    // radianti: di più è un'altra delle 8 direzioni
    private const val MAX_UP = 0.8f       // fotocamera dall'alto
    private const val MAX_DOWN = 0.45f    // dal basso (o pezzo inclinato in avanti dal motore)
    private const val MAX_NEAR = 0.5f     // foto da non meno di due «mezze altezze»
    private val STARTS = floatArrayOf(0f, 0.26f, -0.2f)

    /** Una foto pronta per lavorare sulla forma: vista sul modello, maschera e zona dentro la foto. */
    class Shot(val view: ShapeGuide.View, val mask: FloatArray, val inPhoto: (Float, Float) -> Boolean)

    /**
     * Sagoma fedele: toglie dal volume quello che, visto dalle foto [shots], cadrebbe fuori dal soggetto (con un margine
     * per l'errore di prospettiva). Non aggiunge volume, toglie solo. Ritorna le celle tolte.
     */
    fun carve(field: FloatArray, n: Int, thr: Float, r: Float, marginPx: Int, shots: List<Shot>): Int {
        val cell = 2f * r / (n - 1)
        var removed = 0
        for (sh in shots) {
            val f = sh.view; val size = f.size
            // maschera allargata di marginPx (massimo locale separabile)
            val m0 = BooleanArray(size * size) { sh.mask[it] > 0.3f }
            val tmp = BooleanArray(size * size); val dil = BooleanArray(size * size)
            for (v in 0 until size) for (u in 0 until size) {
                var any = false
                for (k in -marginPx..marginPx) { val uu = u + k; if (uu in 0 until size && m0[v * size + uu]) { any = true; break } }
                tmp[v * size + u] = any
            }
            for (v in 0 until size) for (u in 0 until size) {
                var any = false
                for (k in -marginPx..marginPx) { val vv = v + k; if (vv in 0 until size && tmp[vv * size + u]) { any = true; break } }
                dil[v * size + u] = any
            }
            val row = FloatArray(n * 3); val seen = FloatArray(n * 3)
            for (k in 0 until n) for (j in 0 until n) {
                for (i in 0 until n) { row[i * 3] = -r + i * cell; row[i * 3 + 1] = -r + j * cell; row[i * 3 + 2] = -r + k * cell }
                f.toView(row, seen)
                for (i in 0 until n) {
                    val q = i + n * (j + n * k)
                    if (field[q] <= thr) continue
                    val uf = f.u(seen[i * 3], seen[i * 3 + 1]); val vf = f.v(seen[i * 3 + 2]); val u = uf.toInt(); val vv = vf.toInt()
                    val inside = u in 0 until size && vv in 0 until size && dil[vv * size + u]
                    // fuori dalla foto (soggetto tagliato dal bordo) non si sa niente: si lascia com'è
                    if (!inside && sh.inPhoto(uf, vf)) { field[q] = thr - 1f; removed++ }
                }
            }
        }
        return removed
    }

    /** Profondità corretta con una foto di lato: allungamento lungo la direzione della foto principale e quanto combacia. */
    class Depth(val scale: Float, val before: Float, val after: Float, val dir: Int)

    /**
     * Da una foto sola il motore non può sapere quanto è profondo il soggetto: se lo inventa. Una foto di lato lo dice.
     * Si provano allungamenti da 0,7 a 1,45 lungo la direzione della principale ([dx], [dy]) e si tiene quello con cui la
     * sagoma di lato combacia meglio. null = la foto non è di lato, è tagliata, o non migliora abbastanza da fidarsi.
     * [angles] = direzioni da provare (passi di 45°).
     */
    fun depthFromSide(size: Int, mask: FloatArray, inPhoto: (Float, Float) -> Boolean, world: FloatArray, dx: Float, dy: Float,
                      angles: List<Int>): Depth? {
        val n = world.size / 3
        val dl = kotlin.math.sqrt(dx * dx + dy * dy).coerceAtLeast(1e-6f); val ex = dx / dl; val ey = dy / dl
        // solo viste a 90° dalla principale: di tre quarti larghezza e profondità si mescolano
        val side = angles.filter { val t = it * Math.PI.toFloat() / 4; kotlin.math.abs(cos(t) * ex + sin(t) * ey) < 0.1f }
        if (side.isEmpty() || n < 100) return null
        val stride = max(1, n / 8000); val m = (n + stride - 1) / stride
        val sub = FloatArray(m * 3) { world[(it / 3) * stride * 3 + it % 3] }
        var lo = Float.MAX_VALUE; var hi = -Float.MAX_VALUE
        for (k in 0 until m) { val d = sub[k * 3] * ex + sub[k * 3 + 1] * ey; lo = min(lo, d); hi = max(hi, d) }
        val mid = (lo + hi) / 2
        fun iou(s: Float, a: List<Int>): Cand? {
            val w = FloatArray(m * 3) { sub[it] }
            for (k in 0 until m) { val d = sub[k * 3] * ex + sub[k * 3 + 1] * ey - mid; w[k * 3] += d * (s - 1) * ex; w[k * 3 + 1] += d * (s - 1) * ey }
            return candidates(size, mask, inPhoto, w, a, oneScale = true).maxByOrNull { it.iou }
        }
        val b0 = side.mapNotNull { a -> iou(1f, listOf(a))?.let { a to it.iou } }.maxByOrNull { it.second } ?: return null
        var best = 1f; var top = b0.second; var dir = b0.first
        for (a in side) { var s = 0.7f; while (s <= 1.451f) { val q = iou(s, listOf(a))?.iou ?: 0f; if (q > top + 1e-4f) { top = q; best = s; dir = a }; s += 0.05f } }
        for (q in listOf(best - 0.025f, best + 0.025f)) { val z = iou(q, listOf(dir))?.iou ?: 0f; if (z > top) { top = z; best = q } }
        return if (top >= 0.8f && top - b0.second >= 0.015f) Depth(best, b0.second, top, dir) else null
    }

    /**
     * Allungamento [scale] attorno al centro del modello ([world] = punti della superficie), senza uscire dal cubo ±[r]: torna la
     * funzione dei punti di partenza (vedi [unstretch]), o null se non ci sta o se non cambia niente.
     */
    fun stretch(world: FloatArray, r: Float, dx: Float, dy: Float, scale: Float): ((FloatArray) -> FloatArray)? {
        val dl = kotlin.math.sqrt(dx * dx + dy * dy).coerceAtLeast(1e-6f)
        var lo = Float.MAX_VALUE; var hi = -Float.MAX_VALUE
        for (k in 0 until world.size / 3) { val d = (world[k * 3] * dx + world[k * 3 + 1] * dy) / dl; lo = min(lo, d); hi = max(hi, d) }
        if (hi <= lo) return null
        val mid = (lo + hi) / 2
        val s = min(scale, (0.97f * r - kotlin.math.abs(mid)) / ((hi - lo) / 2))
        return if (kotlin.math.abs(s - 1f) < 0.02f || s < 0.5f) null else unstretch(dx, dy, mid, s)
    }

    /** Punto del volume di partenza che finisce in p dopo l'allungamento [scale] lungo (dx, dy) attorno a [mid]. */
    fun unstretch(dx: Float, dy: Float, mid: Float, scale: Float): (FloatArray) -> FloatArray {
        val dl = kotlin.math.sqrt(dx * dx + dy * dy).coerceAtLeast(1e-6f); val ex = dx / dl; val ey = dy / dl
        return { p -> FloatArray(p.size).also { o ->
            for (k in 0 until p.size / 3) {
                val d = p[k * 3] * ex + p[k * 3 + 1] * ey - mid; val t = d * (1f / scale - 1f)
                o[k * 3] = p[k * 3] + t * ex; o[k * 3 + 1] = p[k * 3 + 1] + t * ey; o[k * 3 + 2] = p[k * 3 + 2]
            }
        } }
    }

    /** Il volume letto nei punti spostati da [source] (trilineare); fuori dal cubo vale il bordo. */
    fun resample(g: FloatArray, n: Int, r: Float, source: (FloatArray) -> FloatArray): FloatArray {
        val out = FloatArray(g.size); val cell = 2f * r / (n - 1)
        val row = FloatArray(n * 3)
        for (k in 0 until n) for (j in 0 until n) {
            for (i in 0 until n) { row[i * 3] = -r + i * cell; row[i * 3 + 1] = -r + j * cell; row[i * 3 + 2] = -r + k * cell }
            val s = source(row)
            for (i in 0 until n) {
                val x = ((s[i * 3] + r) / cell).coerceIn(0f, n - 1.001f); val y = ((s[i * 3 + 1] + r) / cell).coerceIn(0f, n - 1.001f); val z = ((s[i * 3 + 2] + r) / cell).coerceIn(0f, n - 1.001f)
                val a = x.toInt(); val b = y.toInt(); val c = z.toInt(); val fx = x - a; val fy = y - b; val fz = z - c
                val q = a + n * (b + n * c)
                fun e(o: Int) = g[o] * (1 - fx) + g[o + 1] * fx
                out[i + n * (j + n * k)] = (e(q) * (1 - fy) + e(q + n) * fy) * (1 - fz) + (e(q + n * n) * (1 - fy) + e(q + n * n + n) * fy) * fz
            }
        }
        return out
    }
}
