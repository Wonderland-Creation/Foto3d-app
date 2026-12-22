package it.nik.foto3d.engine

import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * Allineamento di una foto al modello (Kotlin puro: lo usano l'app e il banco di prova sul PC, stesso codice).
 */
object PhotoAlign {
    class Cand(val view: ShapeGuide.View, val iou: Float)

    /**
     * Per ogni direzione di [angles] (passi di 45° attorno a Z, 0 = davanti): proiezione ortografica con UNA sola scala,
     * partenza dai lati del riquadro che non toccano il bordo della foto, poi ricerca di scala e spostamento che
     * massimizza l'IoU fra sagoma del modello ([world], xyz piatti) e maschera [mask] (size×size), contata solo dentro
     * la foto ([inPhoto]). Con [oneScale] niente riquadro su riquadro (scale diverse in larghezza e altezza). La ricerca fine si fa sulle 3 direzioni più promettenti. Lista vuota = maschera vuota.
     */
    fun candidates(size: Int, mask: FloatArray, inPhoto: (Float, Float) -> Boolean, world: FloatArray, angles: List<Int>, oneScale: Boolean = false): List<Cand> {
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
            // sagoma allargata di una cella (come prima, ma separabile: molto più veloce)
            for (y in 0 until g) for (x in 0 until g) { val i = y * g + x
                row[i] = hit[i] || (x > 0 && hit[i - 1]) || (x < g - 1 && hit[i + 1]) }
            for (y in 0 until g) for (x in 0 until g) { val i = y * g + x
                occ[i] = row[i] || (y > 0 && row[i - g]) || (y < g - 1 && row[i + g]) }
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
        return dirs.map { it.c }
    }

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
            for (k in 0 until n) { val vv = f.v(-r + k * cell).toInt()
                for (j in 0 until n) { val y = -r + j * cell
                    for (i in 0 until n) {
                        val q = i + n * (j + n * k)
                        if (field[q] <= thr) continue
                        val uf = f.u(-r + i * cell, y); val u = uf.toInt()
                        val inside = u in 0 until size && vv in 0 until size && dil[vv * size + u]
                        // fuori dalla foto (soggetto tagliato dal bordo) non si sa niente: si lascia com'è
                        if (!inside && sh.inPhoto(uf, f.v(-r + k * cell))) { field[q] = thr - 1f; removed++ }
                    } } }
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
