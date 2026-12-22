package it.nik.foto3d.engine

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Quanto un modello FINITO somiglia alla foto (Kotlin puro: lo usano l'app e il banco di prova).
 *
 * Il modello si disegna come lo vede la foto (stessa vista ortografica dell'allineamento) con la mappa di profondità, e
 * si confronta pixel per pixel:
 *  - sagoma: area in comune fra la sagoma del modello e quella della foto (IoU), a [G]×[G];
 *  - normali: quanto le superfici guardano dalla parte che la rete legge nella foto. Separate in due bande:
 *      forma    = parte lenta (sfocata): fronte, guance, pancia, pieghe grandi;
 *      dettaglio = parte veloce: occhi, bocca, incisioni. Concordanza (Lin), quindi conta anche la misura giusta: rilievo
 *                  assente o esagerato perdono tutti e due.
 */
object PhotoMeasure {
    const val G = 256

    /** Il modello visto dalla foto: per pixel la normale (assi della foto: destra, giù, verso chi scatta), NaN = vuoto. */
    class Drawn(val hit: BooleanArray, val n: FloatArray)

    class Result(val iou: Float, val shape: Float?, val detail: Float?, val pixels: Int)

    /** Disegna la mesh ([model] xyz piatti in coordinate del modello, [idx] triangoli) come la vede la foto [f]. */
    fun draw(model: FloatArray, idx: IntArray, f: ShapeGuide.View): Drawn {
        val world = f.toView(model)
        val nv = world.size / 3
        val k = G.toFloat() / f.size
        val hl = sqrt(f.hx * f.hx + f.hy * f.hy).coerceAtLeast(1e-6f); val dl = sqrt(f.dx * f.dx + f.dy * f.dy).coerceAtLeast(1e-6f)
        val su = if (f.au >= 0f) 1f else -1f; val sv = if (f.av >= 0f) 1f else -1f
        // vertici in pixel e profondità; normali morbide negli assi della foto
        val px = FloatArray(nv); val py = FloatArray(nv); val pz = FloatArray(nv)
        for (v in 0 until nv) {
            px[v] = f.u(world[v * 3], world[v * 3 + 1]) * k; py[v] = f.v(world[v * 3 + 2]) * k; pz[v] = f.depth(world[v * 3], world[v * 3 + 1])
        }
        // le normali si prendono dal modello com'è (la prospettiva deforma i triangoli) e si girano come la fotocamera
        val n0 = FloatArray(nv * 3)
        for (t in 0 until idx.size / 3) {
            val a = idx[t * 3]; val b = idx[t * 3 + 1]; val c = idx[t * 3 + 2]
            val e1x = model[b * 3] - model[a * 3]; val e1y = model[b * 3 + 1] - model[a * 3 + 1]; val e1z = model[b * 3 + 2] - model[a * 3 + 2]
            val e2x = model[c * 3] - model[a * 3]; val e2y = model[c * 3 + 1] - model[a * 3 + 1]; val e2z = model[c * 3 + 2] - model[a * 3 + 2]
            val nx = e1y * e2z - e1z * e2y; val ny = e1z * e2x - e1x * e2z; val nz = e1x * e2y - e1y * e2x
            for (v in intArrayOf(a, b, c)) { n0[v * 3] += nx; n0[v * 3 + 1] += ny; n0[v * 3 + 2] += nz }
        }
        val nor = f.turn(n0)
        for (v in 0 until nv) {
            val x = nor[v * 3]; val y = nor[v * 3 + 1]; val z = nor[v * 3 + 2]
            nor[v * 3] = su * (x * f.hx + y * f.hy) / hl; nor[v * 3 + 1] = sv * z; nor[v * 3 + 2] = (x * f.dx + y * f.dy) / dl
        }
        val zb = FloatArray(G * G) { -Float.MAX_VALUE }
        val out = FloatArray(G * G * 3) { Float.NaN }
        val hit = BooleanArray(G * G)
        for (t in 0 until idx.size / 3) {
            val a = idx[t * 3]; val b = idx[t * 3 + 1]; val c = idx[t * 3 + 2]
            val d = (px[b] - px[a]) * (py[c] - py[a]) - (px[c] - px[a]) * (py[b] - py[a])
            if (abs(d) < 1e-12f) continue
            val x0 = max(0, ceil(min(px[a], min(px[b], px[c])) - 0.5f).toInt()); val x1 = min(G - 1, floor(max(px[a], max(px[b], px[c])) - 0.5f).toInt())
            val y0 = max(0, ceil(min(py[a], min(py[b], py[c])) - 0.5f).toInt()); val y1 = min(G - 1, floor(max(py[a], max(py[b], py[c])) - 0.5f).toInt())
            for (y in y0..y1) for (x in x0..x1) {
                val qx = x + 0.5f; val qy = y + 0.5f
                val wb = ((qx - px[a]) * (py[c] - py[a]) - (px[c] - px[a]) * (qy - py[a])) / d
                val wc = ((px[b] - px[a]) * (qy - py[a]) - (qx - px[a]) * (py[b] - py[a])) / d
                val wa = 1f - wb - wc
                if (wa < -1e-5f || wb < -1e-5f || wc < -1e-5f) continue
                val i = y * G + x
                hit[i] = true
                val z = wa * pz[a] + wb * pz[b] + wc * pz[c]
                if (z <= zb[i]) continue
                zb[i] = z
                var nx = 0f; var ny = 0f; var nz = 0f
                for ((v, w) in arrayOf(a to wa, b to wb, c to wc)) { nx += nor[v * 3] * w; ny += nor[v * 3 + 1] * w; nz += nor[v * 3 + 2] * w }
                val l = sqrt(nx * nx + ny * ny + nz * nz)
                if (l > 1e-20f) { out[i * 3] = nx / l; out[i * 3 + 1] = ny / l; out[i * 3 + 2] = nz / l }
            }
        }
        return Drawn(hit, out)
    }

    /**
     * Misura. [mask] lato f.size; [inPhoto] (u, v) = dentro la foto vera; [nm] mappa delle normali della rete (null = solo
     * sagoma); [toPhoto] dall'immagine preparata ai pixel della foto di [nm].
     */
    fun measure(d: Drawn, f: ShapeGuide.View, mask: FloatArray, inPhoto: (Float, Float) -> Boolean,
                nm: NormalMap? = null, toPhoto: ((Float, Float, FloatArray) -> Unit)? = null): Result {
        val size = f.size
        val sub = BooleanArray(G * G)
        var inter = 0; var uni = 0
        for (y in 0 until G) for (x in 0 until G) {
            val u = (x + 0.5f) * size / G; val v = (y + 0.5f) * size / G
            if (!inPhoto(u, v)) continue
            val i = y * G + x
            val m = mask[v.toInt().coerceIn(0, size - 1) * size + u.toInt().coerceIn(0, size - 1)] > 0.5f
            sub[i] = m
            if (m && d.hit[i]) inter++
            if (m || d.hit[i]) uni++
        }
        val iou = if (uni == 0) 0f else inter.toFloat() / uni
        if (nm == null || toPhoto == null) return Result(iou, null, null, 0)

        // normali: solo dentro tutte e due le sagome, lontano dal bordo (lì la foto mescola lo sfondo)
        val both = BooleanArray(G * G) { sub[it] && d.hit[it] && !d.n[it * 3].isNaN() }
        val ok = erode(both, 3)
        val raw = FloatArray(G * G * 3)
        val s = FloatArray(3); val xy = FloatArray(2)
        for (y in 0 until G) for (x in 0 until G) {
            val i = y * G + x; if (!ok[i]) continue
            toPhoto((x + 0.5f) * size / G, (y + 0.5f) * size / G, xy)
            if (!nm.sample(xy[0], xy[1], s)) { ok[i] = false; continue }
            raw[i * 3] = s[0]; raw[i * 3 + 1] = s[1]; raw[i * 3 + 2] = s[2]
        }
        val cnt = ok.count { it }
        if (cnt < 200) return Result(iou, null, null, cnt)
        // assi della rete → assi della foto: la combinazione che va più d'accordo col modello (come NormalAlign)
        val perms = listOf(intArrayOf(0, 1, 2), intArrayOf(0, 2, 1), intArrayOf(1, 0, 2), intArrayOf(1, 2, 0), intArrayOf(2, 0, 1), intArrayOf(2, 1, 0))
        var best = -2.0; var bp = perms[0]; var bs = 0
        for (p in perms) for (sg in 0 until 8) {
            var a = 0.0
            for (i in 0 until G * G) if (ok[i]) for (c in 0..2) a += (if (sg shr c and 1 != 0) -1f else 1f) * raw[i * 3 + p[c]] * d.n[i * 3 + c]
            if (a > best * cnt) { best = a / cnt; bp = p; bs = sg }
        }
        val ph = FloatArray(G * G * 3)
        for (i in 0 until G * G) if (ok[i]) for (c in 0..2) ph[i * 3 + c] = (if (bs shr c and 1 != 0) -1f else 1f) * raw[i * 3 + bp[c]]
        // banda lenta e veloce: sfocatura larga ~1/16 del soggetto, contata solo dentro la zona buona
        val rad = max(2, (sqrt(cnt.toFloat()) / 16f).toInt())
        val la = blur(d.n, ok, rad); val lb = blur(ph, ok, rad)
        var shape = 0.0
        var ma = DoubleArray(3); var mb = DoubleArray(3)
        for (i in 0 until G * G) if (ok[i]) {
            var ab = 0.0; var aa = 0.0; var bb = 0.0
            for (c in 0..2) { val p = la[i * 3 + c]; val q = lb[i * 3 + c]; ab += p * q; aa += p * p; bb += q * q
                ma[c] += (d.n[i * 3 + c] - p).toDouble(); mb[c] += (ph[i * 3 + c] - q).toDouble() }
            shape += ab / sqrt(aa * bb).coerceAtLeast(1e-9)
        }
        for (c in 0..2) { ma[c] /= cnt.toDouble(); mb[c] /= cnt.toDouble() }
        var va = 0.0; var vb = 0.0; var cov = 0.0; var dm = 0.0
        for (c in 0..2) dm += (ma[c] - mb[c]) * (ma[c] - mb[c])
        for (i in 0 until G * G) if (ok[i]) for (c in 0..2) {
            val p = d.n[i * 3 + c] - la[i * 3 + c] - ma[c]; val q = ph[i * 3 + c] - lb[i * 3 + c] - mb[c]
            va += p * p; vb += q * q; cov += p * q
        }
        val detail = 2 * cov / (va + vb + cnt * dm).coerceAtLeast(1e-9)
        return Result(iou, (shape / cnt).toFloat(), detail.toFloat(), cnt)
    }

    private fun erode(m: BooleanArray, r: Int): BooleanArray {
        val t = BooleanArray(G * G); val o = BooleanArray(G * G)
        for (y in 0 until G) for (x in 0 until G) { var a = true; for (k in -r..r) { val xx = x + k; if (xx !in 0 until G || !m[y * G + xx]) { a = false; break } }; t[y * G + x] = a }
        for (y in 0 until G) for (x in 0 until G) { var a = true; for (k in -r..r) { val yy = y + k; if (yy !in 0 until G || !t[yy * G + x]) { a = false; break } }; o[y * G + x] = a }
        return o
    }

    /** Media su un quadrato (2r+1)², due volte (quasi una gaussiana), contando solo i pixel [ok]. */
    private fun blur(a: FloatArray, ok: BooleanArray, r: Int): FloatArray {
        var cur = FloatArray(G * G * 4)
        for (i in 0 until G * G) if (ok[i]) { for (c in 0..2) cur[i * 4 + c] = a[i * 3 + c]; cur[i * 4 + 3] = 1f }
        repeat(2) { for (axis in 0..1) {
            val o = FloatArray(G * G * 4)
            for (l in 0 until G) {
                val sum = FloatArray(4)
                fun at(k: Int) = if (axis == 0) l * G + k else k * G + l
                for (k in 0 until min(r, G)) for (c in 0..3) sum[c] += cur[at(k) * 4 + c]
                for (k in 0 until G) {
                    if (k + r < G) for (c in 0..3) sum[c] += cur[at(k + r) * 4 + c]
                    if (k - r - 1 >= 0) for (c in 0..3) sum[c] -= cur[at(k - r - 1) * 4 + c]
                    for (c in 0..3) o[at(k) * 4 + c] = sum[c]
                }
            }
            cur = o
        } }
        return FloatArray(G * G * 3) { val i = it / 3; if (ok[i] && cur[i * 4 + 3] > 1e-3f) cur[i * 4 + it % 3] / cur[i * 4 + 3] else 0f }
    }
}
