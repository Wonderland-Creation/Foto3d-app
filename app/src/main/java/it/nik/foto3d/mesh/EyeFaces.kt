package it.nik.foto3d.mesh

import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/** Immagine nuda: pixel ARGB riga per riga. */
class Pixels(val w: Int, val h: Int, val argb: IntArray) {
    fun r(k: Int) = (argb[k] shr 16) and 255
    fun g(k: Int) = (argb[k] shr 8) and 255
    fun b(k: Int) = argb[k] and 255

    fun crop(x: Int, y: Int, cw: Int, ch: Int) = Pixels(cw, ch, IntArray(cw * ch) { argb[(y + it / cw) * w + x + it % cw] })

    /** Il quadrato di lato [side] da (ox, oy), portato a [out] pixel; fuori dall'immagine è bianco. */
    fun zoom(ox: Double, oy: Double, side: Double, out: Int): Pixels {
        val k = side / out; val n = ceil(k).toInt().coerceIn(1, 8); val o = IntArray(out * out)
        Fields.par(out) { y ->
            for (x in 0 until out) {
                var r = 0f; var g = 0f; var b = 0f
                for (j in 0 until n) for (i in 0 until n) {
                    val u = ox + (x + (i + 0.5) / n) * k - 0.5; val v = oy + (y + (j + 0.5) / n) * k - 0.5
                    val x0 = floor(u).toInt(); val y0 = floor(v).toInt(); val s = (u - x0).toFloat(); val t = (v - y0).toFloat()
                    for (q in 0..3) {
                        val xx = x0 + (q and 1); val yy = y0 + (q shr 1)
                        val e = (if (q and 1 == 1) s else 1 - s) * (if (q shr 1 == 1) t else 1 - t)
                        val c = if (xx in 0 until w && yy in 0 until h) argb[yy * w + xx] else -1
                        r += e * ((c shr 16) and 255); g += e * ((c shr 8) and 255); b += e * (c and 255)
                    }
                }
                val m = (n * n).toFloat()
                o[y * out + x] = (255 shl 24) or ((r / m + .5f).toInt() shl 16) or ((g / m + .5f).toInt() shl 8) or (b / m + .5f).toInt()
            }
        }
        return Pixels(out, out, o)
    }
}

/** Il modello su cui si lavora: Y in su, il davanti verso +Z, colori dello schermo per vertice. [from] = da che triangolo dell'originale viene ognuno. */
internal class Body(val v: FloatArray, val f: IntArray, val col: FloatArray, val nor: FloatArray, val from: IntArray) {
    val tris get() = f.size / 3

    /** I vertici girati: riga per riga di [R]. */
    fun turned(R: DoubleArray): FloatArray {
        val o = FloatArray(v.size)
        Fields.par(v.size / 3) { i ->
            val x = v[i * 3]; val y = v[i * 3 + 1]; val z = v[i * 3 + 2]
            for (r in 0..2) o[i * 3 + r] = (R[r * 3] * x + R[r * 3 + 1] * y + R[r * 3 + 2] * z).toFloat()
        }
        return o
    }

    /** Senza i triangoli [gone], con altre superfici in più (vertici, triangoli, colori). */
    fun without(gone: BooleanArray, extra: List<Surface>): Body {
        val keep = (0 until tris).filter { !gone[it] }
        val nv = v.size / 3
        val vv = FloatList(v.size); val cc = FloatList(col.size); val nn = FloatList(nor.size); val ff = IntList(f.size); val fr = IntList(tris)
        for (x in v) vv.add(x); for (x in col) cc.add(x); for (x in nor) nn.add(x)
        for (t in keep) { ff.add(f[t * 3]); ff.add(f[t * 3 + 1]); ff.add(f[t * 3 + 2]); fr.add(from[t]) }
        var base = nv; var id = tris
        for (s in extra) {
            for (x in s.v) vv.add(x); for (x in s.col) cc.add(x); for (x in normals(s.v, s.f)) nn.add(x)
            for (x in s.f) ff.add(x + base)
            for (t in 0 until s.f.size / 3) fr.add(id++)
            base += s.v.size / 3
        }
        return Body(vv.toArray(), ff.toArray(), cc.toArray(), nn.toArray(), fr.toArray())
    }

    class Surface(val v: FloatArray, val f: IntArray, val col: FloatArray)

    /** Quello che si vede sui nodi di una griglia: quota (−∞ = niente), triangolo e pesi dei tre vertici. */
    class Front(val n: Int, val x0: Double, val y0: Double, val step: Double) {
        val z = FloatArray(n * n) { Float.NEGATIVE_INFINITY }
        val tri = IntArray(n * n) { -1 }
        val w1 = FloatArray(n * n); val w2 = FloatArray(n * n)      // il terzo peso è quello che manca a 1
        fun seen(k: Int) = tri[k] >= 0
    }

    /** La superficie davanti, esatta, un triangolo alla volta: la pelle nuova deve incontrare quella vecchia senza gradino. [w] = vertici girati. */
    fun front(w: FloatArray, tri: IntArray?, x0: Double, y0: Double, step: Double, n: Int): Front {
        val o = Front(n, x0, y0, step)
        val many = tri?.size ?: tris
        for (q in 0 until many) {
            val t = tri?.get(q) ?: q
            val a = f[t * 3] * 3; val b = f[t * 3 + 1] * 3; val c = f[t * 3 + 2] * 3
            val ax = (w[a] - x0) / step; val bx = (w[b] - x0) / step; val cx = (w[c] - x0) / step
            val i0 = max(0, ceil(min(ax, min(bx, cx))).toInt()); val i1 = min(n - 1, floor(max(ax, max(bx, cx))).toInt())
            if (i0 > i1) continue
            val ay = (w[a + 1] - y0) / step; val by = (w[b + 1] - y0) / step; val cy = (w[c + 1] - y0) / step
            val j0 = max(0, ceil(min(ay, min(by, cy))).toInt()); val j1 = min(n - 1, floor(max(ay, max(by, cy))).toInt())
            if (j0 > j1) continue
            val d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
            if (abs(d) <= 1e-9) continue
            for (j in j0..j1) for (i in i0..i1) {
                val u = ((by - cy) * (i - cx) + (cx - bx) * (j - cy)) / d
                val v = ((cy - ay) * (i - cx) + (ax - cx) * (j - cy)) / d
                if (u < -1e-6 || v < -1e-6 || u + v > 1 + 1e-6) continue
                val h = (u * w[a + 2] + v * w[b + 2] + (1 - u - v) * w[c + 2]).toFloat()
                val k = j * n + i
                if (h > o.z[k]) { o.z[k] = h; o.tri[k] = t; o.w1[k] = u.toFloat(); o.w2[k] = v.toFloat() }
            }
        }
        return o
    }

    /** Un valore per vertice ([a], tre numeri l'uno) letto dove guarda [s]. */
    fun read(a: FloatArray, s: Front, k: Int, c: Int): Float {
        val t = s.tri[k]; val u = s.w1[k]; val v = s.w2[k]
        return u * a[f[t * 3] * 3 + c] + v * a[f[t * 3 + 1] * 3 + c] + (1 - u - v) * a[f[t * 3 + 2] * 3 + c]
    }

    /** Una foto del modello girato di [R]: l'immagine e la quota di ogni pixel. */
    class View(val im: Pixels, val s: Front, val R: DoubleArray) {
        /** Punti in pixel → (x, y, z) girati: la quota è la mediana lì attorno, che non cade nei buchi. */
        fun lift(p: FloatArray): DoubleArray {
            val n = s.n; val o = DoubleArray(p.size) { Double.NaN }
            for (k in 0 until p.size / 3) {
                val x = p[k * 3].toDouble(); val y = n - 1 - p[k * 3 + 1].toDouble()
                o[k * 3] = s.x0 + (x - .5) * s.step; o[k * 3 + 1] = s.y0 + (y + .5) * s.step
                val i = p[k * 3].toInt(); val j = n - 1 - p[k * 3 + 1].toInt()
                if (i !in 0 until n || j !in 0 until n) continue
                val z = ArrayList<Double>()
                for (b in max(0, j - 3)..min(n - 1, j + 3)) for (a in max(0, i - 3)..min(n - 1, i + 3)) if (s.seen(b * n + a)) z.add(s.z[b * n + a].toDouble())
                if (z.isNotEmpty()) o[k * 3 + 2] = Fields.median(z.toDoubleArray())
            }
            return o
        }
    }

    fun view(R: DoubleArray, cx: Double? = null, cy: Double? = null, wide: Double? = null, S: Int = 900): View {
        val w = turned(R)
        var x = cx ?: 0.0; var y = cy ?: 0.0; var side = wide ?: 0.0
        if (cx == null) {
            val lo = DoubleArray(2) { Double.MAX_VALUE }; val hi = DoubleArray(2) { -Double.MAX_VALUE }
            for (i in f) for (c in 0..1) { val q = w[i * 3 + c].toDouble(); if (q < lo[c]) lo[c] = q; if (q > hi[c]) hi[c] = q }
            x = (lo[0] + hi[0]) / 2; y = (lo[1] + hi[1]) / 2; side = max(hi[0] - lo[0], hi[1] - lo[1]) * 1.05
        }
        val st = side / S
        val s = front(w, null, x - side / 2 + st / 2, y - side / 2 + st / 2, st, S)
        val px = IntArray(S * S) { -1 }
        Fields.par(S) { j ->
            for (i in 0 until S) {
                val k = j * S + i
                if (s.seen(k)) {
                    var c = 255
                    for (q in 0..2) c = (c shl 8) or (read(col, s, k, q).coerceIn(0f, 1f) * 255).toInt()
                    px[(S - 1 - j) * S + i] = c
                }
            }
        }
        return View(Pixels(S, S, px), s, R)
    }

    companion object {
        fun normals(v: FloatArray, f: IntArray): FloatArray = Mesh(v, f).normals()
    }
}

/**
 * Dove sono i visi su un modello, e come sono girati. I punti sono i 478 di MediaPipe; quelli in 3D stanno tre numeri per punto,
 * con NaN dove sul modello non c'è niente.
 */
internal object EyeFaces {
    const val SMALL = 24          // pixel di viso nel modello visto intero: sotto non si capisce dove sono gli occhi
    val UP = arrayOf(intArrayOf(33, 246, 161, 160, 159, 158, 157, 173, 133), intArrayOf(263, 466, 388, 387, 386, 385, 384, 398, 362))
    val DOWN = arrayOf(intArrayOf(33, 7, 163, 144, 145, 153, 154, 155, 133), intArrayOf(263, 249, 390, 373, 374, 380, 381, 382, 362))
    val IRIS = intArrayOf(468, 473)                 // centro; i quattro dopo sono il bordo
    val BROW = arrayOf(intArrayOf(70, 63, 105, 66, 107), intArrayOf(300, 293, 334, 296, 336))       // bordo di sopra, dalla coda al naso
    val BROW_LOW = arrayOf(intArrayOf(46, 53, 52, 65, 55), intArrayOf(276, 283, 282, 295, 285))

    /** [R] raddrizza la testa; [p] i punti nella testa raddrizzata; [ahead] quanto sporge quello che c'è al posto di ogni occhio (in larghezze
     *  d'occhio); [expect] dove starebbero i punti secondo la forma del viso, anche sotto gli occhiali.
     *  [was] = lo stesso viso prima di correggerne la forma: quello che ha davanti si giudica lì, perché dopo gli occhi stanno più avanti e sembrerebbero occhiali. */
    class Face(val R: DoubleArray, val p: DoubleArray, val wide: Double, ahead: DoubleArray, val expect: DoubleArray, was: Face? = null) {
        val ahead: DoubleArray = was?.ahead ?: ahead
        /** Lo stesso per bocca e naso. */
        val cover: DoubleArray by lazy { was?.cover ?: doubleArrayOf(RealMouth.ahead(p, expect), RealNose.ahead(p, expect)) }
    }

    /** Un viso della foto: [flat] visto di fronte, [px] in pixel. */
    class InPhoto(val flat: DoubleArray, val px: FloatArray)

    /** Lato lungo del viso, in pixel. */
    fun span(p: FloatArray): Double {
        var x0 = 1e9f; var x1 = -1e9f; var y0 = 1e9f; var y1 = -1e9f
        for (k in 0 until 468) { x0 = min(x0, p[k * 3]); x1 = max(x1, p[k * 3]); y0 = min(y0, p[k * 3 + 1]); y1 = max(y1, p[k * 3 + 1]) }
        return max(x1 - x0, y1 - y0).toDouble()
    }

    private fun mid(p: FloatArray): DoubleArray {
        var x = 0.0; var y = 0.0
        for (k in 0 until p.size / 3) { x += p[k * 3]; y += p[k * 3 + 1] }
        return doubleArrayOf(x / (p.size / 3), y / (p.size / 3))
    }

    /** Visi sull'immagine intera e a riquadri, poi i punti rifatti sul ritaglio ingrandito. */
    fun search(im: Pixels, parts: IntArray, find: (Pixels) -> List<FloatArray>): List<FloatArray> {
        val boxes = arrayListOf(intArrayOf(0, 0, im.w, im.h))
        for (d in parts) {
            val t = max(im.w, im.h) / d; val st = max(1, t / 2)
            for (y in 0..max(0, im.h - t) step st) for (x in 0..max(0, im.w - t) step st) boxes.add(intArrayOf(x, y, min(t, im.w - x), min(t, im.h - y)))
        }
        val found = ArrayList<DoubleArray>()      // centro e lato
        for ((n, b) in boxes.withIndex()) {
            for (p in find(if (n == 0) im else im.crop(b[0], b[1], b[2], b[3]))) {
                var x0 = 1e9f; var x1 = -1e9f; var y0 = 1e9f; var y1 = -1e9f
                for (k in 0 until p.size / 3) { x0 = min(x0, p[k * 3]); x1 = max(x1, p[k * 3]); y0 = min(y0, p[k * 3 + 1]); y1 = max(y1, p[k * 3 + 1]) }
                val s = max(x1 - x0, y1 - y0).toDouble(); val cx = (x0 + x1) / 2.0 + b[0]; val cy = (y0 + y1) / 2.0 + b[1]
                if (found.all { hypot(cx - it[0], cy - it[1]) > .5 * max(s, it[2]) }) found.add(doubleArrayOf(cx, cy, s))
            }
        }
        val out = ArrayList<FloatArray>()
        for ((cx, cy, s) in found.take(8)) {
            val side = max(16.0, 1.9 * s); val ox = cx - side / 2; val oy = cy - side / 2
            val q = find(im.zoom(ox, oy, side, 512)).minByOrNull { val m = mid(it); hypot(m[0] - 256, m[1] - 256) } ?: continue
            out.add(FloatArray(q.size) { (q[it] * side / 512).toFloat() + when (it % 3) { 0 -> ox.toFloat(); 1 -> oy.toFloat(); else -> 0f } })
        }
        return out
    }

    fun spin(deg: Double): DoubleArray { val a = Math.toRadians(deg); return doubleArrayOf(cos(a), 0.0, sin(a), 0.0, 1.0, 0.0, -sin(a), 0.0, cos(a)) }
    /** Rᵀ·v: dalla testa raddrizzata al modello. */
    fun back(R: DoubleArray, x: Double, y: Double, z: Double) = DoubleArray(3) { R[it] * x + R[3 + it] * y + R[6 + it] * z }
    private fun apply(R: DoubleArray, p: DoubleArray) = DoubleArray(p.size) { val k = it / 3 * 3; val r = it % 3; R[r * 3] * p[k] + R[r * 3 + 1] * p[k + 1] + R[r * 3 + 2] * p[k + 2] }
    private fun unit(a: DoubleArray): DoubleArray { val l = sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); return DoubleArray(3) { a[it] / l } }
    fun cross(a: DoubleArray, b: DoubleArray) = doubleArrayOf(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])

    /** La rotazione che mette di fronte il viso con questi punti 3D. */
    fun upright(p: DoubleArray): DoubleArray {
        val x = unit(DoubleArray(3) { p[263 * 3 + it] - p[33 * 3 + it] })
        var y = DoubleArray(3) { p[10 * 3 + it] - p[152 * 3 + it] }
        val d = x[0] * y[0] + x[1] * y[1] + x[2] * y[2]
        y = unit(DoubleArray(3) { y[it] - x[it] * d })
        return x + y + cross(x, y)
    }

    /** Scala, rotazione e spostamento che portano i primi 468 punti di [a] su [b], senza i peggiori; torna tutti i punti di [a] portati lì. */
    fun fit(a: DoubleArray, b: DoubleArray, rounds: Int): DoubleArray {
        val use = BooleanArray(468) { k -> (0..2).all { a[k * 3 + it].isFinite() && b[k * 3 + it].isFinite() } }
        val ok = use.copyOf()
        var out = a
        repeat(rounds) {
            val ma = DoubleArray(3); val mb = DoubleArray(3); var n = 0
            for (k in 0 until 468) if (use[k]) { n++; for (c in 0..2) { ma[c] += a[k * 3 + c]; mb[c] += b[k * 3 + c] } }
            if (n < 4) return out
            for (c in 0..2) { ma[c] /= n.toDouble(); mb[c] /= n.toDouble() }
            val s = Array(3) { DoubleArray(3) }; var va = 0.0
            for (k in 0 until 468) if (use[k]) for (i in 0..2) { val p = a[k * 3 + i] - ma[i]; va += p * p; for (j in 0..2) s[i][j] += p * (b[k * 3 + j] - mb[j]) }
            // rotazione migliore coi quaternioni (Horn): l'autovettore più grande di questa matrice 4×4
            val q = topEigen(arrayOf(
                doubleArrayOf(s[0][0] + s[1][1] + s[2][2], s[1][2] - s[2][1], s[2][0] - s[0][2], s[0][1] - s[1][0]),
                doubleArrayOf(s[1][2] - s[2][1], s[0][0] - s[1][1] - s[2][2], s[0][1] + s[1][0], s[2][0] + s[0][2]),
                doubleArrayOf(s[2][0] - s[0][2], s[0][1] + s[1][0], -s[0][0] + s[1][1] - s[2][2], s[1][2] + s[2][1]),
                doubleArrayOf(s[0][1] - s[1][0], s[2][0] + s[0][2], s[1][2] + s[2][1], -s[0][0] - s[1][1] + s[2][2])))
            val (w, x, y, z) = q
            val R = doubleArrayOf(1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y))
            var tr = 0.0
            for (r in 0..2) for (c in 0..2) tr += R[r * 3 + c] * s[c][r]
            val k0 = tr / va
            out = DoubleArray(a.size) { val k = it / 3 * 3; val r = it % 3
                k0 * (R[r * 3] * (a[k] - ma[0]) + R[r * 3 + 1] * (a[k + 1] - ma[1]) + R[r * 3 + 2] * (a[k + 2] - ma[2])) + mb[r] }
            val e = DoubleArray(468) { k -> if (!ok[k]) Double.NaN else sqrt((0..2).sumOf { (out[k * 3 + it] - b[k * 3 + it]).pow(2) }) }
            val lim = Fields.percentile(e.filter { it.isFinite() }.toDoubleArray(), 90.0)
            for (k in 0 until 468) use[k] = ok[k] && e[k] <= lim
        }
        return out
    }

    private fun topEigen(m: Array<DoubleArray>): DoubleArray {
        val v = Array(4) { i -> DoubleArray(4) { if (it == i) 1.0 else 0.0 } }
        repeat(60) {
            var p = 0; var q = 1
            for (i in 0..2) for (j in i + 1..3) if (abs(m[i][j]) > abs(m[p][q])) { p = i; q = j }
            if (abs(m[p][q]) < 1e-14 * (abs(m[0][0]) + abs(m[1][1]) + abs(m[2][2]) + abs(m[3][3]) + 1e-300)) return@repeat
            val t = .5 * atan2(2 * m[p][q], m[q][q] - m[p][p]); val c = cos(t); val s = sin(t)
            for (k in 0..3) { val a = m[k][p]; val b = m[k][q]; m[k][p] = c * a - s * b; m[k][q] = s * a + c * b }
            for (k in 0..3) { val a = m[p][k]; val b = m[q][k]; m[p][k] = c * a - s * b; m[q][k] = s * a + c * b }
            for (k in 0..3) { val a = v[k][p]; val b = v[k][q]; v[k][p] = c * a - s * b; v[k][q] = s * a + c * b }
        }
        val b = (0..3).maxByOrNull { m[it][it] }!!
        val l = sqrt((0..3).sumOf { v[it][b] * v[it][b] })
        return DoubleArray(4) { v[it][b] / l }
    }

    /** I punti in pixel come forma 3D: y in su e z verso chi guarda. */
    private fun shape(p: FloatArray) = DoubleArray(p.size) { if (it % 3 == 0) p[it].toDouble() else -p[it].toDouble() }

    /** Quanto quello che c'è al posto di ogni occhio sta più avanti di dove dovrebbe, in larghezze d'occhio. */
    private fun ahead(q: DoubleArray, expect: DoubleArray): DoubleArray {
        val e = DoubleArray(468) { q[it * 3 + 2] - expect[it * 3 + 2] }
        val m = Fields.median(e.filter { it.isFinite() }.toDoubleArray())
        return DoubleArray(2) { l ->
            val k = (UP[l].slice(1..7) + DOWN[l].slice(1..7)).map { e[it] - m }.filter { it.isFinite() }
            val a = UP[l][0] * 3; val b = UP[l][8] * 3
            Fields.median(k.toDoubleArray()) / hypot(q[a] - q[b], q[a + 1] - q[b + 1])
        }
    }

    fun center(q: DoubleArray) = DoubleArray(3) { c -> Fields.median(DoubleArray(q.size / 3) { q[it * 3 + c] }.filter { it.isFinite() }.toDoubleArray()) }
    fun finite(q: DoubleArray, vararg k: Int) = k.all { q[it * 3].isFinite() && q[it * 3 + 1].isFinite() && q[it * 3 + 2].isFinite() }

    /** Ogni viso, visto di fronte e da vicino. */
    fun onModel(b: Body, find: (Pixels) -> List<FloatArray>): List<Face> {
        class Hit(var c: DoubleArray, var w: Double, var R: DoubleArray, var straight: Double)
        val hits = ArrayList<Hit>()
        for (g in 0 until 360 step 45) {
            val R = spin(g.toDouble()); val v = b.view(R)
            for (p in search(v.im, intArrayOf(2), find)) {
                if (span(p) < SMALL) continue
                val lifted = v.lift(p)
                val q = DoubleArray(lifted.size); for (k in 0 until q.size / 3) back(R, lifted[k * 3], lifted[k * 3 + 1], lifted[k * 3 + 2]).copyInto(q, k * 3)
                if (!finite(q, 33, 263, 10, 152)) continue
                val c = center(q); val w = span(p) * v.s.step; val sg = upright(q)
                val near = hits.firstOrNull { hypot(hypot(it.c[0] - c[0], it.c[1] - c[1]), it.c[2] - c[2]) < .6 * w }
                val st = R[6] * sg[6] + R[7] * sg[7] + R[8] * sg[8]        // quanto quella vista lo prende di fronte
                if (near == null) hits.add(Hit(c, w, sg, st)) else if (st > near.straight) { near.c = c; near.w = w; near.R = sg; near.straight = st }
            }
        }
        return hits.filter { it.straight >= .5 }.mapNotNull { facing(b, it.R, it.c, it.w, find) }
    }

    /** Il viso che sta attorno a [at] (nel modello), largo circa [wide], raddrizzato da [turn]; null se lì non se ne vede uno. */
    fun facing(b: Body, turn: DoubleArray, at: DoubleArray, wide: Double, find: (Pixels) -> List<FloatArray>): Face? {
        var R = turn; var c = at; var good: Face? = null
        for (round in 0..1) {        // la seconda volta la testa è già dritta
            val cc = apply(R, c)
            val v = b.view(R, cc[0], cc[1], 1.7 * wide, 1100)
            val p = find(v.im).minByOrNull { val m = mid(it); hypot(m[0] - 550, m[1] - 550) } ?: break
            val q = v.lift(p); val ex = fit(shape(p), q, 6)
            good = Face(R, q, span(p) * v.s.step, ahead(q, ex), ex)
            val world = DoubleArray(q.size); for (k in 0 until q.size / 3) back(R, q[k * 3], q[k * 3 + 1], q[k * 3 + 2]).copyInto(world, k * 3)
            if (!finite(world, 33, 263, 10, 152)) break
            val R2 = upright(world)
            if ((0..8).sumOf { R2[it] * R[it] } > 2.996) break
            c = center(world); R = R2
        }
        return good
    }

    private const val ALIKE = .075          // quanto può essere diversa, in larghezze di viso, la forma dello stesso viso nella foto e sul modello
    private const val ALIKE_BESIDE = .18    // lo stesso, se a dire che è lui c'è anche il posto che ha accanto a un altro (mezzo nascosto da un mazzo di fiori: 0,143)

    /** Quanto il viso [p] del modello è diverso da quello [f] della foto: si misura nella foto, dove i punti sono giusti. */
    private fun unlike(p: DoubleArray, f: FloatArray): Double {
        if ((0 until 468).count { finite(p, it) } < 300) return 1e9
        val b = shape(f); val a = fit(p, b, 3)
        return (0 until 468).filter { finite(p, it) }.map { k -> sqrt((0..2).sumOf { (a[k * 3 + it] - b[k * 3 + it]).pow(2) }) }.average() / span(f)
    }

    /** Il viso della foto di uno del modello (null se non ce n'è uno che somigli); [extra] = nella foto quel viso non c'è: è una macchia che ci somiglia. */
    class Match(val photo: InPhoto?, val extra: Boolean)

    /**
     * Chi è chi: ogni viso della foto vale per uno solo del modello. Con più persone la forma da sola sbaglia (un viso impastato somiglia a tutti), quindi conta
     * anche come stanno messe fra loro: chi è a sinistra nella foto è a sinistra anche sul modello.
     */
    fun match(faces: List<Face>, photo: List<FloatArray>): List<Match> {
        val nf = faces.size; val np = photo.size
        val cost = Array(nf) { i -> DoubleArray(np) { unlike(faces[i].p, photo[it]) } }
        val at = faces.map { f -> val c = center(f.p); back(f.R, c[0], c[1], c[2]) }; val mid = photo.map { mid(it) }
        val pose = photo.map { upright(shape(it)) }
        /**
         * Quanto stonano le posizioni di due visi del modello con quelle dei due della foto a cui sono abbinati, in larghezze di viso. Da che parte guardava la
         * macchina lo dicono le teste: com'è girata quella del modello e com'è girata la stessa nella foto (chi china la testa non sposta la destra dell'altro).
         */
        fun apart(i: Int, a: Int, j: Int, b: Int): Double {
            val d = DoubleArray(3) { at[j][it] - at[i][it] }; val w = (faces[i].wide + faces[j].wide) / 2; val s = (span(photo[a]) + span(photo[b])) / 2
            val u = back(pose[a], apply(faces[i].R, d)[0], apply(faces[i].R, d)[1], apply(faces[i].R, d)[2]); val v = back(pose[b], apply(faces[j].R, d)[0], apply(faces[j].R, d)[1], apply(faces[j].R, d)[2])
            return hypot((u[0] + v[0]) / 2 / w - (mid[b][0] - mid[a][0]) / s, (u[1] + v[1]) / 2 / w + (mid[b][1] - mid[a][1]) / s)
        }
        /** La foto è una sola: di quanti gradi non tornano fra loro le direzioni di scatto che dicono i due visi. Uno finto sulla nuca ne dice una tutta sua. */
        fun turned(i: Int, a: Int, j: Int, b: Int): Double {
            fun shot(f: Int, p: Int) = DoubleArray(9) { q -> (0..2).sumOf { pose[p][it * 3 + q / 3] * faces[f].R[it * 3 + q % 3] } }
            val u = shot(i, a); val v = shot(j, b); return Math.toDegrees(kotlin.math.acos((((0..8).sumOf { u[it] * v[it] } - 1) / 2).coerceIn(-1.0, 1.0)))
        }
        fun odd(i: Int, a: Int, j: Int, b: Int) = .03 * (apart(i, a, j, b) - .4).coerceIn(0.0, 3.0) + .002 * (turned(i, a, j, b) - 45).coerceAtLeast(0.0)
        var best = IntArray(nf) { -1 }; var least = Double.MAX_VALUE; val now = IntArray(nf) { -1 }
        fun go(i: Int, sum: Double) {
            if (sum >= least) return
            if (i == nf) { least = sum; best = now.copyOf(); return }
            for (k in (0 until np).sortedBy { cost[i][it] }) {
                if (cost[i][k] >= ALIKE_BESIDE || (0 until i).any { now[it] == k }) continue
                now[i] = k; go(i + 1, sum + cost[i][k] + (0 until i).sumOf { if (now[it] < 0) 0.0 else odd(it, now[it], i, k) })
            }
            now[i] = -1; go(i + 1, sum + ALIKE_BESIDE)
        }
        go(0, 0.0)
        val sure = BooleanArray(nf) { i -> best[i] >= 0 && (cost[i][best[i]] < ALIKE || (0 until nf).any { it != i && best[it] >= 0 && apart(it, best[it], i, best[i]) < .5 && turned(it, best[it], i, best[i]) < 65 }) }
        for (i in 0 until nf) if (!sure[i]) best[i] = -1
        return List(nf) { i -> val f = best[i].takeIf { it >= 0 }?.let { photo[it] }?.takeIf { span(it) >= 60 }
            Match(f?.let { val s = shape(it); InPhoto(apply(upright(s), s), it) }, best[i] < 0 && np > 0 && best.count { it >= 0 } == np) }
    }
}
