package it.nik.foto3d.mesh

import java.util.Locale
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * La forma del viso dai 468 punti di MediaPipe (assets/viso/viso.bin, lo stesso file del PC): la forma media di scansioni vere, i suoi modi di cambiare e la regola
 * che dai punti di una foto porta a quei modi, profondità compresa. Viene da ICT-FaceKit (USC ICT, licenza MIT). Centimetri, Y in su, il davanti verso +Z.
 */
internal class FaceMold private constructor(t: MoldFile) {
    /** 468 punti di MediaPipe, poi quelli sparsi sulla pelle. */
    val mean = t.f("media"); val n = mean.size / 3; val skin = n - 468
    private val ref = t.f("riferimento").let { a -> DoubleArray(a.size) { a[it].toDouble() } }; private val mid = t.f("centro_regola")
    private val modes = t.s("modi"); private val rule = t.s("regola"); private val ruleBy = t.f("scala_regola"); private val modeBy = t.head.getDouble("scala_modi"); private val many = ruleBy.size
    /** I punti di MediaPipe che non scivolano quando la testa gira. */
    val firm = t.s("fermi")
    val nor = t.f("normali")
    /** Quanto ogni punto della pelle sta dentro al viso (0 sul contorno), e dove il colore non è quello della pelle anche se è viso (occhi, sopracciglia, labbra). */
    val inner = t.u("interno").let { a -> DoubleArray(a.size) { a[it] / 255.0 } }; val dark = t.u("scuri").let { a -> DoubleArray(a.size) { a[it] / 255.0 } }

    /** Dai punti della foto ([px], tre numeri l'uno, in pixel) la forma del viso. */
    fun shape(px: FloatArray): DoubleArray {
        val a = DoubleArray(468 * 3) { if (it % 3 == 0) px[it].toDouble() else -px[it].toDouble() }; val (q, R) = lay(a, ref); val x = R[2]; val y = R[5]          // da che parte era la macchina, visto dalla testa
        val z = DoubleArray(468 * 3 + 5) { (when (it - 1404) { 0 -> 5 * x; 1 -> 5 * y; 2 -> 10 * x * x; 3 -> 10 * y * y; 4 -> 10 * x * y; else -> q[it] - ref[it] }) - mid[it] }
        val c = DoubleArray(many) { k -> var s = 0.0; for (i in z.indices) s += z[i] * rule[i * many + k]; s * ruleBy[k] }
        return DoubleArray(mean.size) { i -> var s = 0.0; for (k in 0 until many) s += c[k] * modes[k * mean.size + i]; mean[i] + s * modeBy }
    }

    companion object {
        fun read(d: ByteArray) = FaceMold(MoldFile(d))
        /** [a] portato su [b] (scala, rotazione, spostamento, ai minimi quadrati), e la rotazione. */
        private fun lay(a: DoubleArray, b: DoubleArray): Pair<DoubleArray, DoubleArray> {
            val n = a.size / 3; val o = EyeFaces.fit(a, b, 1); fun mean(v: DoubleArray, c: Int): Double { var s = 0.0; for (i in 0 until n) s += v[i * 3 + c]; return s / n }
            // la rotazione si rilegge da dove sono finiti i punti: O = k·A·Rᵀ
            val ma = DoubleArray(3) { mean(a, it) }; val mo = DoubleArray(3) { mean(o, it) }; val g = Array(3) { DoubleArray(3) }; val h = Array(3) { DoubleArray(3) }; var k = 0.0; var l = 0.0
            for (i in 0 until n) for (r in 0..2) { val u = a[i * 3 + r] - ma[r]; val v = o[i * 3 + r] - mo[r]; k += v * v; l += u * u; for (c in 0..2) { g[r][c] += u * (a[i * 3 + c] - ma[c]); h[r][c] += u * (o[i * 3 + c] - mo[c]) } }
            val s = sqrt(k / l); val R = DoubleArray(9); for (r in 0..2) { val x = Fields.solve(Array(3) { g[it].copyOf() }, DoubleArray(3) { h[it][r] }); for (c in 0..2) R[r * 3 + c] = x[c] / s }
            return o to R
        }
    }
}

/**
 * La macchina fotografica rispetto a un viso: gira, ingrandisce e avvicina, ma non deforma. [X] = punti in 3D, [f] = gli stessi nella foto (x, y in pixel).
 * [near] = larghezza del viso / distanza, se si sa già; [from] = da che rotazione partire.
 */
internal class Shot(X: DoubleArray, f: DoubleArray, near: Double? = null, from: DoubleArray = DoubleArray(3)) {
    private val c: DoubleArray; private val m: DoubleArray; private val W: Double; val zoom: Double
    val p: DoubleArray; val R: DoubleArray
    /** Lo scarto medio dai punti della foto, in larghezze di viso; i pixel per unità. */
    val off: Double; val pixels: Double

    init {
        val k = (0 until X.size / 3).filter { i -> (0..2).all { X[i * 3 + it].isFinite() } }; val n = k.size
        c = DoubleArray(3) { a -> Fields.median(DoubleArray(n) { X[k[it] * 3 + a] }) }; m = DoubleArray(2) { a -> Fields.median(DoubleArray(n) { f[k[it] * 2 + a] * (if (a == 0) 1 else -1) }) }
        fun span(g: (Int) -> Double): Double { var lo = 1e300; var hi = -1e300; for (i in k) { val v = g(i); lo = min(lo, v); hi = max(hi, v) }; return hi - lo }
        W = span { X[it * 3] }; zoom = max(span { f[it * 2] }, span { f[it * 2 + 1] }) / max(W, span { X[it * 3 + 1] })
        val Y = DoubleArray(n * 3) { X[k[it / 3] * 3 + it % 3] - c[it % 3] }; val y = DoubleArray(n * 2) { (f[k[it / 2] * 2 + it % 2] * (if (it % 2 == 0) 1 else -1) - m[it % 2]) / zoom }
        val att = near ?: .16; val brake = if (near == null) 2.5 else 50.0
        var q = doubleArrayOf(from[0], from[1], from[2], 1.0, 0.0, 0.0, att); val step = doubleArrayOf(1e-5, 1e-5, 1e-5, 1e-5, 1e-5 * W, 1e-5 * W, 1e-5)
        fun res(q: DoubleArray): DoubleArray { val r = spin(q); val o = DoubleArray(n * 2 + 1); for (i in 0 until n) aim(Y, i, r, q, o, i * 2); for (i in 0 until n * 2) o[i] = (o[i] - y[i]) / W; o[n * 2] = (q[6] - att) * brake / 40; return o }
        fun cost(r: DoubleArray): Double { var s = 0.0; for (i in 0 until n) s += sqrt(1 + (r[i * 2] * r[i * 2] + r[i * 2 + 1] * r[i * 2 + 1]) / (.012 * .012)) - 1; return s }
        var best = Double.MAX_VALUE; var mu = 1e-4
        for (round in 0 until 40) {              // minimi quadrati, coi punti lontani che contano meno
            val r = res(q); val J = Array(7) { a -> val e = res(q.copyOf().also { it[a] += step[a] }); DoubleArray(r.size) { (e[it] - r[it]) / step[a] } }
            val w = DoubleArray(r.size) { if (it == n * 2) 1.0 else { val i = it / 2 * 2; 1 / sqrt(1 + (r[i] * r[i] + r[i + 1] * r[i + 1]) / (.012 * .012)) } }
            val A = Array(7) { a -> DoubleArray(7) { b -> var s = 0.0; for (i in r.indices) s += J[a][i] * J[b][i] * w[i]; s } }; val g = DoubleArray(7) { a -> var s = 0.0; for (i in r.indices) s += J[a][i] * r[i] * w[i]; -s }
            for (a in 0..6) A[a][a] += mu * A[a][a] + 1e-12
            val d = Fields.solve(A, g); val t = DoubleArray(7) { q[it] + d[it] }; val now = cost(res(t))
            if (now <= best) { val still = best - now < 1e-7 * max(now, 1e-9); q = t; best = now; mu = max(mu / 5, 1e-7); if (still) break } else { mu *= 10; if (mu > 1e4) break }
        }
        p = q; R = spin(q); val o = DoubleArray(2); var s = 0.0; for (i in 0 until n) { aim(Y, i, R, q, o, 0); s += hypot(o[0] - y[i * 2], o[1] - y[i * 2 + 1]) }
        off = s / n / W; pixels = zoom * q[3]
    }

    private fun spin(q: DoubleArray): DoubleArray {
        val a = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]); if (a < 1e-12) return doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        val x = q[0] / a; val y = q[1] / a; val z = q[2] / a; val s = sin(a); val t = 1 - cos(a)
        return doubleArrayOf(1 - t * (y * y + z * z), -s * z + t * x * y, s * y + t * x * z, s * z + t * x * y, 1 - t * (x * x + z * z), -s * x + t * y * z, -s * y + t * x * z, s * x + t * y * z, 1 - t * (x * x + y * y))
    }
    private fun aim(Y: DoubleArray, i: Int, r: DoubleArray, q: DoubleArray, o: DoubleArray, at: Int) {
        val x = Y[i * 3]; val y = Y[i * 3 + 1]; val z = Y[i * 3 + 2]; val k = q[3] / (1 - (r[6] * x + r[7] * y + r[8] * z) * q[6] / W)
        o[at] = (r[0] * x + r[1] * y + r[2] * z) * k + q[4]; o[at + 1] = (r[3] * x + r[4] * y + r[5] * z) * k + q[5]
    }
    fun lens(z: Double) = p[3] / (1 - z * p[6] / W)
    /** (x, y come nella foto, quanto si è verso la macchina), scritto in [o]. */
    fun see(X: Double, Y: Double, Z: Double, o: DoubleArray) {
        val x = X - c[0]; val y = Y - c[1]; val z = Z - c[2]; val d = R[6] * x + R[7] * y + R[8] * z; val k = lens(d)
        o[0] = (R[0] * x + R[1] * y + R[2] * z) * k + p[4]; o[1] = (R[3] * x + R[4] * y + R[5] * z) * k + p[5]; o[2] = d
    }
    fun see(X: DoubleArray): DoubleArray { val o = DoubleArray(X.size); val t = DoubleArray(3); for (i in 0 until X.size / 3) { see(X[i * 3], X[i * 3 + 1], X[i * 3 + 2], t); t.copyInto(o, i * 3) }; return o }
    fun see(X: FloatArray): FloatArray { val o = FloatArray(X.size); Fields.par(X.size / 3) { i -> val t = DoubleArray(3); see(X[i * 3].toDouble(), X[i * 3 + 1].toDouble(), X[i * 3 + 2].toDouble(), t); for (a in 0..2) o[i * 3 + a] = t[a].toFloat() }; return o }
    fun back(q: DoubleArray): DoubleArray { val o = DoubleArray(q.size)
        for (i in 0 until q.size / 3) { val z = q[i * 3 + 2]; val k = lens(z); val x = (q[i * 3] - p[4]) / k; val y = (q[i * 3 + 1] - p[5]) / k; for (a in 0..2) o[i * 3 + a] = R[a] * x + R[3 + a] * y + R[6 + a] * z + c[a] }; return o }
    fun photo(u: Double, v: Double) = doubleArrayOf((u - m[0]) / zoom, (-v - m[1]) / zoom)
    /** Quello che sta in (x, y) davanti a questa macchina, visto da [o], che guarda la stessa foto. */
    fun to(o: Shot, x: Double, y: Double) = doubleArrayOf((x * zoom + m[0] - o.m[0]) / o.zoom, (y * zoom + m[1] - o.m[1]) / o.zoom)
}

/**
 * La fisionomia e i punti del viso: prima di rifare occhi, naso e bocca, il viso del modello prende le proporzioni di quello della foto. Il modello si guarda dallo
 * stesso punto da cui è stata scattata la foto e i punti si confrontano lì; dai punti della foto si ricava la forma intera, profondità compresa ([FaceMold]); la pelle
 * si sposta in modo liscio, prima di lato e poi in profondità; se alla fine i punti non sono più vicini, resta com'era. Si spostano solo i vertici, quindi triangoli,
 * texture e chiusura non cambiano. Sul PC lo stesso lavoro lo fa server/fisionomia.py: chi cambia una misura qui la cambia anche là. Misure in larghezze di viso [W].
 */
internal object FaceShape {
    private const val LIMIT = .10          // di più un punto non si sposta
    private const val FAR = .25            // più lontano di così non è lo stesso punto
    private const val FRONT = .055         // la superficie che sta tanto davanti alla forma sono capelli o altro
    private const val BEHIND = .20         // e tanto dietro un buco
    private const val ODD = .028           // quanto i punti possono scostarsi dalla forma: oltre è un cartone, e la profondità non si tocca
    /** I punti anatomici e quelli di MediaPipe: destro e sinistro, o uno solo sulla linea di mezzo. */
    val POINTS = linkedMapOf("glabella" to intArrayOf(9), "nasion" to intArrayOf(168), "pronasale" to intArrayOf(4), "subnasale" to intArrayOf(2), "labiale superius" to intArrayOf(0), "stomion" to intArrayOf(13),
        "labiale inferius" to intArrayOf(17), "pogonion" to intArrayOf(199), "menton" to intArrayOf(152), "endocanthion" to intArrayOf(133, 362), "exocanthion" to intArrayOf(33, 263), "alare" to intArrayOf(129, 358),
        "cheilion" to intArrayOf(61, 291), "zygion" to intArrayOf(234, 454), "gonion" to intArrayOf(172, 397), "frontotemporale" to intArrayOf(103, 332), "sopracciglio" to intArrayOf(105, 334))
    private val INSIDE = hashSetOf(78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 191, 80, 81, 82, 13, 312, 311, 310, 415)       // aperta o chiusa la decide la bocca

    /** Uno spostamento liscio dello spazio (nella testa raddrizzata): legge (x, y, z) e ci aggiunge il suo. */
    internal class Push(private val C: DoubleArray, private val A: DoubleArray, private val wide: DoubleArray, private val part: DoubleArray, private val stretch: Double, private val W: Double, private val R: DoubleArray?) {
        private val n = C.size / 3; private val lo = DoubleArray(3) { a -> var v = 1e300; for (i in 0 until n) v = min(v, C[i * 3 + a]); v - 3.2 * wide[0] }; private val hi = DoubleArray(3) { a -> var v = -1e300; for (i in 0 until n) v = max(v, C[i * 3 + a]); v + 3.2 * wide[0] }
        private val k0 = -1 / (2 * wide[0] * wide[0]); private val k1 = -1 / (2 * wide[1] * wide[1]); private val end0 = 25 * wide[0] * wide[0]; private val end1 = 25 * wide[1] * wide[1]
        fun move(q: DoubleArray, at: Int) {
            if (!q[at].isFinite() || !q[at + 1].isFinite() || !q[at + 2].isFinite()) return
            val u = if (R == null) q[at] else R[0] * q[at] + R[1] * q[at + 1] + R[2] * q[at + 2]; val v = if (R == null) q[at + 1] else R[3] * q[at] + R[4] * q[at + 1] + R[5] * q[at + 2]; val w = if (R == null) q[at + 2] else R[6] * q[at] + R[7] * q[at + 1] + R[8] * q[at + 2]
            val x = u / W; val y = v / W; val z = w / W / stretch; if (x < lo[0] || x > hi[0] || y < lo[1] || y > hi[1] || z < lo[2] || z > hi[2]) return
            var a = 0.0; var b = 0.0; var c = 0.0
            for (i in 0 until n) { val dx = C[i * 3] - x; val dy = C[i * 3 + 1] - y; val dz = C[i * 3 + 2] - z; val d = dx * dx + dy * dy + dz * dz; if (d > end0) continue
                val k = part[0] * exp(d * k0) + (if (d < end1) part[1] * exp(d * k1) else 0.0); a += k * A[i * 3]; b += k * A[i * 3 + 1]; c += k * A[i * 3 + 2] }
            if (R == null) { q[at] += a * W; q[at + 1] += b * W; q[at + 2] += c * W } else for (r in 0..2) q[at + r] += (R[r] * a + R[3 + r] * b + R[6 + r] * c) * W
        }
    }

    /** Lo spostamento che nei punti [C] vale circa [D] (tutti e due in [W], già girati di [R] se c'è) e lontano si spegne. [weight] = quanto ci si fida di ogni punto. */
    private fun push(C: DoubleArray, D: DoubleArray, weight: DoubleArray, wide: DoubleArray, part: DoubleArray, noise: Double, stretch: Double, W: Double, R: DoubleArray?): Push? {
        val k = weight.indices.filter { weight[it] > .03 }; val n = k.size; if (n < 20) return null
        val c = DoubleArray(n * 3) { C[k[it / 3] * 3 + it % 3] / (if (it % 3 == 2) stretch else 1.0) }; val a = DoubleArray(n * 3) { D[k[it / 3] * 3 + it % 3] }; val m = Array(n) { DoubleArray(it + 1) }
        Fields.par(n) { i -> for (j in 0..i) { var d = 0.0; for (q in 0..2) { val e = c[i * 3 + q] - c[j * 3 + q]; d += e * e }; m[i][j] = part[0] * exp(-d / (2 * wide[0] * wide[0])) + part[1] * exp(-d / (2 * wide[1] * wide[1])) + (if (i == j) noise / weight[k[i]] else 0.0) } }
        for (i in 0 until n) for (j in 0..i) {           // Cholesky: la tabella è simmetrica e positiva
            val x = m[i]; val y = m[j]; var s = x[j]; for (q in 0 until j) s -= x[q] * y[q]
            if (i == j) { if (s <= 0) return null; x[i] = sqrt(s) } else x[j] = s / y[j]
        }
        for (q in 0..2) {
            for (i in 0 until n) { var s = a[i * 3 + q]; for (j in 0 until i) s -= m[i][j] * a[j * 3 + q]; a[i * 3 + q] = s / m[i][i] }
            for (i in n - 1 downTo 0) { var s = a[i * 3 + q]; for (j in i + 1 until n) s -= m[j][i] * a[j * 3 + q]; a[i * 3 + q] = s / m[i][i] }
        }
        return Push(c, a, wide, part, stretch, W, R)
    }

    /** Il piano che passa per (x, y, z), senza farsi tirare da chi è lontano. */
    private fun plane(x: DoubleArray, y: DoubleArray, z: DoubleArray, w: DoubleArray): DoubleArray {
        val q = w.copyOf(); var co = DoubleArray(3); val on = w.indices.filter { w[it] > .1 }
        repeat(12) {
            val A = Array(3) { DoubleArray(3) }; val b = DoubleArray(3); val r = DoubleArray(3)
            for (i in x.indices) { r[0] = 1.0; r[1] = x[i]; r[2] = y[i]; for (a in 0..2) { for (c in 0..2) A[a][c] += q[i] * r[a] * r[c]; b[a] += q[i] * r[a] * z[i] } }
            for (a in 0..2) A[a][a] += 1e-9
            co = Fields.solve(A, b); val e = DoubleArray(x.size) { abs(z[it] - co[0] - co[1] * x[it] - co[2] * y[it]) }; val lim = 1.5 * Fields.median(DoubleArray(on.size) { e[on[it]] }) + 1e-9
            for (i in q.indices) { val t = max(1.0, e[i] / lim); q[i] = w[i] / (t * t) }
        }
        return co
    }

    /** Il viso corretto: i vertici nuovi ([v], come quelli del modello: Y in su), dove finisce un punto qualsiasi, gli scarti dai punti della foto prima e dopo, le misure. */
    class Made(val v: FloatArray, private val steps: List<Push>, private val R: DoubleArray, val before: Double, val after: Double, val deep: Boolean, val measures: Map<String, DoubleArray>) {
        /** Un punto del modello (Y in su) prima della correzione → dopo. */
        fun move(q: DoubleArray, at: Int) { val t = DoubleArray(3) { R[it * 3] * q[at] + R[it * 3 + 1] * q[at + 1] + R[it * 3 + 2] * q[at + 2] }; for (s in steps) s.move(t, 0); EyeFaces.back(R, t[0], t[1], t[2]).copyInto(q, at) }
        /** E al contrario: da dove viene un punto della pelle nuova. */
        fun source(p: FloatArray): FloatArray { val o = FloatArray(p.size)
            Fields.par(p.size / 3) { i -> val q = DoubleArray(3) { p[i * 3 + it].toDouble() }; val x = q.copyOf(); repeat(5) { val t = x.copyOf(); move(t, 0); for (a in 0..2) x[a] += q[a] - t[a] }; for (a in 0..2) o[i * 3 + a] = x[a].toFloat() }; return o }
        val words get() = words(measures)
        val note get() = "Fisionomia corretta sui punti della foto" + words.let { if (it.isEmpty()) "" else ": " + it.joinToString(", ") }
        val report get() = "scarto dai punti %.4f → %.4f%s".format(Locale.ROOT, before, after, if (deep) "" else ", solo di lato")
    }

    /** I punti ritrovati guardando il modello da dov'era la macchina: gira i vertici [w] (già davanti a lei) e chiama MediaPipe. */
    private fun look(b: Body, w: FloatArray, cam: Shot, px: FloatArray, find: (Pixels) -> List<FloatArray>): DoubleArray? {
        val lo = doubleArrayOf(1e300, 1e300); val hi = doubleArrayOf(-1e300, -1e300); for (i in 0 until 468) { val y = cam.photo(px[i * 3].toDouble(), px[i * 3 + 1].toDouble()); for (a in 0..1) { lo[a] = min(lo[a], y[a]); hi[a] = max(hi[a], y[a]) } }
        val v = Body(w, b.f, b.col, b.nor, b.from).view(doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 1.7 * max(hi[0] - lo[0], hi[1] - lo[1]), 900)
        val p = find(v.im).minByOrNull { q -> var x = 0.0; var y = 0.0; for (k in 0 until q.size / 3) { x += q[k * 3]; y += q[k * 3 + 1] }; hypot(x / (q.size / 3) - 450, y / (q.size / 3) - 450) } ?: return null
        return v.lift(p).copyOf(468 * 3)
    }

    /**
     * [b] = il modello; [fc] = il suo viso; [px] = i punti di quello della foto, in pixel. [painted] = i colori sono quelli veri, e dicono dov'è la pelle.
     * [eye] = come si guarda il modello (i vertici davanti alla macchina → i punti ritrovati): nelle prove si cambia, perché lì MediaPipe non c'è.
     */
    fun build(mold: FaceMold, b: Body, fc: EyeFaces.Face, px: FloatArray, find: (Pixels) -> List<FloatArray>, painted: Boolean = true,
              eye: (FloatArray, Shot) -> DoubleArray? = { w, cam -> look(b, w, cam, px, find) }): Pair<Made?, String> {
        val firm = mold.firm; val R = fc.R; var X = fc.p.copyOf(468 * 3)
        fun ok(a: DoubleArray) = firm.count { EyeFaces.finite(a, it) } >= .8 * firm.size
        if (!ok(X) || !EyeFaces.finite(X, 234, 454)) return null to "non si vede abbastanza"
        val W = sqrt((0..2).sumOf { val d = X[454 * 3 + it] - X[234 * 3 + it]; d * d }); val w = b.turned(R); val fx = DoubleArray(firm.size * 2) { px[firm[it / 2] * 3 + it % 2].toDouble() }
        fun some(a: DoubleArray) = DoubleArray(firm.size * 3) { a[firm[it / 3] * 3 + it % 3] }
        val S = mold.shape(px); val cs = Shot(some(S), fx); var cam = Shot(some(X), fx, cs.p[6]); var q = DoubleArray(0)
        repeat(2) {                              // la seconda volta il punto di vista è già quasi giusto
            val s = eye(cam.see(w), cam); if (s == null || !ok(s)) return null to "dal lato della foto il modello non mostra un viso"
            X = cam.back(s); cam = Shot(some(X), fx, cs.p[6], cam.p)
        }
        q = cam.see(X); val y = DoubleArray(468 * 2).also { o -> for (i in 0 until 468) cam.photo(px[i * 3].toDouble(), px[i * 3 + 1].toDouble()).copyInto(o, i * 2) }
        fun miss(q: DoubleArray): Double { var s = 0.0; var n = 0; for (i in firm) { val d = hypot(y[i * 2] - q[i * 3], y[i * 2 + 1] - q[i * 3 + 1]); if (d.isFinite()) { s += d; n++ } }; return s / n / W }
        val before = miss(q); if (before > .12) return null to "i punti non tornano (%.2f)".format(Locale.ROOT, before)
        // la forma ricavata dalla foto, messa davanti alla stessa macchina
        val Y = cs.see(S); val k = cs.pixels / cam.pixels; for (i in 0 until mold.n) { val u = cs.to(cam, Y[i * 3], Y[i * 3 + 1]); Y[i * 3] = u[0]; Y[i * 3 + 1] = u[1]; Y[i * 3 + 2] *= k }
        val person = cs.off < ODD; val goal = DoubleArray(468 * 3) { val a = it % 3; if (a == 2) Y[it] else { val e = y[it / 3 * 2 + a]; if (person) .5 * e + .5 * Y[it] else e } }
        fun dist(a: Int, c: Int) = hypot(Y[a * 3] - Y[c * 3], Y[a * 3 + 1] - Y[c * 3 + 1])
        val hidden = ArrayList<DoubleArray>()    // occhi coperti da occhiali: centro e raggio
        for (l in 0..1) if (fc.ahead[l] > EyeGlasses.AHEAD) { val a = EyeFaces.UP[l][0]; val c = EyeFaces.UP[l][8]; hidden.add(doubleArrayOf((Y[a * 3] + Y[c * 3]) / 2, (Y[a * 3 + 1] + Y[c * 3 + 1]) / 2, 1.15 * dist(a, c))) }
        val shut = ArrayList<DoubleArray>()      // bocca o naso dietro a una mano, un fiore, una mascherina
        if (RealMouth.ahead(fc.p, fc.expect) > .22) shut.add(doubleArrayOf(Y[13 * 3], Y[13 * 3 + 1], 1.1 * dist(61, 291)))
        if (RealNose.ahead(fc.p, fc.expect) > .26) shut.add(doubleArrayOf(Y[2 * 3], Y[2 * 3 + 1], 1.2 * dist(129, 358)))
        fun out(x: Double, y: Double, a: List<DoubleArray>) = if (a.all { hypot(x - it[0], y - it[1]) > it[2] }) 1.0 else 0.0
        // ---- di lato: ogni punto dov'è nella foto (e un po' dove lo vuole la forma, che non balla)
        val D = DoubleArray(468 * 3); val weight = DoubleArray(468); val from = DoubleArray(468 * 3)
        for (i in 0 until 468) {
            if (!EyeFaces.finite(q, i)) continue
            var dx = (goal[i * 3] - q[i * 3]) / W; var dy = (goal[i * 3 + 1] - q[i * 3 + 1]) / W; val l = hypot(dx, dy); if (l > FAR) continue
            weight[i] = (if (i in INSIDE) .05 else 1.0) * (.15 + .85 * out(goal[i * 3], goal[i * 3 + 1], shut)); val s = min(1.0, LIMIT / max(l, 1e-12)) / cam.lens(q[i * 3 + 2]); dx *= s; dy *= s
            for (a in 0..2) { D[i * 3 + a] = cam.R[a] * dx + cam.R[3 + a] * dy; from[i * 3 + a] = X[i * 3 + a] / W }
        }
        val side = push(from, D, weight, doubleArrayOf(.40, .14), doubleArrayOf(.6, .4), .03, 1.6, W, null) ?: return null to "non si vede abbastanza"
        val steps = arrayListOf(side); fun moved(s: List<Push>) = FloatArray(w.size).also { o -> Fields.par(w.size / 3) { i -> val t = DoubleArray(3) { w[i * 3 + it].toDouble() }; for (g in s) g.move(t, 0); for (a in 0..2) o[i * 3 + a] = t[a].toFloat() } }
        // ---- in profondità: verso la forma, tolta la pendenza (la testa guarda dove guardava)
        if (person) deeper(mold, b, cam, cam.see(moved(steps)), Y, cs, Fields.median(DoubleArray(468) { q[it * 3 + 2] }.filter { it.isFinite() }.toDoubleArray()), W, painted, hidden + shut, ::out)?.let { steps.add(it) }
        // ---- com'è venuto: si riguarda dallo stesso punto, e si tiene se i punti sono al loro posto e la pelle non si è piegata
        val mid = DoubleArray(3) { a -> Fields.median(DoubleArray(468) { X[it * 3 + a] }.filter { it.isFinite() }.toDoubleArray()) }
        while (steps.isNotEmpty()) {
            val now = moved(steps); val s = eye(cam.see(now), cam); val after = if (s != null && ok(s)) miss(s) else 9.0
            if (after < max(1.1 * before, .006) && folded(w, now, b.f, mid, 1.1 * W) < .01) {
                val v = FloatArray(w.size); Fields.par(w.size / 3) { i -> if ((0..2).all { now[i * 3 + it] == w[i * 3 + it] }) for (a in 0..2) v[i * 3 + a] = b.v[i * 3 + a] else { val t = EyeFaces.back(R, now[i * 3].toDouble(), now[i * 3 + 1].toDouble(), now[i * 3 + 2].toDouble()); for (a in 0..2) v[i * 3 + a] = t[a].toFloat() } }
                return Made(v, steps, R, before, after, steps.size > 1, compare(X, cam.back(s!!), cam.back(goal))) to ""
            }
            steps.removeAt(steps.size - 1)
        }
        return null to "non migliora"
    }

    private fun deeper(mold: FaceMold, b: Body, cam: Shot, w: FloatArray, Y: DoubleArray, cs: Shot, z0: Double, W: Double, painted: Boolean, no: List<DoubleArray>, out: (Double, Double, List<DoubleArray>) -> Double): Push? {
        val m = mold.skin; fun c(i: Int, a: Int) = Y[(468 + i) * 3 + a]
        var x0 = 1e300; var y0 = 1e300; var x1 = -1e300; var y1 = -1e300; for (i in 0 until m) { x0 = min(x0, c(i, 0)); x1 = max(x1, c(i, 0)); y0 = min(y0, c(i, 1)); y1 = max(y1, c(i, 1)) }
        val n = 360; val st = (max(x1 - x0, y1 - y0) + .1 * W) / (n - 1); x0 -= .05 * W; y0 -= .05 * W; val far = z0 - .6 * W; val near = IntList(1 shl 15)
        for (t in 0 until b.tris) { val i = b.f[t * 3] * 3; val j = b.f[t * 3 + 1] * 3; val l = b.f[t * 3 + 2] * 3; if (max(w[i + 2], max(w[j + 2], w[l + 2])) > far) near.add(t) }
        val B = Body(w, b.f, b.col, b.nor, b.from); val fr = B.front(w, near.toArray(), x0, y0, st, n)
        val z = DoubleArray(m); val seen = BooleanArray(m); val lit = BooleanArray(m); val col = DoubleArray(m * 3); val win = DoubleArray(25)
        for (i in 0 until m) {
            val a = ((c(i, 0) - x0) / st).roundToInt().coerceIn(0, n - 1); val e = ((c(i, 1) - y0) / st).roundToInt().coerceIn(0, n - 1); var s = 0
            for (dy in -2..2) for (dx in -2..2) { val k = (e + dy).coerceIn(0, n - 1) * n + (a + dx).coerceIn(0, n - 1); win[s++] = if (fr.seen(k)) fr.z[k].toDouble() else -1e6 }
            win.sort(); z[i] = win[19]; seen[i] = z[i] > -1e5; val k = e * n + a         // un guscio bucherellato si legge dalla pelle, non dai fori
            if (seen[i] && fr.seen(k)) { lit[i] = true; for (q in 0..2) col[i * 3 + q] = B.read(b.col, fr, k, q).toDouble() }
        }
        val sure = BooleanArray(m) { lit[it] && mold.inner[it] > .6 && mold.dark[it] < .1 }; val skin = DoubleArray(m) { 1.0 }
        if (painted && sure.count { it } > 40) {
            val l = DoubleArray(m * 3) { ln(toLight(col[it].toFloat().coerceIn(0f, 1f)) + .02) }
            fun lum(i: Int) = (l[i * 3] + l[i * 3 + 1] + l[i * 3 + 2]) / 3
            fun hue(i: Int) = l[i * 3] - l[i * 3 + 1]
            val s = (0 until m).filter { sure[it] }; val a = Fields.median(DoubleArray(s.size) { lum(s[it]) }); val h = Fields.median(DoubleArray(s.size) { hue(s[it]) })
            for (i in 0 until m) skin[i] = if (lit[i]) max((1 - Fields.smooth((abs(lum(i) - a) - .55) / .5)) * (1 - Fields.smooth((abs(hue(i) - h) - .30) / .3)), mold.dark[i]) else 0.0
        }
        val weight = DoubleArray(m) { i -> if (!seen[i]) 0.0 else { val f = cs.R[6] * mold.nor[i * 3] + cs.R[7] * mold.nor[i * 3 + 1] + cs.R[8] * mold.nor[i * 3 + 2]; mold.inner[i] * ((f - .15) / .35).coerceIn(0.0, 1.0) * out(c(i, 0), c(i, 1), no) * (.12 + .88 * skin[i]) } }
        if (weight.count { it > .3 } <= 60) return null
        val x = DoubleArray(m) { c(it, 0) / W }; val y = DoubleArray(m) { c(it, 1) / W }; val d = DoubleArray(m) { if (seen[it]) (c(it, 2) - z[it]) / W else 0.0 }; val co = plane(x, y, d, weight)
        for (i in 0 until m) { d[i] -= co[0] + co[1] * x[i] + co[2] * y[i]; if (d[i] <= -(if (skin[i] > .5) .13 else FRONT) || d[i] >= BEHIND) weight[i] = 0.0; d[i] = d[i].coerceIn(-LIMIT, LIMIT) * W }
        val a = cam.back(DoubleArray(m * 3) { when (it % 3) { 2 -> z[it / 3]; else -> c(it / 3, it % 3) } }); val e = cam.back(DoubleArray(m * 3) { when (it % 3) { 2 -> z[it / 3] + d[it / 3]; else -> c(it / 3, it % 3) } })
        val r = cam.R; fun turn(v: DoubleArray) = DoubleArray(v.size) { val i = it / 3 * 3; val q = it % 3 * 3; (r[q] * v[i] + r[q + 1] * v[i + 1] + r[q + 2] * v[i + 2]) / W }
        return push(turn(a), turn(DoubleArray(m * 3) { e[it] - a[it] }), weight, doubleArrayOf(.16, .075), doubleArrayOf(.5, .5), .05, 2.5, W, r)
    }

    /** Quanta pelle attorno a [mid] si è girata su sé stessa. */
    private fun folded(a: FloatArray, b: FloatArray, f: IntArray, mid: DoubleArray, r: Double): Double {
        var all = 0.0; var bad = 0.0; val u = DoubleArray(3); val v = DoubleArray(3)
        fun nor(p: FloatArray, t: Int, o: DoubleArray) { val i = f[t * 3] * 3; val j = f[t * 3 + 1] * 3; val k = f[t * 3 + 2] * 3; val ax = (p[j] - p[i]).toDouble(); val ay = (p[j + 1] - p[i + 1]).toDouble(); val az = (p[j + 2] - p[i + 2]).toDouble(); val bx = (p[k] - p[i]).toDouble(); val by = (p[k + 1] - p[i + 1]).toDouble(); val bz = (p[k + 2] - p[i + 2]).toDouble()
            o[0] = ay * bz - az * by; o[1] = az * bx - ax * bz; o[2] = ax * by - ay * bx }
        for (t in 0 until f.size / 3) { val i = f[t * 3] * 3; if (abs(a[i] - mid[0]) > r || abs(a[i + 1] - mid[1]) > r || abs(a[i + 2] - mid[2]) > r) continue
            nor(a, t, u); nor(b, t, v); val l = sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]); all += l; if (u[0] * v[0] + u[1] * v[1] + u[2] * v[2] < 0) bad += l }
        return bad / max(all, 1e-20)
    }

    // ------------------------------------------------------------------ le misure
    /** Una proporzione: come si misura (punti raddrizzati, altezza glabella-menton, larghezza fra gli zygion), che cosa è cresciuto o calato, di quanto deve cambiare perché si noti (null = è una differenza, non un rapporto). */
    private class Measure(val name: String, val more: String, val less: String, val least: Double?, val of: (DoubleArray, Double, Double) -> Double)
    private fun len(P: DoubleArray, a: Int, b: Int) = sqrt((0..2).sumOf { val d = P[a * 3 + it] - P[b * 3 + it]; d * d })
    /** Quanto i punti [k] stanno davanti alla retta glabella-subnasale, di profilo: così non conta se la testa guarda un po' in su o in giù. */
    private fun z(P: DoubleArray, vararg k: Int): Double { val y = P[2 * 3 + 1] - P[9 * 3 + 1]; val z = P[2 * 3 + 2] - P[9 * 3 + 2]; return k.sumOf { (P[it * 3 + 1] - P[9 * 3 + 1]) * z - (P[it * 3 + 2] - P[9 * 3 + 2]) * y } / k.size / hypot(y, z) }
    private val MEASURES = listOf(
        Measure("viso", "viso più largo", "viso più stretto", .025) { _, a, z -> z / a },
        Measure("terzo inferiore", "mento più lungo", "mento più corto", .03) { P, a, _ -> (P[2 * 3 + 1] - P[152 * 3 + 1]) / a },
        Measure("mascella", "mascella più larga", "mascella più stretta", .025) { P, _, z -> len(P, 172, 397) / z },
        Measure("fronte", "fronte più larga", "fronte più stretta", .03) { P, _, z -> len(P, 103, 332) / z },
        Measure("distanza degli occhi", "occhi più distanti", "occhi più vicini", .03) { P, _, z -> len(P, 133, 362) / z },
        Measure("larghezza degli occhi", "occhi più grandi", "occhi più piccoli", .04) { P, _, z -> (len(P, 33, 133) + len(P, 263, 362)) / 2 / z },
        Measure("lunghezza del naso", "naso più lungo", "naso più corto", .03) { P, a, _ -> (P[168 * 3 + 1] - P[2 * 3 + 1]) / a },
        Measure("larghezza del naso", "naso più largo", "naso più stretto", .04) { P, _, z -> len(P, 129, 358) / z },
        Measure("sporgenza del naso", "naso più sporgente", "naso meno sporgente", .08) { P, _, z -> (z(P, 4) - z(P, 129, 358)) / z },
        Measure("bocca", "bocca più larga", "bocca più stretta", .04) { P, _, z -> len(P, 61, 291) / z },
        Measure("orbite", "occhi più incassati", "occhi meno incassati", null) { P, _, z -> (z(P, 105, 334) - z(P, 159, 145, 386, 374)) / z },
        Measure("mento", "mento più avanti", "mento più indietro", null) { P, _, z -> z(P, 199) / z })

    /** Le proporzioni di un viso raddrizzato. */
    fun measure(P: DoubleArray): Map<String, Double> {
        val a = P[9 * 3 + 1] - P[152 * 3 + 1]; val z = len(P, 234, 454); if (!a.isFinite() || !z.isFinite() || a <= 0 || z <= 0) return emptyMap()
        return MEASURES.mapNotNull { m -> m.of(P, a, z).takeIf { it.isFinite() }?.let { m.name to it } }.toMap(LinkedHashMap())
    }
    private fun compare(a: DoubleArray, b: DoubleArray, c: DoubleArray): Map<String, DoubleArray> { val x = measure(a); val y = measure(b); val z = measure(c); return x.filterKeys { it in y && it in z }.mapValuesTo(LinkedHashMap()) { doubleArrayOf(it.value, y.getValue(it.key), z.getValue(it.key)) } }

    /** Che cosa è cambiato, a parole, dal cambiamento più grosso. */
    fun words(m: Map<String, DoubleArray>, most: Int = 4): List<String> = MEASURES.mapNotNull { q ->
        val (a, b) = m[q.name] ?: return@mapNotNull null; val d = if (q.least == null) b - a else if (a > 0) b / a - 1 else 0.0; val s = q.least ?: .02
        if (abs(d) < s) null else abs(d) / s to (if (d < 0) q.less else q.more) + (if (q.least == null) "" else " del ${(abs(d) * 100).roundToInt()}%")
    }.sortedByDescending { it.first }.take(most).map { it.second }

    /** Quello che resta scritto nel GLB per un viso: i punti anatomici (metri, Y in su) e le sue misure. */
    fun card(fc: EyeFaces.Face, made: Made?, why: String): Map<String, Any?> {
        val at = LinkedHashMap<String, Any>()
        for ((name, k) in POINTS) for ((l, i) in k.withIndex()) if (EyeFaces.finite(fc.p, i)) at[name + (if (k.size == 1) "" else if (l == 0) " destro" else " sinistro")] = EyeFaces.back(fc.R, fc.p[i * 3], fc.p[i * 3 + 1], fc.p[i * 3 + 2]).map { round(it / 1000, 1e6) }
        val o = linkedMapOf<String, Any?>("punti" to at, "misure" to measure(fc.p).mapValues { round(it.value, 1e4) }, "esito" to (made?.report ?: why))
        if (made != null) o["prima_dopo_foto"] = made.measures.mapValues { m -> m.value.map { round(it, 1e4) } }
        return o
    }
    private fun round(x: Double, k: Double) = Math.round(x * k) / k
}
