package it.nik.foto3d.mesh

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Lo stampo del naso (assets/naso/naso.bin, lo stesso file del PC): la forma media di scansioni vere, dorso, punta, ali, columella e le due narici cave, con le
 * forme che può prendere. Viene da ICT-FaceKit (USC ICT, licenza MIT). Centimetri, Y in su.
 */
internal class NoseMold private constructor(t: MoldFile) {
    val poses = t.head.getJSONArray("pose").let { a -> List(a.length()) { a.getString(it) } }
    /** Da un'ala all'altra. */
    val wide = t.head.getDouble("larga")
    val P = t.f("P"); val n = P.size / 3
    private val F = t.s("F")
    /** Centimetri dall'orlo della narice lungo la pelle: oltre 0 dentro, sotto 0 fuori. */
    val deep = t.f("cavo")
    /** Il raccordo con la pelle del modello: 0 sul naso, 1 dove finisce. */
    val join = t.f("racc")
    /** Le pieghe attorno alle ali, e dove la pelle è grassa (punta e ali). */
    val crease = t.u("solco").let { a -> FloatArray(a.size) { a[it] / 255f } }; val oil = t.u("grasso").let { a -> FloatArray(a.size) { a[it] / 255f } }
    /** I punti dentro le narici, ognuno coi quattro punti di pelle che segue. */
    val sac = t.s("sacca"); val sacI = t.s("sacca_i"); val sacW = t.f("sacca_w")
    val within = BooleanArray(n).also { a -> for (i in sac) a[i] = true }
    /** I punti di MediaPipe sullo stampo: numero, triangolo, pesi. */
    val lm = t.s("lm"); private val lmI = t.s("lm_i"); private val lmW = t.f("lm_w")
    /** L'orlo delle narici: prima metà la destra. */
    val rim = t.s("orlo")
    val shapes = t.shapes(n); val many = shapes.size / P.size
    val coarse = IntArray(F.size / 4 * 6) { val k = it / 6 * 4; F[k + when (it % 6) { 0, 3 -> 0; 1 -> 1; 2, 4 -> 2; else -> 3 }] }
    val nor = Body.normals(P, coarse)
    /** Chi è vicino a chi, sulla maglia grossa. */
    val pairs: IntArray = HashSet<Long>().let { s -> for (q in 0 until F.size / 4) for (c in 0..3) { val a = F[q * 4 + c]; val b = F[q * 4 + (c + 1) % 4]; s.add((min(a, b).toLong() shl 32) or max(a, b).toLong()) }
        s.sorted().let { l -> IntArray(l.size * 2) { if (it % 2 == 0) (l[it / 2] ushr 32).toInt() else l[it / 2].toInt() } } }

    val face = MouthMold.Part(F, n, 2)
    private fun fine(a: FloatArray, k: Int) = face.fine(DoubleArray(a.size) { a[it].toDouble() }, k)
    // gli stessi campi sulla maglia fitta; [X] = il punto sullo stampo di partenza, dove il posto di ogni cosa è sempre lo stesso
    val X = fine(P, 3); val deepF = fine(deep, 1); val joinF = fine(join, 1); val creaseF = fine(crease, 1); val oilF = fine(oil, 1)
    /** Quanto è spessa, nello stampo, la pelle fra ogni punto della narice e quella di fuori. */
    val wall: DoubleArray
    /** Coordinate della texture sui punti fitti, 0-1, con V in giù; [tall] = altezza / larghezza. */
    val uv: FloatArray; val tall: Double

    init {
        val q = fine(t.f("uv"), 2); val lo = doubleArrayOf(1e9, 1e9); val hi = doubleArrayOf(-1e9, -1e9)
        for (i in q.indices) { lo[i % 2] = min(lo[i % 2], q[i]); hi[i % 2] = max(hi[i % 2], q[i]) }
        tall = (hi[1] - lo[1]) / (hi[0] - lo[0]); uv = FloatArray(q.size) { val c = it % 2; val x = (q[it] - lo[c]) / (hi[c] - lo[c]); (if (c == 0) x else 1 - x).toFloat() }
        val s = (0 until deepF.size).filter { deepF[it] > 0 }.toIntArray(); val w = walls(X, Body.normals(FloatArray(X.size) { X[it].toFloat() }, face.tris), outside(), s)
        wall = DoubleArray(deepF.size); for (i in s.indices) wall[s[i]] = min(w[i * 4], .5)
    }

    /** I punti dentro alle narici, ognuno coi 90 più vicini e quanto lo trascinano: un canale spinto da un punto solo si accartoccia. */
    class Near(val points: IntArray, val k: Int, val i: IntArray, val w: DoubleArray)
    val near by lazy {
        val q = (0 until deepF.size).filter { deepF[it] > .04 }.toIntArray(); val K = min(90, q.size); val who = IntArray(q.size * K); val w = DoubleArray(q.size * K)
        Fields.par(q.size) { a -> val d = DoubleArray(K) { 1e300 }; val m = IntArray(K); var t = 0.0; val x = X[q[a] * 3]; val y = X[q[a] * 3 + 1]; val z = X[q[a] * 3 + 2]
            for (b in q.indices) { val i = q[b] * 3; val e = (X[i] - x) * (X[i] - x) + (X[i + 1] - y) * (X[i + 1] - y) + (X[i + 2] - z) * (X[i + 2] - z); if (e < d[K - 1]) { var k = K - 1; while (k > 0 && d[k - 1] > e) { d[k] = d[k - 1]; m[k] = m[k - 1]; k-- }; d[k] = e; m[k] = b } }
            for (k in 0 until K) { who[a * K + k] = m[k]; w[a * K + k] = exp(-d[k] / (.26 * .26)); t += w[a * K + k] }; for (k in 0 until K) w[a * K + k] /= t }
        Near(q, K, who, w)
    }

    /** La pelle che le narici non devono bucare: punta, ali e dorso. Vicino all'orlo dentro e fuori sono la stessa piega, e il fondo poggia sul labbro. */
    fun outside() = (0 until deepF.size).filter { deepF[it] < -.32 && X[it * 3 + 1] > -.45 }.toIntArray()

    /** Quanto è spessa la pelle fra i punti [q] e la superficie di fuori ([out]), e da che parte sta il fuori: quattro numeri per punto. Sotto zero sono usciti. */
    fun walls(V: DoubleArray, N: FloatArray, out: IntArray, q: IntArray): DoubleArray {
        val o = DoubleArray(q.size * 4); val K = 5
        Fields.par(q.size) { a ->
            val x = V[q[a] * 3]; val y = V[q[a] * 3 + 1]; val z = V[q[a] * 3 + 2]; val d = DoubleArray(K) { 1e300 }; val w = IntArray(K)
            for (i in out) { val dx = V[i * 3] - x; val dy = V[i * 3 + 1] - y; val dz = V[i * 3 + 2] - z; val e = dx * dx + dy * dy + dz * dz
                if (e < d[K - 1]) { var k = K - 1; while (k > 0 && d[k - 1] > e) { d[k] = d[k - 1]; w[k] = w[k - 1]; k-- }; d[k] = e; w[k] = i } }
            val m = DoubleArray(3); val c = DoubleArray(3); for (i in w) for (r in 0..2) { m[r] += N[i * 3 + r] / K.toDouble(); c[r] += V[i * 3 + r] / K }
            val l = max(sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]), 1e-9); for (r in 0..2) m[r] /= l
            o[a * 4] = (c[0] - x) * m[0] + (c[1] - y) * m[1] + (c[2] - z) * m[2]; for (r in 0..2) o[a * 4 + 1 + r] = m[r]
        }
        return o
    }

    /** La coordinata del punto [k] di MediaPipe su una forma: [at] dà quella di un punto dello stampo. */
    fun mark(k: Int, at: (Int) -> Double) = at(lmI[k * 3]) * lmW[k * 3] + at(lmI[k * 3 + 1]) * lmW[k * 3 + 1] + at(lmI[k * 3 + 2]) * lmW[k * 3 + 2]

    companion object { fun read(d: ByteArray) = NoseMold(MoldFile(d)) }
}

/** Lo stampo nella forma di un naso preciso. */
internal object NoseFit {
    val WINGS = intArrayOf(129, 358); const val TIP = 4; const val BASE = 2
    // quanto contano i punti del viso: narici e ali di più, i dintorni solo per la scala
    private val STRONG = mapOf(1 to 1.2, 4 to 1.2, 2 to 1.2, 94 to 1.0, 19 to 1.0, 129 to 1.4, 358 to 1.4, 98 to 1.2, 327 to 1.2, 64 to 1.2, 294 to 1.2, 48 to 1.2, 278 to 1.2, 97 to 1.1, 326 to 1.1)
    private val WEAK = setOf(36, 266, 101, 330, 100, 329, 120, 349, 121, 350, 206, 426, 203, 423, 142, 371, 165, 391, 167, 393, 164, 47, 277)

    /** [v] = i punti dello stampo nella testa raddrizzata; [rest] = lo scarto medio dai punti del viso, in nasi; [cm] = quanto è lungo lì un centimetro. */
    class Fitted(val v: DoubleArray, val rest: Double, val cm: Double, val poses: Map<String, Double>)

    /** [T] = dove vanno i punti di MediaPipe (x, y; NaN = non si sa); [high] = quota e affidabilità 0-1 della pelle del modello in un punto; [z0] = una quota lì in mezzo. */
    fun fit(m: NoseMold, T: DoubleArray, L: Double, z0: Double, high: (Double, Double) -> DoubleArray): Fitted {
        val n = m.n; val nf = m.many; val np = m.poses.size; val nx = nf + 4; val nl = m.lm.size; val cm = m.wide / L
        val w = DoubleArray(nl) { k -> if (T[k * 2].isFinite() && T[k * 2 + 1].isFinite()) STRONG[m.lm[k]] ?: if (m.lm[k] in WEAK) .35 else .8 else 0.0 }; val ws = w.sum()
        val c0 = DoubleArray(2) { c -> (0 until nl).sumOf { if (w[it] > 0) T[it * 2 + c] * w[it] else 0.0 } / ws }
        // i punti della superficie: davanti, lontano dalle narici, uno ogni due
        val skin = (0 until n).filter { m.nor[it * 3 + 2] > .30f && m.deep[it] < -.28f && m.join[it] < 1.1f }.filterIndexed { i, _ -> i % 2 == 0 }.toIntArray()
        val ws0 = DoubleArray(skin.size) { ((m.nor[skin[it] * 3 + 2] - .30) / .4).coerceIn(0.0, 1.0) * (if (m.crease[skin[it]] > 90 / 255f) .4 else 1.0) }
        var x = DoubleArray(nx) { if (it == nf) 1.0 else 0.0 }; val lo = DoubleArray(nx) { if (it < np) 0.0 else if (it < nf) -2.6 else if (it == nf) .6 else -99.0 }; val hi = DoubleArray(nx) { if (it < np) 1.0 else if (it < nf) 2.6 else if (it == nf) 1.7 else 99.0 }
        val V = DoubleArray(n * 3)
        fun shape() { for (i in V.indices) V[i] = m.P[i].toDouble(); for (q in 0 until nf) if (x[q] != 0.0) { val o = q * n * 3; for (i in V.indices) V[i] += x[q] * m.shapes[o + i] } }
        // a·T − u = P + Σ x·forme, nelle tre direzioni
        val A0 = Array(nx) { DoubleArray(nx) }; val B0 = DoubleArray(nx); val row = DoubleArray(nx)
        fun add(A: Array<DoubleArray>, B: DoubleArray, y: Double) { for (i in 0 until nx) if (row[i] != 0.0) { B[i] += row[i] * y; for (j in 0 until nx) A[i][j] += row[i] * row[j] }; row.fill(0.0) }
        for (c in 0..1) for (k in 0 until nl) if (w[k] > 0) {
            for (q in 0 until nf) row[q] = w[k] * m.mark(k) { m.shapes[(q * n + it) * 3 + c].toDouble() }
            row[nf] = -w[k] * (T[k * 2 + c] - c0[c]) * cm; row[nf + 1 + c] = -w[k]; add(A0, B0, -w[k] * m.mark(k) { m.P[it * 3 + c].toDouble() })
        }
        for (q in 0 until nf) { val f = if (q < np) .9 else .30; A0[q][q] += f * f }; A0[nf + 3][nf + 3] += 1e-8
        for (round in 0 until 5) {
            val A = Array(nx) { A0[it].copyOf() }; val B = B0.copyOf()
            if (round > 0) {
                shape(); val a = x[nf]; val z = DoubleArray(skin.size); val ok = DoubleArray(skin.size)
                for ((i, k) in skin.withIndex()) { val h = high((V[k * 3] - x[nf + 1]) / (a * cm) + c0[0], (V[k * 3 + 1] - x[nf + 2]) / (a * cm) + c0[1]); z[i] = (h[0] - z0) * cm; ok[i] = h[1] }
                val r = DoubleArray(skin.size) { if (round > 1) V[skin[it] * 3 + 2] - a * z[it] - x[nf + 3] else 0.0 }; val mid = if (round > 1) Fields.median(r) else 0.0
                for ((i, k) in skin.withIndex()) { val p = .30 * ws0[i] * ok[i] / max(1.0, abs(r[i] - mid) / .20); if (p <= 0) continue
                    for (q in 0 until nf) row[q] = p * m.shapes[(q * n + k) * 3 + 2]; row[nf] = -p * z[i]; row[nf + 3] = -p; add(A, B, -p * m.P[k * 3 + 2]) }
            }
            x = MouthFit.bounded(A, B, lo, hi, x)
        }
        shape(); val k3 = 1 / (x[nf] * cm)
        for (i in 0 until n) { for (c in 0..1) V[i * 3 + c] = (V[i * 3 + c] - x[nf + 1 + c]) * k3 + c0[c]; V[i * 3 + 2] = (V[i * 3 + 2] - x[nf + 3]) * k3 + z0 }
        // quel che resta: ogni punto tira la pelle che ha attorno, ma non tutto (i punti sbagliano di mezzo millimetro)
        val rest = DoubleArray(nl * 2) { if (w[it / 2] > 0) T[it] - m.mark(it / 2) { q -> V[q * 3 + it % 2] } else 0.0 }; val at = DoubleArray(nl * 3) { m.mark(it / 3) { q -> m.P[q * 3 + it % 3].toDouble() } }; val move = DoubleArray(n * 2)
        Fields.par(n) { i -> var s = 1.5; for (k in 0 until nl) { var d = 0.0; for (c in 0..2) { val e = m.P[i * 3 + c] - at[k * 3 + c]; d += e * e }; val g = exp(-d / (2 * .42 * .42)) * w[k]; s += g; for (c in 0..1) move[i * 2 + c] += g * rest[k * 2 + c] }; for (c in 0..1) move[i * 2 + c] /= s }
        shift(m, V, move)
        return Fitted(V, (0 until nl).sumOf { hypot(rest[it * 2], rest[it * 2 + 1]) * w[it] } / ws / L, k3, (0 until np).filter { x[it] > .12 }.associate { m.poses[it] to x[it] })
    }

    /** Sposta la pelle in x e y; le narici seguono quella che hanno fuori. */
    fun shift(m: NoseMold, V: DoubleArray, move: DoubleArray) {
        for (i in 0 until m.n) if (!m.within[i]) for (c in 0..1) V[i * 3 + c] += move[i * 2 + c]
        for ((k, i) in m.sac.withIndex()) for (c in 0..1) { var s = 0.0; for (q in 0..3) s += m.sacW[k * 4 + q] * move[m.sacI[k * 4 + q] * 2 + c]; V[i * 3 + c] += s }
    }

    /** Lo spostamento più liscio lungo la maglia che passa vicino a quelli noti: minimo di Σ peso·(d−noto)² + [mu]·Σ (differenze fra vicini)². */
    fun spread(known: DoubleArray, w: DoubleArray, pairs: IntArray, mu: Double): DoubleArray {
        val n = known.size; val diag = DoubleArray(n) { w[it] + 1e-6 }; for (i in pairs) diag[i] += mu
        fun mul(x: DoubleArray): DoubleArray { val o = DoubleArray(n) { diag[it] * x[it] }; for (e in 0 until pairs.size / 2) { val a = pairs[e * 2]; val b = pairs[e * 2 + 1]; o[a] -= mu * x[b]; o[b] -= mu * x[a] }; return o }
        val x = DoubleArray(n); val r = DoubleArray(n) { w[it] * known[it] }; val z = DoubleArray(n) { r[it] / diag[it] }; val p = z.copyOf(); var rz = (0 until n).sumOf { r[it] * z[it] }; val end = rz * 1e-16
        for (round in 0 until 1500) { if (rz <= end || rz == 0.0) break
            val q = mul(p); val a = rz / (0 until n).sumOf { p[it] * q[it] }; for (i in 0 until n) { x[i] += a * p[i]; r[i] -= a * q[i]; z[i] = r[i] / diag[i] }
            val s = (0 until n).sumOf { r[it] * z[it] }; val b = s / rz; rz = s; for (i in 0 until n) p[i] = z[i] + b * p[i] }
        return x
    }
}
