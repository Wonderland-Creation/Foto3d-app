package it.nik.foto3d.mesh

import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.Inflater
import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Un passo di Catmull-Clark: da [n] punti e facce [f] (quattro numeri l'una, −1 in fondo = triangolo) a quattro volte tante. È tutto lineare, quindi vale per le
 * posizioni come per ogni altra misura dei punti. Stessa numerazione di server/bocca.py: prima i punti vecchi, poi uno per lato, poi uno per faccia.
 */
internal class Subdivision(private val f: IntArray, val n: Int) {
    private val nf = f.size / 4
    private val start = IntArray(nf + 1)
    private val v: IntArray; private val at: IntArray
    private val lo: IntArray; private val hi: IntArray; private val many: IntArray
    val quads: IntArray
    val size: Int

    init {
        for (q in 0 until nf) start[q + 1] = start[q] + if (f[q * 4 + 3] < 0) 3 else 4
        val nc = start[nf]
        v = IntArray(nc); at = IntArray(nc); val prev = IntArray(nc); val key = LongArray(nc)
        fun k(a: Int, b: Int) = (min(a, b).toLong() shl 32) or max(a, b).toLong()
        for (q in 0 until nf) {
            val m = start[q + 1] - start[q]
            for (c in 0 until m) { val i = start[q] + c; v[i] = f[q * 4 + c]; prev[i] = f[q * 4 + (c + m - 1) % m]; key[i] = k(v[i], f[q * 4 + (c + 1) % m]) }
        }
        val s = key.sortedArray(); var ne = 0
        for (i in s.indices) if (i == 0 || s[i] != s[i - 1]) s[ne++] = s[i]
        lo = IntArray(ne) { (s[it] ushr 32).toInt() }; hi = IntArray(ne) { s[it].toInt() }; many = IntArray(ne)
        val behind = IntArray(nc)
        for (i in 0 until nc) { at[i] = s.binarySearch(key[i], 0, ne); many[at[i]]++; behind[i] = s.binarySearch(k(prev[i], v[i]), 0, ne) }
        size = n + ne + nf
        quads = IntArray(nc * 4)
        for (q in 0 until nf) for (i in start[q] until start[q + 1]) { quads[i * 4] = v[i]; quads[i * 4 + 1] = n + at[i]; quads[i * 4 + 2] = n + ne + q; quads[i * 4 + 3] = n + behind[i] }
    }

    /** I valori [a] ([k] numeri per punto) sui punti nuovi. */
    fun apply(a: DoubleArray, k: Int): DoubleArray {
        val ne = lo.size; val o = DoubleArray(size * k); val oe = n * k; val of = (n + ne) * k
        for (q in 0 until nf) { val m = start[q + 1] - start[q]; for (i in start[q] until start[q + 1]) for (c in 0 until k) o[of + q * k + c] += a[v[i] * k + c] / m }
        val mid = DoubleArray(ne * k) { (a[lo[it / k] * k + it % k] + a[hi[it / k] * k + it % k]) / 2 }
        for (q in 0 until nf) for (i in start[q] until start[q + 1]) for (c in 0 until k) o[oe + at[i] * k + c] += o[of + q * k + c]
        for (e in 0 until ne) for (c in 0 until k) { val j = oe + e * k + c; o[j] = if (many[e] == 1) mid[e * k + c] else .5 * mid[e * k + c] + .25 * o[j] }
        // punti vecchi: (media delle facce + 2 media dei lati + (g−3) sé) / g; sul bordo ⅛ 6⁄8 ⅛; quelli che nessuna faccia usa restano
        val g = IntArray(n); val gl = IntArray(n); val edge = BooleanArray(n); val vf = DoubleArray(n * k); val ve = DoubleArray(n * k); val vo = DoubleArray(n * k)
        for (q in 0 until nf) for (i in start[q] until start[q + 1]) { g[v[i]]++; for (c in 0 until k) vf[v[i] * k + c] += o[of + q * k + c] }
        for (e in 0 until ne) for (p in intArrayOf(lo[e], hi[e])) {
            gl[p]++; for (c in 0 until k) ve[p * k + c] += mid[e * k + c]
            if (many[e] == 1) { edge[p] = true; for (c in 0 until k) vo[p * k + c] += mid[e * k + c] }
        }
        for (p in 0 until n) for (c in 0 until k) {
            val j = p * k + c
            o[j] = if (edge[p]) .25 * vo[j] + .5 * a[j] else if (g[p] == 0) a[j] else (vf[j] / g[p] + 2 * ve[j] / gl[p] + (g[p] - 3) * a[j]) / g[p]
        }
        return o
    }

    /** Per ogni punto nuovo un numero intero preso da uno dei punti da cui nasce: per pezzi separati è quello del pezzo. */
    fun carry(a: IntArray) = IntArray(size) { if (it < n) a[it] else if (it < n + lo.size) a[lo[it - n]] else a[v[start[it - n - lo.size]]] }
}

/** Un file di stampo (bocca.bin, naso.bin): intestazione JSON e tabelle di numeri compresse. */
internal class MoldFile(d: ByteArray) {
    val head: JSONObject
    private val b: ByteBuffer
    private val where = HashMap<String, IntArray>()       // dove comincia ogni tabella, e quanti numeri ha

    init {
        require(d.size > 8 && d[0] == 'F'.code.toByte() && d[1] == 'D'.code.toByte()) { "non è un file di stampo" }
        val k = ByteBuffer.wrap(d).order(ByteOrder.LITTLE_ENDIAN).getInt(4); head = JSONObject(String(d, 8, k, Charsets.UTF_8))
        val o = java.io.ByteArrayOutputStream(d.size * 3); val i = Inflater(); val t = ByteArray(1 shl 16); i.setInput(d, 8 + k, d.size - 8 - k)
        while (!i.finished()) { val m = i.inflate(t); if (m == 0 && (i.needsInput() || i.needsDictionary())) break; o.write(t, 0, m) }
        i.end(); b = ByteBuffer.wrap(o.toByteArray()).order(ByteOrder.LITTLE_ENDIAN)
        val a = head.getJSONArray("tabelle"); var at = 0
        for (x in 0 until a.length()) {
            val r = a.getJSONArray(x); val s = r.getJSONArray(2); var q = 1; for (y in 0 until s.length()) q *= s.getInt(y)
            where[r.getString(0)] = intArrayOf(at, q); at += q * r.getString(1).takeLast(1).toInt()
        }
    }

    fun size(k: String) = where[k]!![1]
    fun f(k: String): FloatArray { val (o, q) = where[k]!!; return FloatArray(q) { b.getFloat(o + it * 4) } }
    fun s(k: String): IntArray { val (o, q) = where[k]!!; return IntArray(q) { b.getShort(o + it * 2).toInt() } }
    fun u(k: String): IntArray { val (o, q) = where[k]!!; return IntArray(q) { b.get(o + it).toInt() and 255 } }

    /** Quanto ogni posa e ogni somiglianza spostano i [n] punti (nel file ci sono le differenze da un punto all'altro). */
    fun shapes(n: Int): FloatArray {
        val a = s("forme"); val k = head.getDouble("scala").toFloat(); val o = FloatArray(a.size)
        for (m in 0 until a.size / (n * 3)) { val c = ShortArray(3); for (i in 0 until n) for (q in 0..2) { val x = (m * n + i) * 3 + q; c[q] = (c[q] + a[x]).toShort(); o[x] = c[q] * k } }
        return o
    }
}

/**
 * Lo stampo della bocca (assets/bocca/bocca.bin, lo stesso file del PC): la forma media di scansioni vere, cioè labbra, interno, denti uno per uno, gengive e
 * lingua, con le pose che può prendere. Viene da ICT-FaceKit (USC ICT, licenza MIT). Centimetri, Y in su.
 */
internal class MouthMold private constructor(private val file: MoldFile) {
    private val j = file.head
    val poses: List<String>
    val wide = j.getDouble("larga")
    val nose = j.getInt("naso")
    /** Distanza fra gli angoli esterni degli occhi. */
    val eyes: Double

    init {
        poses = j.getJSONArray("pose").let { a -> List(a.length()) { a.getString(it) } }
        val e = j.getJSONArray("occhi"); eyes = sqrt((0..2).sumOf { c -> val d = e.getJSONArray(0).getDouble(c) - e.getJSONArray(1).getDouble(c); d * d })
    }

    private fun f(k: String) = file.f(k)
    private fun s(k: String) = file.s(k)
    private fun u(k: String) = file.u(k)

    val P = f("P"); val n = P.size / 3
    private val F = s("F")
    /** Di che dente è ogni punto: 1-14 sopra, 15-28 sotto, 0 nessuno. */
    val part = u("parte")
    /** −1…0 pelle attorno, 0 bordo del rosso, 1 rima, oltre è dentro. */
    val lip = f("labbro"); val up = f("alto"); val turn = f("giro")
    val handI = u("man_i"); val handW = s("man_w").let { a -> FloatArray(a.size) { (a[it] and 0xffff) / 65535f } }
    val edgeAt = f("bordo_f"); val lineAt = f("rima_f"); val upper = f("alto_c").let { a -> BooleanArray(a.size) { a[it] >= 0 } }
    val rings = s("anelli"); private val edgeR = f("bordo_r"); private val lineR = f("rima_r")
    val many = file.size("forme") / P.size
    /** Quanto ogni posa e ogni somiglianza spostano i punti. */
    val shapes = file.shapes(n)
    /** Quello che non scende con la mandibola. */
    val still = poses.indexOf("jawOpen").let { m -> BooleanArray(n) { i -> val x = (m * n + i) * 3; sqrt(shapes[x] * shapes[x] + shapes[x + 1] * shapes[x + 1] + shapes[x + 2] * shapes[x + 2]) < .05f } }

    /** Un gruppo di facce e i suoi passi di suddivisione. */
    class Part(f: IntArray, n: Int, times: Int) {
        val used = f.filter { it >= 0 }.toSortedSet().toIntArray()
        val steps = ArrayList<Subdivision>()
        init { var q = f; var m = n; repeat(times) { val s = Subdivision(q, m); steps.add(s); q = s.quads; m = s.size } }
        val tris = steps.last().quads.let { q -> IntArray(q.size / 4 * 6) { val k = it / 6 * 4; q[k + when (it % 6) { 0, 3 -> 0; 1 -> 1; 2, 4 -> 2; else -> 3 }] } }
        fun fine(a: DoubleArray, k: Int): DoubleArray { var x = a; for (s in steps) x = s.apply(x, k); return x }
        fun carry(a: IntArray): IntArray { var x = a; for (s in steps) x = s.carry(x); return x }
    }
    private fun faces(name: String): IntArray { val g = groups.getJSONArray(name); return F.copyOfRange(g.getInt(0) * 4, g.getInt(1) * 4) }
    private val groups = j.getJSONObject("gruppi")
    val face = Part(faces("viso"), n, 2); val gums = Part(faces("gengive"), n, 1); val teeth = Part(faces("denti"), n, 1)
    val tongue = Part(faces("lingua"), n, 3)       // le papille hanno bisogno di punti
    val tooth = teeth.carry(part).let { t -> IntArray(t.size) { t[it].coerceIn(1, 28) } }
    /** Coordinate della texture sui punti fitti delle labbra, 0-1, con V in giù come nei GLB; [tall] = altezza / larghezza. */
    val uv: FloatArray; val tall: Double

    init {
        val T = s("T"); val t = f("uv"); val g = groups.getJSONArray("viso"); val a = DoubleArray(n * 2)
        for (k in g.getInt(0) * 4 until g.getInt(1) * 4) if (F[k] >= 0) { a[F[k] * 2] = t[T[k] * 2].toDouble(); a[F[k] * 2 + 1] = t[T[k] * 2 + 1].toDouble() }
        val q = face.fine(a, 2); val lo = doubleArrayOf(1e9, 1e9); val hi = doubleArrayOf(-1e9, -1e9)
        for (i in face.tris) for (c in 0..1) { lo[c] = min(lo[c], q[i * 2 + c]); hi[c] = max(hi[c], q[i * 2 + c]) }
        tall = (hi[1] - lo[1]) / (hi[0] - lo[0])
        uv = FloatArray(q.size) { val c = it % 2; val x = (q[it] - lo[c]) / (hi[c] - lo[c]); (if (c == 0) x else 1 - x).toFloat() }
    }

    /** Le 148 maniglie (bordo del rosso, poi rima) di una forma: [at] dà la coordinata di un punto. */
    inline fun handle(k: Int, at: (Int) -> Double): Double {
        val r = if (k < 74) edgeR0[k] else lineR0[k - 74]; val a = floor(r).toInt(); val w = r - a; val c = k % 74
        return at(rings[a * 74 + c]) * (1 - w) + at(rings[min(a + 1, 13) * 74 + c]) * w
    }
    @PublishedApi internal val edgeR0 get() = edgeR
    @PublishedApi internal val lineR0 get() = lineR

    companion object {
        fun read(d: ByteArray) = MouthMold(MoldFile(d))
    }
}

/** Dove sono le labbra: dai punti di MediaPipe alle maniglie dello stampo, e lo stampo messo nella posa della foto. */
internal object MouthFit {
    // dall'angolo destro del viso (a sinistra di chi guarda) al sinistro: di sopra, di sotto
    val EDGE = arrayOf(intArrayOf(61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291), intArrayOf(61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291))
    val LINE = arrayOf(intArrayOf(78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308), intArrayOf(78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308))
    val ALL = (EDGE + LINE).flatMap { it.toList() }.toSortedSet().toIntArray()
    const val NOSE = 2; const val CHIN = 152
    const val SHUT = .030          // apertura / larghezza: sotto, le labbra si toccano

    /** Una linea liscia per i punti [p] (x, y; il sesto è il centro), letta alle frazioni [f]: 0 un angolo, ½ il centro, 1 l'altro angolo. */
    fun curve(p: DoubleArray, f: FloatArray): DoubleArray {
        val n = p.size / 2; val t = DoubleArray(n)
        for (i in 1 until n) t[i] = t[i - 1] + max(hypot(p[i * 2] - p[i * 2 - 2], p[i * 2 + 1] - p[i * 2 - 1]), 1e-9)
        val len = t[n - 1]; if (len <= 1e-7) return DoubleArray(f.size * 2) { p[it % 2] }
        for (i in 0 until n) t[i] /= len
        val g = smoothing(t, p, n * (.004 * len) * (.004 * len)); val m = 400; val c = DoubleArray((m + 1) * 2)
        for (i in 0..m) { val u = i / m.toDouble(); var k = 0; while (k < n - 2 && t[k + 1] < u) k++
            val h = t[k + 1] - t[k]; val a = (t[k + 1] - u) / h; val b = 1 - a
            for (q in 0..1) c[i * 2 + q] = a * g.first[k * 2 + q] + b * g.first[k * 2 + 2 + q] + ((a * a * a - a) * g.second[k * 2 + q] + (b * b * b - b) * g.second[k * 2 + 2 + q]) * h * h / 6 }
        val s = DoubleArray(m + 1); for (i in 1..m) s[i] = s[i - 1] + hypot(c[i * 2] - c[i * 2 - 2], c[i * 2 + 1] - c[i * 2 - 1])
        val mid = (0..m).minByOrNull { hypot(c[it * 2] - p[10], c[it * 2 + 1] - p[11]) }!!
        val at = DoubleArray(m + 1) { if (it <= mid) .5 * s[it] / max(s[mid], 1e-12) else .5 + .5 * (s[it] - s[mid]) / max(s[m] - s[mid], 1e-12) }
        val o = DoubleArray(f.size * 2)
        for ((i, x) in f.withIndex()) { var k = at.binarySearch(x.toDouble()); if (k < 0) k = -k - 1; k = k.coerceIn(1, m); val d = at[k] - at[k - 1]
            val w = if (d <= 0) 0.0 else ((x - at[k - 1]) / d).coerceIn(0.0, 1.0); for (q in 0..1) o[i * 2 + q] = c[k * 2 - 2 + q] * (1 - w) + c[k * 2 + q] * w }
        return o
    }

    /** La spline cubica più liscia che sta a somma dei quadrati [s] dai punti (Reinsch): valori e derivate seconde nei nodi. */
    private fun smoothing(t: DoubleArray, p: DoubleArray, s: Double): Pair<DoubleArray, DoubleArray> {
        val n = t.size; val m = n - 2; val h = DoubleArray(n - 1) { t[it + 1] - t[it] }
        val Q = Array(n) { DoubleArray(m) }; for (j in 0 until m) { Q[j][j] = 1 / h[j]; Q[j + 1][j] = -1 / h[j] - 1 / h[j + 1]; Q[j + 2][j] = 1 / h[j + 1] }
        fun solve(l: Double): Pair<DoubleArray, DoubleArray> {
            val g = p.copyOf(); val d = DoubleArray(n * 2)
            for (q in 0..1) {
                val a = Array(m) { i -> DoubleArray(m) { j -> var x = 0.0; for (k in 0 until n) x += Q[k][i] * Q[k][j]; l * x + if (i == j) (h[i] + h[i + 1]) / 3 else if (abs(i - j) == 1) h[max(i, j)] / 6 else 0.0 } }
                val y = Fields.solve(a, DoubleArray(m) { j -> (0 until n).sumOf { Q[it][j] * p[it * 2 + q] } })
                for (k in 0 until n) { var x = 0.0; for (j in 0 until m) x += Q[k][j] * y[j]; g[k * 2 + q] -= l * x }
                for (j in 0 until m) d[(j + 1) * 2 + q] = y[j]
            }
            return g to d
        }
        fun off(g: DoubleArray): Double { var e = 0.0; for (i in g.indices) e += (g[i] - p[i]) * (g[i] - p[i]); return e }
        var lo = -30.0; var hi = 3.0          // logaritmo del peso della levigatura
        repeat(40) { val l = (lo + hi) / 2; if (off(solve(Math.exp(l)).first) > s) hi = l else lo = l }
        return solve(Math.exp(lo))
    }

    class Trace(val hands: DoubleArray, val W: Double, val open: Double)

    /** Dai punti del viso [p] (testa raddrizzata) alle 148 maniglie: bordo del rosso e rima, x e y. */
    fun trace(m: MouthMold, p: DoubleArray): Trace {
        fun at(t: IntArray) = DoubleArray(t.size * 2) { p[t[it / 2] * 3 + it % 2] }
        val W = hypot(p[61 * 3] - p[291 * 3], p[61 * 3 + 1] - p[291 * 3 + 1])
        val b = arrayOf(at(EDGE[0]), at(EDGE[1])); val r = arrayOf(at(LINE[0]), at(LINE[1]))
        var open = (3..7).maxOf { k -> val d = hypot(r[0][k * 2] - r[1][k * 2], r[0][k * 2 + 1] - r[1][k * 2 + 1]); if (r[0][k * 2 + 1] < r[1][k * 2 + 1]) -d else d } / W
        if (open < SHUT) { val c = DoubleArray(22) { (r[0][it] + r[1][it]) / 2 }; r[0] = c; r[1] = c; open = 0.0 }       // si toccano: una linea sola
        val o = DoubleArray(296)
        for ((q, a) in listOf(b to m.edgeAt, r to m.lineAt).withIndex()) { val u = curve(a.first[0], a.second); val g = curve(a.first[1], a.second)
            for (k in 0 until 74) for (c in 0..1) o[(q * 74 + k) * 2 + c] = if (m.upper[k]) u[k * 2 + c] else g[k * 2 + c] }
        return Trace(o, W, open)
    }

    /** [v] = tutti i punti dello stampo (labbra, interno, denti) nella testa raddrizzata; [rest] = quanto la posa trovata mancava il contorno, in bocche. */
    class Fitted(val v: DoubleArray, val rest: Double, val poses: Map<String, Double>)

    /** [tight] = nella foto i denti riempiono l'apertura: la mandibola è chiusa e a muoversi sono le labbra. */
    fun fit(m: MouthMold, t: Trace, p: DoubleArray, tight: Boolean): Fitted {
        val n = m.n; val nf = m.many; val np = m.poses.size; val nx = nf + 3; val cm = m.wide / t.W; val c0 = DoubleArray(2) { c -> (0 until 74).sumOf { t.hands[it * 2 + c] } / 74 * cm }
        // in centimetri: a·T + u = H0 + Σ c·HD, coi pesi dentro. La scala la dicono insieme la bocca e la distanza fra gli occhi
        val A = Array(nx) { DoubleArray(nx) }; val B = DoubleArray(nx); val row = DoubleArray(nx)
        fun add(y: Double) { for (i in 0 until nx) if (row[i] != 0.0) { B[i] += row[i] * y; for (j in 0 until nx) A[i][j] += row[i] * row[j] }; row.fill(0.0) }
        for (c in 0..1) for (k in 0 until 148) {
            val w = if (k < 74) 1.0 else 1.3
            for (q in 0 until nf) row[q] = w * m.handle(k) { m.shapes[(q * n + it) * 3 + c].toDouble() }
            row[nf] = -w * (t.hands[k * 2 + c] * cm - c0[c]); row[nf + 1 + c] = -w
            add(-w * m.handle(k) { m.P[it * 3 + c].toDouble() })
        }
        if (EyeFaces.finite(p, 33, 263)) { row[nf] = 4.0; add(4 * (m.eyes / (hypot(p[33 * 3] - p[263 * 3], p[33 * 3 + 1] - p[263 * 3 + 1]) * cm)).coerceIn(.6, 1.5)) }     // nei cartoni gli occhi non fanno testo
        if (p[NOSE * 3 + 1].isFinite()) {           // la base del naso dice quanto è alto il labbro di sopra
            for (q in 0 until nf) row[q] = 1.5 * m.shapes[(q * n + m.nose) * 3 + 1]
            row[nf] = -1.5 * (p[NOSE * 3 + 1] * cm - c0[1]); row[nf + 2] = -1.5; add(-1.5 * m.P[m.nose * 3 + 1])
        }
        for (q in 0 until nf) {
            val x = m.poses.getOrNull(q); val w = when { x == "jawForward" || x == "jawLeft" || x == "jawRight" || x == "mouthClose" -> 4.0; x == "jawOpen" && tight -> 12.0; q < np -> .55; else -> .28 }
            A[q][q] += w * w                        // le pose che muovono la mandibola di lato o in avanti non si leggono da davanti
        }
        val lo = DoubleArray(nx) { if (it < np) 0.0 else if (it < nf) -2.2 else if (it == nf) .5 else -99.0 }
        val hi = DoubleArray(nx) { if (it < np) 1.1 else if (it < nf) 2.2 else if (it == nf) 1.9 else 99.0 }
        val x = bounded(A, B, lo, hi, DoubleArray(nx) { if (it == nf) 1.0 else 0.0 })
        val V = DoubleArray(n * 3) { m.P[it].toDouble() }
        for (q in 0 until nf) if (x[q] != 0.0) for (i in V.indices) V[i] += x[q] * m.shapes[q * n * 3 + i]
        val k3 = 1 / (x[nf] * cm)
        for (i in 0 until n) { for (c in 0..1) V[i * 3 + c] = (V[i * 3 + c] - x[nf + 1 + c]) * k3 + c0[c] / cm; V[i * 3 + 2] *= k3 }
        // quel che resta: ogni punto del bordo e della rima va dove dice la foto, e si porta dietro la pelle
        val rest = DoubleArray(296) { t.hands[it] - m.handle(it / 2) { q -> V[q * 3 + it % 2] } }
        for (i in 0 until n) for (q in 0..5) { val w = m.handW[i * 6 + q]; if (w > 0) for (c in 0..1) V[i * 3 + c] += w * rest[m.handI[i * 6 + q] * 2 + c] }
        return Fitted(V, rest.sumOf { abs(it) } / rest.size / t.W, (0 until np).filter { x[it] > .12 }.associate { m.poses[it] to x[it] })
    }

    /** min ½xᵀAx − bᵀx fra [lo] e [hi]: si risolve per quelli liberi, chi esce si ferma al limite, chi al limite tirerebbe indietro torna libero. */
    fun bounded(A: Array<DoubleArray>, b: DoubleArray, lo: DoubleArray, hi: DoubleArray, x: DoubleArray): DoubleArray {
        val n = b.size; val held = IntArray(n)             // −1 al limite di sotto, 1 a quello di sopra
        for (round in 0 until 400) {
            val free = (0 until n).filter { held[it] == 0 }
            if (free.isNotEmpty()) {
                val m = Array(free.size) { i -> DoubleArray(free.size) { j -> A[free[i]][free[j]] } }
                val y = Fields.solve(m, DoubleArray(free.size) { i -> var r = b[free[i]]; for (k in 0 until n) if (held[k] != 0) r -= A[free[i]][k] * x[k]; r })
                var step = 1.0; var hit = -1; var side = 0
                for ((i, q) in free.withIndex()) { val d = y[i] - x[q]
                    if (y[i] < lo[q] - 1e-12) { val s = (lo[q] - x[q]) / d; if (s < step) { step = s; hit = q; side = -1 } } else if (y[i] > hi[q] + 1e-12) { val s = (hi[q] - x[q]) / d; if (s < step) { step = s; hit = q; side = 1 } } }
                for ((i, q) in free.withIndex()) x[q] += max(step, 0.0) * (y[i] - x[q])
                if (hit >= 0) { x[hit] = if (side < 0) lo[hit] else hi[hit]; held[hit] = side; continue }
            }
            var worst = 1e-9; var out = -1
            for (q in 0 until n) if (held[q] != 0) { var g = -b[q]; for (k in 0 until n) g += A[q][k] * x[k]; val v = if (held[q] < 0) -g else g; if (v > worst) { worst = v; out = q } }
            if (out < 0) break
            held[out] = 0
        }
        return x
    }
}
