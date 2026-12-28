package it.nik.foto3d.mesh

import java.util.stream.IntStream
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.sqrt

/**
 * Attrezzi sulle griglie di numeri (righe una dopo l'altra: riga·larghezza + colonna) che servono agli occhi a strati.
 * Stessi risultati di scipy.ndimage, che li fa sul PC (server/occhi.py): fuori dal bordo la griglia si specchia.
 */
internal object Fields {
    inline fun par(n: Int, crossinline f: (Int) -> Unit) = IntStream.range(0, n).parallel().forEach { f(it) }

    private fun mirror(i: Int, n: Int): Int { val p = 2 * n; val k = ((i % p) + p) % p; return if (k < n) k else p - 1 - k }

    private fun kernel(s: Float): FloatArray {
        val r = (4 * s + 0.5f).toInt().coerceAtLeast(1)
        val k = FloatArray(2 * r + 1) { exp(-0.5f * (it - r) * (it - r) / (s * s)) }
        val t = k.sum()
        return FloatArray(k.size) { k[it] / t }
    }

    fun gauss(a: FloatArray, w: Int, h: Int, s: Float): FloatArray {
        val k = kernel(s); val r = k.size / 2
        val t = FloatArray(a.size); val o = FloatArray(a.size)
        par(h) { y ->
            val b = y * w
            for (x in 0 until w) {
                var v = 0f
                if (x >= r && x < w - r) for (i in k.indices) v += k[i] * a[b + x - r + i]
                else for (i in k.indices) v += k[i] * a[b + mirror(x - r + i, w)]
                t[b + x] = v
            }
        }
        par(h) { y ->
            val b = y * w
            for (i in k.indices) { val c = mirror(y - r + i, h) * w; val q = k[i]; for (x in 0 until w) o[b + x] += q * t[c + x] }
        }
        return o
    }

    /** Su una riga di numeri; [wrap] = è un giro chiuso, altrimenti il bordo si ripete. */
    fun gauss1(a: DoubleArray, s: Float, wrap: Boolean): DoubleArray {
        val k = kernel(s); val r = k.size / 2; val n = a.size
        return DoubleArray(n) { x ->
            var v = 0.0
            for (i in k.indices) { val q = x - r + i; v += k[i] * a[if (wrap) ((q % n) + n) % n else q.coerceIn(0, n - 1)] }
            v
        }
    }

    /** Mediana nel quadrato di lato [k]. */
    fun median(a: FloatArray, w: Int, h: Int, k: Int): FloatArray {
        val o = FloatArray(a.size); val r = k / 2
        par(h) { y ->
            val b = FloatArray(k * k)
            for (x in 0 until w) {
                var n = 0
                for (j in -r..r) { val c = mirror(y + j, h) * w; for (i in -r..r) b[n++] = a[c + mirror(x + i, w)] }
                b.sort(); o[y * w + x] = b[n / 2]
            }
        }
        return o
    }

    /** Il massimo (o il minimo) nel disco di raggio [r]. */
    private fun extreme(a: FloatArray, w: Int, h: Int, r: Float, max: Boolean): FloatArray {
        val q = r.toInt(); val o = FloatArray(a.size); val off = ArrayList<IntArray>()
        for (j in -q..q) for (i in -q..q) if (sqrt((i * i + j * j).toFloat()) <= r) off.add(intArrayOf(i, j))
        val ox = IntArray(off.size) { off[it][0] }; val oy = IntArray(off.size) { off[it][1] }
        par(h) { y ->
            for (x in 0 until w) {
                var v = if (max) -Float.MAX_VALUE else Float.MAX_VALUE
                for (k in ox.indices) {
                    val c = a[mirror(y + oy[k], h) * w + mirror(x + ox[k], w)]
                    if (if (max) c > v else c < v) v = c
                }
                o[y * w + x] = v
            }
        }
        return o
    }

    /** Chiusura: riempie gli avvallamenti più stretti del disco. */
    fun closing(a: FloatArray, w: Int, h: Int, r: Float) = extreme(extreme(a, w, h, r, true), w, h, r, false)

    /** Massimo nel quadrato di lato 2r+1 (per allargare una maschera o abbassare una quota si usa il segno). */
    fun boxMax(a: FloatArray, w: Int, h: Int, r: Int): FloatArray {
        val o = FloatArray(a.size)
        for (y in 0 until h) for (x in 0 until w) {
            var v = -Float.MAX_VALUE
            for (j in maxOf(0, y - r)..minOf(h - 1, y + r)) for (i in maxOf(0, x - r)..minOf(w - 1, x + r)) if (a[j * w + i] > v) v = a[j * w + i]
            o[y * w + x] = v
        }
        return o
    }

    /** Per ogni nodo, qual è il più vicino fra quelli [on] (−1 se non ce n'è nessuno). Distanza vera, non a passi. */
    fun nearest(on: BooleanArray, w: Int, h: Int): IntArray {
        val row = IntArray(on.size) { -1 }                    // nella colonna, la riga accesa più vicina
        for (x in 0 until w) {
            var l = -1
            for (y in 0 until h) { if (on[y * w + x]) l = y; row[y * w + x] = l }
            l = -1
            for (y in h - 1 downTo 0) {
                if (on[y * w + x]) l = y
                val u = row[y * w + x]
                if (l >= 0 && (u < 0 || l - y < y - u)) row[y * w + x] = l
            }
        }
        val o = IntArray(on.size) { -1 }
        par(h) { y ->
            val v = IntArray(w); val z = DoubleArray(w + 1); var k = -1
            fun f(x: Int): Double { val d = (row[y * w + x] - y).toDouble(); return d * d }
            for (x in 0 until w) {
                if (row[y * w + x] < 0) continue
                var s = Double.NEGATIVE_INFINITY
                while (k >= 0) {
                    s = ((f(x) + x.toDouble() * x) - (f(v[k]) + v[k].toDouble() * v[k])) / (2.0 * (x - v[k]))
                    if (s <= z[k]) k-- else break
                }
                if (k < 0) s = Double.NEGATIVE_INFINITY
                k++; v[k] = x; z[k] = s; z[k + 1] = Double.POSITIVE_INFINITY
            }
            if (k >= 0) {
                var q = 0
                for (x in 0 until w) { while (z[q + 1] < x) q++; o[y * w + x] = row[y * w + v[q]] * w + v[q] }
            }
        }
        return o
    }

    /** Quanto ogni nodo [inside] è lontano dal primo che non lo è (0 per gli altri), in passi. */
    fun depth(inside: BooleanArray, w: Int, h: Int): FloatArray {
        val i = nearest(BooleanArray(inside.size) { !inside[it] }, w, h)
        return FloatArray(inside.size) { k ->
            if (!inside[k]) 0f else if (i[k] < 0) 1e9f
            else { val dx = (k % w - i[k] % w).toFloat(); val dy = (k / w - i[k] / w).toFloat(); sqrt(dx * dx + dy * dy) }
        }
    }

    /** Riempie in modo liscio dove non è [fixed]. Ogni elemento di [a] è un canale. */
    fun membrane(a: Array<FloatArray>, fixed: BooleanArray, w: Int, h: Int): Array<FloatArray> {
        val i = nearest(fixed, w, h)
        return Array(a.size) { c ->
            val z = a[c]
            var m = FloatArray(z.size) { if (i[it] >= 0) z[i[it]] else z[it] }
            for (s in floatArrayOf(12f, 6f, 3f, 1.5f)) repeat(10) {
                val g = gauss(m, w, h, s)
                for (k in g.indices) if (fixed[k]) g[k] = z[k]
                m = g
            }
            m
        }
    }

    fun membrane(z: FloatArray, fixed: BooleanArray, w: Int, h: Int) = membrane(arrayOf(z), fixed, w, h)[0]

    /** Le macchie separate (vicini sopra, sotto e di lato): 0 = fuori, poi 1, 2… */
    fun label(on: BooleanArray, w: Int, h: Int): IntArray {
        val l = IntArray(on.size); val st = IntArray(on.size); var n = 0
        for (s in on.indices) if (on[s] && l[s] == 0) {
            var t = 0; st[t++] = s; l[s] = ++n
            while (t > 0) {
                val k = st[--t]; val x = k % w
                if (x > 0 && on[k - 1] && l[k - 1] == 0) { l[k - 1] = n; st[t++] = k - 1 }
                if (x < w - 1 && on[k + 1] && l[k + 1] == 0) { l[k + 1] = n; st[t++] = k + 1 }
                if (k >= w && on[k - w] && l[k - w] == 0) { l[k - w] = n; st[t++] = k - w }
                if (k < on.size - w && on[k + w] && l[k + w] == 0) { l[k + w] = n; st[t++] = k + w }
            }
        }
        return l
    }

    /** Il valore in un punto fra i nodi. */
    fun at(a: FloatArray, w: Int, h: Int, x: Double, y: Double): Float {
        val u = x.coerceIn(0.0, w - 1.0); val v = y.coerceIn(0.0, h - 1.0)
        val i = floor(u).toInt().coerceAtMost(w - 2); val j = floor(v).toInt().coerceAtMost(h - 2)
        val s = (u - i).toFloat(); val t = (v - j).toFloat(); val k = j * w + i
        return (a[k] * (1 - s) + a[k + 1] * s) * (1 - t) + (a[k + w] * (1 - s) + a[k + w + 1] * s) * t
    }

    fun smooth(x: Double): Double { val t = x.coerceIn(0.0, 1.0); return t * t * (3 - 2 * t) }

    /** Retta a tratti: come np.interp ([xs] crescenti). */
    fun interp(x: Double, xs: DoubleArray, ys: DoubleArray): Double {
        if (x <= xs[0]) return ys[0]
        for (k in 1 until xs.size) if (x <= xs[k]) return ys[k - 1] + (ys[k] - ys[k - 1]) * (x - xs[k - 1]) / (xs[k] - xs[k - 1])
        return ys.last()
    }

    /** Percentile (0..100) con la via di mezzo fra i due valori vicini. NaN se non c'è niente. */
    fun percentile(a: DoubleArray, p: Double): Double {
        if (a.isEmpty()) return Double.NaN
        val s = a.sortedArray(); val k = p / 100 * (s.size - 1); val i = floor(k).toInt().coerceIn(0, s.size - 1)
        return s[i] + (s[minOf(i + 1, s.size - 1)] - s[i]) * (k - i)
    }

    fun median(a: DoubleArray) = percentile(a, 50.0)

    /** Risolve un sistema piccolo (Gauss con il perno più grande). [m] e [b] si consumano. */
    fun solve(m: Array<DoubleArray>, b: DoubleArray): DoubleArray {
        val n = b.size
        for (c in 0 until n) {
            var p = c
            for (r in c + 1 until n) if (abs(m[r][c]) > abs(m[p][c])) p = r
            if (p != c) { val t = m[p]; m[p] = m[c]; m[c] = t; val u = b[p]; b[p] = b[c]; b[c] = u }
            if (abs(m[c][c]) < 1e-300) continue
            for (r in c + 1 until n) {
                val f = m[r][c] / m[c][c]
                if (f != 0.0) { for (k in c until n) m[r][k] -= f * m[c][k]; b[r] -= f * b[c] }
            }
        }
        for (c in n - 1 downTo 0) {
            for (k in c + 1 until n) b[c] -= m[c][k] * b[k]
            b[c] = if (abs(m[c][c]) < 1e-300) 0.0 else b[c] / m[c][c]
        }
        return b
    }
}
