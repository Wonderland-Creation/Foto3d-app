package it.nik.foto3d.engine

import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Dettaglio del viso oltre le 37 forme della testa deformabile (Kotlin puro, provato sul PC).
 *
 * Le forme danno proporzioni giuste ma un viso «medio»: quello che resta fra i ~468 punti di MediaPipe e la testa
 * adattata (la curva del naso, gli zigomi, la piega della bocca di quella persona) è proprio ciò che la rende
 * riconoscibile. Qui ogni punto del viso tira il vertice più vicino del davanti della testa e la superficie si
 * deforma in modo liscio (bilaplaciano: niente punte né buchi attorno ai punti), soprattutto lungo la normale,
 * così i vertici non scivolano sul viso. Il retro della testa praticamente non si muove (schermo ε).
 */
object FaceWarp {
    class Result(val v: FloatArray, val pairs: Int, val before: Float, val after: Float)

    /**
     * v = vertici della testa (x, y, z), tri = triangoli, targets = punti del viso nello stesso spazio, front = vertici
     * del davanti che possono essere agganciati, height = altezza della testa (stessa unità). strength 0..1.
     * before/after = distanza media punti ↔ vertici agganciati, in frazione dell'altezza. null se i punti non tornano.
     */
    fun warp(v: FloatArray, tri: IntArray, targets: List<FloatArray>, front: BooleanArray, height: Float,
             strength: Float = 1f): Result? {
        val n = v.size / 3
        if (targets.size < 100 || height <= 0f) return null
        val cand = (0 until n).filter { front[it] }.toIntArray()
        if (cand.size < 50) return null
        val nor = normals(v, tri)
        val maxD = MAX_PAIR * height
        val maxR = MAX_PULL * height
        val sum = FloatArray(n * 3); val cnt = IntArray(n)
        val pv = ArrayList<Int>(); val pq = ArrayList<FloatArray>()
        var before = 0.0
        for (q in targets) {
            var best = Float.MAX_VALUE; var bv = -1
            for (c in cand) {
                val dx = v[c * 3] - q[0]; val dy = v[c * 3 + 1] - q[1]; val dz = v[c * 3 + 2] - q[2]
                val d2 = dx * dx + dy * dy + dz * dz
                if (d2 < best) { best = d2; bv = c }
            }
            if (bv < 0 || best > maxD * maxD) continue
            pv.add(bv); pq.add(q); before += sqrt(best)
            for (a in 0..2) sum[bv * 3 + a] += q[a] - v[bv * 3 + a]
            cnt[bv]++
        }
        if (pv.size < 80) return null
        before /= pv.size
        // spinta per vertice: media dei punti agganciati, soprattutto lungo la normale (la parte tangente è solo
        // il punto che cade fra due vertici), con un tetto
        val r = FloatArray(n * 3); val con = BooleanArray(n)
        for (i in 0 until n) {
            if (cnt[i] == 0) continue
            con[i] = true
            var x = sum[i * 3] / cnt[i]; var y = sum[i * 3 + 1] / cnt[i]; var z = sum[i * 3 + 2] / cnt[i]
            val dn = x * nor[i * 3] + y * nor[i * 3 + 1] + z * nor[i * 3 + 2]
            x = dn * nor[i * 3] + TANGENT * (x - dn * nor[i * 3])
            y = dn * nor[i * 3 + 1] + TANGENT * (y - dn * nor[i * 3 + 1])
            z = dn * nor[i * 3 + 2] + TANGENT * (z - dn * nor[i * 3 + 2])
            val l = sqrt(x * x + y * y + z * z)
            val k = if (l > maxR) maxR / l else 1f
            r[i * 3] = x * k * strength; r[i * 3 + 1] = y * k * strength; r[i * 3 + 2] = z * k * strength
        }
        val (start, nb) = neighbors(n, tri)
        val d = FloatArray(n * 3)
        for (a in 0..2) {
            val rhs = FloatArray(n) { if (con[it]) PULL * r[it * 3 + a] else 0f }
            val x = solve(n, start, nb, con, rhs)
            for (i in 0 until n) d[i * 3 + a] = x[i]
        }
        val out = FloatArray(v.size) { v[it] + d[it] }
        var after = 0.0
        for (k in pv.indices) {
            val i = pv[k]; val q = pq[k]
            val dx = out[i * 3] - q[0]; val dy = out[i * 3 + 1] - q[1]; val dz = out[i * 3 + 2] - q[2]
            after += sqrt(dx * dx + dy * dy + dz * dz)
        }
        after /= pv.size
        return Result(out, pv.size, (before / height).toFloat(), (after / height).toFloat())
    }

    /** (PULL·D + LᵀL + ε·I) x = rhs, L = laplaciano uniforme (x_i − media dei vicini). Gradiente coniugato. */
    private fun solve(n: Int, start: IntArray, nb: IntArray, con: BooleanArray, rhs: FloatArray): FloatArray {
        val tmp = FloatArray(n)
        fun lap(x: FloatArray, out: FloatArray) {
            for (i in 0 until n) {
                val k = start[i + 1] - start[i]
                if (k == 0) { out[i] = 0f; continue }
                var s = 0f
                for (q in start[i] until start[i + 1]) s += x[nb[q]]
                out[i] = x[i] - s / k
            }
        }
        // Lᵀ y: L non è simmetrico (media dei vicini), si applica la trasposta esplicitamente
        fun lapT(y: FloatArray, out: FloatArray) {
            for (i in 0 until n) out[i] = y[i]
            for (i in 0 until n) {
                val k = start[i + 1] - start[i]
                if (k == 0) continue
                val w = y[i] / k
                for (q in start[i] until start[i + 1]) out[nb[q]] -= w
            }
        }
        val lx = FloatArray(n)
        fun mul(x: FloatArray, out: FloatArray) {
            lap(x, lx); lapT(lx, tmp)
            for (i in 0 until n) out[i] = tmp[i] + EPS * x[i] + (if (con[i]) PULL * x[i] else 0f)
        }
        val diag = FloatArray(n) { i -> 1f + 1f / max(1, start[i + 1] - start[i]) + EPS + (if (con[i]) PULL else 0f) }
        val x = FloatArray(n); val r = rhs.copyOf(); val z = FloatArray(n) { r[it] / diag[it] }; val p = z.copyOf()
        val ap = FloatArray(n)
        var rz = 0.0; for (i in 0 until n) rz += r[i].toDouble() * z[i]
        var r0 = 0.0; for (i in 0 until n) r0 += r[i].toDouble() * r[i]
        if (r0 <= 0.0) return x
        for (it in 0 until 3000) {
            mul(p, ap)
            var pap = 0.0; for (i in 0 until n) pap += p[i].toDouble() * ap[i]
            if (pap <= 1e-30) break
            val alpha = (rz / pap).toFloat()
            var rr = 0.0
            for (i in 0 until n) { x[i] += alpha * p[i]; r[i] -= alpha * ap[i]; rr += r[i].toDouble() * r[i] }
            if (rr < 1e-12 * r0) break
            var rzNew = 0.0
            for (i in 0 until n) { z[i] = r[i] / diag[i]; rzNew += r[i].toDouble() * z[i] }
            val beta = (rzNew / rz).toFloat(); rz = rzNew
            for (i in 0 until n) p[i] = z[i] + beta * p[i]
        }
        return x
    }

    /** Vicini unici di ogni vertice dai triangoli. */
    fun neighbors(n: Int, tri: IntArray): Pair<IntArray, IntArray> {
        val sets = Array(n) { HashSet<Int>(8) }
        for (t in 0 until tri.size / 3) for (e in 0..2) {
            val a = tri[t * 3 + e]; val b = tri[t * 3 + (e + 1) % 3]
            if (a == b) continue
            sets[a].add(b); sets[b].add(a)
        }
        val start = IntArray(n + 1)
        for (i in 0 until n) start[i + 1] = start[i] + sets[i].size
        val nb = IntArray(start[n])
        for (i in 0 until n) { var k = start[i]; for (u in sets[i]) nb[k++] = u }
        return start to nb
    }

    /** Normali dei vertici (media dei triangoli pesata per area), verso coerente con i triangoli. */
    fun normals(v: FloatArray, tri: IntArray): FloatArray {
        val n = v.size / 3
        val out = FloatArray(v.size)
        for (t in 0 until tri.size / 3) {
            val a = tri[t * 3]; val b = tri[t * 3 + 1]; val c = tri[t * 3 + 2]
            val ux = v[b * 3] - v[a * 3]; val uy = v[b * 3 + 1] - v[a * 3 + 1]; val uz = v[b * 3 + 2] - v[a * 3 + 2]
            val wx = v[c * 3] - v[a * 3]; val wy = v[c * 3 + 1] - v[a * 3 + 1]; val wz = v[c * 3 + 2] - v[a * 3 + 2]
            val nx = uy * wz - uz * wy; val ny = uz * wx - ux * wz; val nz = ux * wy - uy * wx
            for (i in intArrayOf(a, b, c)) { out[i * 3] += nx; out[i * 3 + 1] += ny; out[i * 3 + 2] += nz }
        }
        for (i in 0 until n) {
            val l = sqrt(out[i * 3] * out[i * 3] + out[i * 3 + 1] * out[i * 3 + 1] + out[i * 3 + 2] * out[i * 3 + 2])
            if (l > 1e-12f) { out[i * 3] /= l; out[i * 3 + 1] /= l; out[i * 3 + 2] /= l }
        }
        return out
    }

    /**
     * Lineamenti accentuati (stile caricatura, per la mini figura): ogni vertice si allontana dalla testa media del k
     * (0..0,6). La testa media si porta prima su quella adattata (stesso centro, stessa grandezza): si accentua ciò che
     * distingue quel viso dal viso medio (naso, mento, zigomi), non la grandezza della testa.
     */
    fun exaggerate(v: FloatArray, mean: FloatArray, k: Float): FloatArray {
        val kk = min(max(k, 0f), 0.6f)
        if (kk == 0f || mean.size != v.size) return v.copyOf()
        val n = v.size / 3
        val cv = DoubleArray(3); val cm = DoubleArray(3)
        for (i in 0 until n) for (a in 0..2) { cv[a] += v[i * 3 + a].toDouble(); cm[a] += mean[i * 3 + a].toDouble() }
        for (a in 0..2) { cv[a] /= n; cm[a] /= n }
        var num = 0.0; var den = 0.0
        for (i in 0 until n) for (a in 0..2) {
            val dm = mean[i * 3 + a] - cm[a]
            num += (v[i * 3 + a] - cv[a]) * dm; den += dm * dm
        }
        val s = if (den > 0) num / den else 1.0
        return FloatArray(v.size) { q ->
            val a = q % 3
            val m = cv[a] + s * (mean[q] - cm[a])
            (v[q] + kk * (v[q] - m)).toFloat()
        }
    }

    private const val MAX_PAIR = 0.06f   // un punto più lontano di così dalla testa non è dello stesso viso
    private const val MAX_PULL = 0.04f   // spinta massima per vertice (frazione dell'altezza della testa)
    private const val TANGENT = 0.3f     // quanto conta la parte della spinta lungo la superficie
    private const val PULL = 4f          // forza dei punti rispetto alla levigatezza
    private const val EPS = 1e-3f        // schermo: lontano dai punti la testa resta com'era
}
