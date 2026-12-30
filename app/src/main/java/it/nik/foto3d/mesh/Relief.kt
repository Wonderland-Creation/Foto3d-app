package it.nik.foto3d.mesh

import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Capelli, barba e baffi nella forma da stampare. I nastri del modello a colori sono più sottili di un ugello: qui ogni ciocca è un cordoncino in rilievo sulla massa che c'è, con la
 * radice larga e la punta fine, uno sopra all'altro. La pelle si infittisce e si sposta di qualche decimo in dentro e in fuori: non si taglia niente, e chiusa resta chiusa.
 */
internal object Relief {
    private const val HIGH = .80; private const val HIGH_MM = .50          // quanto sporge una ciocca: in larghezze, e almeno
    private const val FINE = 3.4                                            // triangoli per larghezza di ciocca
    private val MOST = doubleArrayOf(420_000.0, 160_000.0)                  // triangoli in più, al massimo: capelli, barba

    /** Le ciocche a pezzetti, ognuno nelle caselle dove passa. */
    private class Net(val c: Strands.Head.Carve) {
        val p = c.line.toArray(); val wide = c.wide.toArray(); val level = c.level.toArray(); val cell = max(wide.maxOrNull() ?: 1.0, 1e-6); val at = HashMap<Long, IntList>(); val near = HashSet<Long>()
        var area = 0.0
        fun q(x: Double) = floor(x / cell).toLong() + 1_000_000
        fun key(i: Long, j: Long, k: Long) = (i shl 42) or (j shl 21) or k
        init {
            for (n in 0 until c.many) for (s in 0 until c.steps - 1) { val a = (n * c.steps + s) * 3; var l = 0.0; for (e in 0..2) l += (p[a + 3 + e] - p[a + e]).let { it * it }; l = sqrt(l); val m = max(1, (l / cell * 2).toInt() + 1); var last = -1L
                for (h in 0..m) { val t = h / m.toDouble(); val u = key(q(p[a] + (p[a + 3] - p[a]) * t), q(p[a + 1] + (p[a + 4] - p[a + 1]) * t), q(p[a + 2] + (p[a + 5] - p[a + 2]) * t)); if (u != last) { at.getOrPut(u) { IntList(16) }.add(n * c.steps + s); last = u } } }
            for (u in at.keys) for (i in -1L..1L) for (j in -1L..1L) for (k in -1L..1L) near.add(u + (i shl 42) + (j shl 21) + k)
            area = at.size * cell * cell
        }
        fun close(x: Double, y: Double, z: Double) = key(q(x), q(y), q(z)) in near
        /** Quanto sporge la ciocca più alta sopra al punto, coi millimetri veri; −1 se lì non ce n'è. */
        fun high(x: Double, y: Double, z: Double, nx: Double, ny: Double, nz: Double): Double {
            if (!close(x, y, z)) return -1.0; val a = q(x); val b = q(y); val d = q(z); var best = -1.0
            for (i in -1L..1L) for (j in -1L..1L) for (k in -1L..1L) { val l = at[key(a + i, b + j, d + k)] ?: continue
                for (o in 0 until l.size) { val g = l[o]; val n = g / c.steps; val s = g % c.steps; val r = g * 3
                    val ux = p[r + 3] - p[r]; val uy = p[r + 4] - p[r + 1]; val uz = p[r + 5] - p[r + 2]; val wx = x - p[r]; val wy = y - p[r + 1]; val wz = z - p[r + 2]
                    val t = ((wx * ux + wy * uy + wz * uz) / max(ux * ux + uy * uy + uz * uz, 1e-12)).coerceIn(0.0, 1.0); val dx = wx - ux * t; val dy = wy - uy * t; val dz = wz - uz * t; val out = dx * nx + dy * ny + dz * nz
                    if (abs(out) > 1.2 * wide[n]) continue; val u = (s + t) / (c.steps - 1); val half = wide[n] / 2 * (.55 + .45 * min(u * 5, 1.0)) * (1 - .85 * u * u); val far = (dx * dx + dy * dy + dz * dz - out * out) / (half * half); if (far >= 1) continue
                    val h = (.30 * level[n] + .70 * sqrt(1 - far)) * (1 - .45 * u * u); if (h > best) best = h } }
            return best
        }
    }

    /** [s] = la testa raddrizzata, in millimetri; [locks] = capelli, poi barba e baffi; [ears] = quanto un punto è lontano da ogni orecchio rifatto, che resta liscio. */
    fun carve(s: Sheet, locks: List<Strands.Head.Carve>, ears: List<(Double, Double, Double) -> Double> = emptyList()): Sheet {
        var r = s
        for ((n, c) in locks.withIndex()) {
            if (c.many == 0) continue
            val net = Net(c); val mid = Fields.median(net.wide); val step = max(mid / FINE, sqrt(net.area / (.43 * MOST[n]))); val high = max(HIGH * mid, HIGH_MM)
            r = r.refine(step * 1.35) { q, t -> val a = q.f[t * 3] * 3; val b = q.f[t * 3 + 1] * 3; val d = q.f[t * 3 + 2] * 3; val v = q.v
                net.close(v[a], v[a + 1], v[a + 2]) || net.close(v[b], v[b + 1], v[b + 2]) || net.close(v[d], v[d + 1], v[d + 2]) || net.close((v[a] + v[b] + v[d]) / 3, (v[a + 1] + v[b + 1] + v[d + 1]) / 3, (v[a + 2] + v[b + 2] + v[d + 2]) / 3) }
            val v = r.v; val f = r.f; val m = r.n; val nor = Body.normals(FloatArray(v.size) { v[it].toFloat() }, f); val h = FloatArray(m)
            fun around(a: FloatArray, w: Int): FloatArray { val o = FloatArray(a.size); val k = IntArray(m); for (t in f.indices) { val i = f[t]; val j = f[t / 3 * 3 + (t % 3 + 1) % 3]; for (e in 0 until w) { o[i * w + e] += a[j * w + e]; o[j * w + e] += a[i * w + e] }; k[i]++; k[j]++ }
                for (i in 0 until m) for (e in 0 until w) o[i * w + e] = if (k[i] > 0) (a[i * w + e] + o[i * w + e] / k[i]) / 2 else a[i * w + e]; return o }
            var soft = nor; repeat(4) { soft = around(soft, 3) }          // nelle pieghe le normali si incrociano: più lisce, e i punti non si scavalcano
            Fields.par(m) { i -> h[i] = net.high(v[i * 3], v[i * 3 + 1], v[i * 3 + 2], nor[i * 3].toDouble(), nor[i * 3 + 1].toDouble(), nor[i * 3 + 2].toDouble()).toFloat() }
            var on = FloatArray(m) { if (h[it] >= 0) 1f else 0f }; repeat(10) { on = around(on, 1) }          // al bordo il rilievo si spegne
            val up = around(FloatArray(m) { max(h[it], 0f) }, 1); val o = v.copyOf(); val col = r.col.copyOf()
            for (i in 0 until m) { if (on[i] <= .02f) continue; var k = Fields.smooth((on[i] - .25) / .45); if (k > 0) for (x in ears) k = min(k, Fields.smooth((x(v[i * 3], v[i * 3 + 1], v[i * 3 + 2]) - .35) / .4)); if (k <= 0) continue; val x = soft[i * 3]; val y = soft[i * 3 + 1]; val z = soft[i * 3 + 2]; val l = sqrt((x * x + y * y + z * z).toDouble()); if (l < .2) continue
                val e = high * k * (up[i] - .42) / l; o[i * 3] += e * x; o[i * 3 + 1] += e * y; o[i * 3 + 2] += e * z
                val g = (1 + k * (.62 * up[i] - .30)).toFloat(); for (q in 0..2) col[i * 3 + q] = (col[i * 3 + q] * g).coerceIn(0f, 1f) }          // i solchi più scuri, le ciocche più chiare
            r = Sheet(o, f, col)
        }
        return r
    }
}
