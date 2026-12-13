package it.nik.foto3d.mesh

import java.util.Locale
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Quanto è cambiata la forma fra due mesh (prima e dopo la pulizia): per ogni punto, la distanza dalla superficie
 * dell'altra. Ne escono i numeri (media, 95% dei punti, massimo = distanza di Hausdorff) e la mappa a colori:
 * blu = identico, verde/giallo = ritoccato, rosso = cambiato molto. Puro Kotlin: si prova nei test.
 */
object MeshDeviation {
    class Stats(val mean: Float, val p95: Float, val max: Float, val points: Int)

    class Result(
        /** distanza di ogni vertice della mesh pulita dalla superficie originale */
        val perVertex: FloatArray,
        /** pulita → originale: dove si è aggiunto o spostato (toppe, levigatura) */
        val added: Stats,
        /** originale → pulita: dove si è tolto (briciole, punte, buchi rifatti) */
        val removed: Stats,
        val diag: Float,
        /** valore del rosso pieno nella mappa */
        val scale: Float,
    ) {
        fun lines(): List<String> {
            fun f(x: Float) = if (x >= 10f) "%.1f".format(Locale.ITALY, x) else "%.2f".format(Locale.ITALY, x)
            fun pc(x: Float) = "%.2f%%".format(Locale.ITALY, x / diag * 100f)
            val haus = max(added.max, removed.max)
            return listOf(
                "Spostamento medio ${f(added.mean)} (${pc(added.mean)} dell'ingombro) · il 95% dei punti entro ${f(added.p95)}",
                "Massimo: ${f(haus)} (${pc(haus)}) — distanza di Hausdorff fra prima e dopo",
                if (removed.p95 > added.p95 * 1.5f && removed.p95 > diag * 0.002f)
                    "Parti tolte: il 95% di ciò che c'era prima è entro ${f(removed.p95)} dalla mesh pulita (il resto erano briciole o punte)"
                else "Niente di importante tolto: l'originale sta tutto vicino alla mesh pulita",
                "Mappa: blu = identico · verde/giallo = ritoccato · rosso = oltre ${f(scale)}",
            )
        }
    }

    fun compare(original: Mesh, cleaned: Mesh, maxPoints: Int = 250_000): Result {
        val diag = MeshCheck.diag(original).coerceAtLeast(1e-9f)
        val cap = diag * 0.1f
        val toOrig = Locator(original)
        val per = FloatArray(cleaned.vCount)
        val cp = FloatArray(6)
        for (v in 0 until cleaned.vCount)
            per[v] = toOrig.distance(cleaned.pos[v * 3], cleaned.pos[v * 3 + 1], cleaned.pos[v * 3 + 2], cap, cp)
        val added = stats(per, max(1, cleaned.vCount / maxPoints))
        val toClean = Locator(cleaned)
        val step = max(1, original.vCount / maxPoints)
        val back = FloatArray((original.vCount + step - 1) / step)
        for (i in back.indices) { val v = i * step; back[i] = toClean.distance(original.pos[v * 3], original.pos[v * 3 + 1], original.pos[v * 3 + 2], cap, cp) }
        val removed = stats(back, 1)
        // rosso pieno: il 99% dei punti spostati, ma mai sotto lo 0,2% dell'ingombro (sennò il rumore sembra un danno)
        val sorted = per.copyOf().also { it.sort() }
        val p99 = if (sorted.isEmpty()) 0f else sorted[min(sorted.size - 1, (sorted.size * 0.99f).toInt())]
        val scale = max(p99, diag * 0.002f)
        return Result(per, added, removed, diag, scale)
    }

    private fun stats(d: FloatArray, step: Int): Stats {
        if (d.isEmpty()) return Stats(0f, 0f, 0f, 0)
        val s = FloatArray((d.size + step - 1) / step) { d[it * step] }
        var sum = 0.0; var mx = 0f
        for (x in s) { sum += x; if (x > mx) mx = x }
        s.sort()
        return Stats((sum / s.size).toFloat(), s[min(s.size - 1, (s.size * 0.95f).toInt())], mx, s.size)
    }

    /** Colori della mappa: blu → ciano → verde → giallo → rosso, rosso pieno a [scale]. */
    fun heat(d: FloatArray, scale: Float): FloatArray {
        val c = FloatArray(d.size * 3)
        val stops = arrayOf(
            floatArrayOf(0.20f, 0.35f, 0.85f), floatArrayOf(0.15f, 0.70f, 0.85f), floatArrayOf(0.25f, 0.78f, 0.35f),
            floatArrayOf(0.95f, 0.85f, 0.20f), floatArrayOf(0.90f, 0.20f, 0.15f),
        )
        for (i in d.indices) {
            val t = (d[i] / scale).coerceIn(0f, 1f) * (stops.size - 1)
            val k = min(stops.size - 2, floor(t).toInt()); val f = t - k
            for (a in 0..2) c[i * 3 + a] = stops[k][a] * (1 - f) + stops[k + 1][a] * f
        }
        return c
    }

    /** Ricerca del punto più vicino su una mesh: triangoli divisi in celle cubiche, anelli di celle sempre più larghi. */
    class Locator(private val m: Mesh) {
        private val mn: FloatArray
        private val cell: Float
        private val nx: Int; private val ny: Int; private val nz: Int
        private val start: IntArray
        private val tris: IntArray
        private val stamp: IntArray
        private var query = 0

        init {
            val b = m.bounds(); mn = b.first
            val e = FloatArray(3) { (b.second[it] - b.first[it]).coerceAtLeast(1e-9f) }
            // celle ~ un paio di triangoli di lato, al massimo ~2 milioni di celle
            val vol = e[0] * e[1] * e[2]
            var c = maxOf(Math.cbrt(vol.toDouble() / max(1, m.tCount)).toFloat() * 1.5f, max(e[0], max(e[1], e[2])) / 256f)
            while ((e[0] / c + 1) * (e[1] / c + 1) * (e[2] / c + 1) > 2_000_000f) c *= 1.25f
            cell = c
            nx = (e[0] / c).toInt() + 1; ny = (e[1] / c).toInt() + 1; nz = (e[2] / c).toInt() + 1
            val cnt = IntArray(nx * ny * nz + 1)
            forEachCell { _, q -> cnt[q + 1]++ }
            for (q in 0 until nx * ny * nz) cnt[q + 1] += cnt[q]
            start = cnt
            tris = IntArray(cnt[nx * ny * nz])
            val fill = cnt.copyOf(nx * ny * nz)
            forEachCell { t, q -> tris[fill[q]++] = t }
            stamp = IntArray(m.tCount)
        }

        private inline fun forEachCell(fn: (Int, Int) -> Unit) {
            val p = m.pos
            for (t in 0 until m.tCount) {
                val a = m.idx[t * 3] * 3; val b = m.idx[t * 3 + 1] * 3; val c = m.idx[t * 3 + 2] * 3
                val i0 = ci(min(p[a], min(p[b], p[c])), 0, nx); val i1 = ci(max(p[a], max(p[b], p[c])), 0, nx)
                val j0 = ci(min(p[a + 1], min(p[b + 1], p[c + 1])), 1, ny); val j1 = ci(max(p[a + 1], max(p[b + 1], p[c + 1])), 1, ny)
                val k0 = ci(min(p[a + 2], min(p[b + 2], p[c + 2])), 2, nz); val k1 = ci(max(p[a + 2], max(p[b + 2], p[c + 2])), 2, nz)
                for (k in k0..k1) for (j in j0..j1) for (i in i0..i1) fn(t, i + nx * (j + ny * k))
            }
        }

        private fun ci(x: Float, a: Int, n: Int) = ((x - mn[a]) / cell).toInt().coerceIn(0, n - 1)

        /** Distanza del punto dalla superficie (al massimo [maxD]); out = punto più vicino e pesi. */
        fun distance(x: Float, y: Float, z: Float, maxD: Float, out: FloatArray): Float {
            query++
            if (query == Int.MAX_VALUE) { stamp.fill(0); query = 1 }
            val i = ((x - mn[0]) / cell).toInt(); val j = ((y - mn[1]) / cell).toInt(); val k = ((z - mn[2]) / cell).toInt()
            var best2 = maxD * maxD
            val tmp = FloatArray(6)
            val rMax = ceil(maxD / cell).toInt() + 1
            for (r in 0..rMax) {
                for (kk in k - r..k + r) {
                    if (kk < 0 || kk >= nz) continue
                    for (jj in j - r..j + r) {
                        if (jj < 0 || jj >= ny) continue
                        val shell = kk == k - r || kk == k + r || jj == j - r || jj == j + r
                        var ii = i - r
                        while (ii <= i + r) {
                            if (ii in 0 until nx) {
                                val q = ii + nx * (jj + ny * kk)
                                for (s in start[q] until start[q + 1]) {
                                    val t = tris[s]
                                    if (stamp[t] == query) continue
                                    stamp[t] = query
                                    val d2 = MeshImprove.closest(x, y, z, m.pos, m.idx[t * 3] * 3, m.idx[t * 3 + 1] * 3, m.idx[t * 3 + 2] * 3, tmp)
                                    if (d2 < best2) { best2 = d2; tmp.copyInto(out) }
                                }
                            }
                            ii += if (shell || ii == i + r) 1 else 2 * r
                        }
                    }
                }
                // tutto ciò che sta oltre l'anello r è lontano almeno r celle
                if (best2 <= (r * cell) * (r * cell)) break
            }
            return sqrt(best2)
        }
    }
}
