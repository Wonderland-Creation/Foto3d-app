package it.nik.foto3d.engine

import it.nik.foto3d.mesh.SurfaceNets
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.sqrt

/** Dettaglio del viso oltre le forme: i punti tirano la testa, il retro resta fermo, niente punte. */
class FaceWarpTest {
    /** «Testa»: sfera di raggio 100 (mm), davanti = −Y. */
    private fun head(): Pair<FloatArray, IntArray> {
        val n = 61; val c = 30f; val R = 25f
        val g = FloatArray(n * n * n) { q -> val i = q % n; val j = (q / n) % n; val k = q / (n * n); R - sqrt((i - c) * (i - c) + (j - c) * (j - c) + (k - c) * (k - c)) }
        val m = SurfaceNets.build(g, n)
        val v = FloatArray(m.pos.size)
        for (i in 0 until m.vCount) {
            val x = m.pos[i * 3] - c; val y = m.pos[i * 3 + 1] - c; val z = m.pos[i * 3 + 2] - c; val r = sqrt(x * x + y * y + z * z)
            v[i * 3] = x / r * 100f; v[i * 3 + 1] = y / r * 100f; v[i * 3 + 2] = z / r * 100f
        }
        return v to m.idx
    }

    /** Un «naso»: rilievo di 6 mm verso −Y centrato sul davanti. */
    private fun nose(x: Float, y: Float, z: Float): Float = 6f * exp(-(x * x + z * z) / (2 * 18f * 18f)) * (if (y < 0) 1f else 0f)

    @Test
    fun pointsPullTheFaceAndTheBackStays() {
        val (v, tri) = head()
        val n = v.size / 3
        val front = BooleanArray(n) { v[it * 3 + 1] < -40f }
        // 468 punti sul davanti, spostati dal naso lungo la normale (radiale), come MediaPipe che vede il naso vero
        val idx = (0 until n).filter { v[it * 3 + 1] < -60f }
        val step = maxOf(1, idx.size / 468)
        val targets = idx.filterIndexed { k, _ -> k % step == 0 }.take(468).map { i ->
            val x = v[i * 3]; val y = v[i * 3 + 1]; val z = v[i * 3 + 2]; val b = nose(x, y, z)
            floatArrayOf(x * (1 + b / 100f), y * (1 + b / 100f), z * (1 + b / 100f))
        }
        val res = FaceWarp.warp(v, tri, targets, front, 200f)!!
        assertTrue("agganciati ${res.pairs}", res.pairs > 300)
        assertTrue("distanza punti: prima ${res.before}, dopo ${res.after}", res.after < res.before * 0.35f)
        // la punta del naso esce di almeno 4 dei 6 mm
        var tip = -1; var best = Float.MAX_VALUE
        for (i in 0 until n) { val d = v[i * 3] * v[i * 3] + v[i * 3 + 2] * v[i * 3 + 2]; if (v[i * 3 + 1] < 0 && d < best) { best = d; tip = i } }
        val out = sqrt(res.v[tip * 3] * res.v[tip * 3] + res.v[tip * 3 + 1] * res.v[tip * 3 + 1] + res.v[tip * 3 + 2] * res.v[tip * 3 + 2]) - 100f
        assertTrue("punta del naso +$out mm", out > 4f && out < 7f)
        // il retro della testa non si muove
        var backMax = 0f
        for (i in 0 until n) if (v[i * 3 + 1] > 20f) {
            val dx = res.v[i * 3] - v[i * 3]; val dy = res.v[i * 3 + 1] - v[i * 3 + 1]; val dz = res.v[i * 3 + 2] - v[i * 3 + 2]
            backMax = maxOf(backMax, sqrt(dx * dx + dy * dy + dz * dz))
        }
        assertTrue("retro spostato di $backMax mm", backMax < 0.5f)
    }

    @Test
    fun farAwayPointsAreIgnored() {
        val (v, tri) = head()
        val n = v.size / 3
        val front = BooleanArray(n) { v[it * 3 + 1] < -40f }
        // punti di un altro viso, 40 mm davanti: non si agganciano
        val targets = (0 until 468).map { floatArrayOf(0f, -140f - it * 0.01f, 0f) }
        assertNull(FaceWarp.warp(v, tri, targets, front, 200f))
    }

    @Test
    fun exaggerationGrowsTheDifferenceNotTheHead() {
        val (mean, _) = head()
        val n = mean.size / 3
        val v = FloatArray(mean.size) { q -> val i = q / 3; mean[q] + (if (q % 3 == 1) -nose(mean[i * 3], mean[i * 3 + 1], mean[i * 3 + 2]) else 0f) }
        val e = FaceWarp.exaggerate(v, mean, 0.5f)
        var tip = -1; var best = Float.MAX_VALUE
        for (i in 0 until n) { val d = mean[i * 3] * mean[i * 3] + mean[i * 3 + 2] * mean[i * 3 + 2]; if (mean[i * 3 + 1] < 0 && d < best) { best = d; tip = i } }
        val d0 = mean[tip * 3 + 1] - v[tip * 3 + 1]; val d1 = mean[tip * 3 + 1] - e[tip * 3 + 1]
        assertTrue("naso: ${d0} mm → ${d1} mm", d1 > d0 * 1.35f && d1 < d0 * 1.65f)
        // retro: si sposta poco (solo il recentraggio)
        var backMax = 0f
        for (i in 0 until n) if (mean[i * 3 + 1] > 50f) backMax = maxOf(backMax, abs(e[i * 3 + 1] - v[i * 3 + 1]))
        assertTrue("retro $backMax mm", backMax < 1f)
    }
}
