package it.nik.foto3d.mesh

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Invarianti della superficie da stampare: chiusa (ogni lato in esattamente due triangoli, percorso nei due
 * versi), volume positivo e vicino a quello vero, misure in mm come chieste.
 */
class MeshInvariantsTest {
    /** Campo «dentro > 0» di una sfera di raggio r celle, centrata nella griglia n³. */
    private fun sphere(n: Int, r: Float): FloatArray {
        val c = (n - 1) / 2f
        return FloatArray(n * n * n) { q ->
            val i = q % n; val j = (q / n) % n; val k = q / (n * n)
            r - sqrt((i - c) * (i - c) + (j - c) * (j - c) + (k - c) * (k - c))
        }
    }

    /** Lati orientati: in una mesh chiusa e coerente ogni lato a→b ha il gemello b→a, una volta sola. */
    private fun assertClosed(m: Mesh) {
        val edges = HashMap<Long, Int>()
        for (t in 0 until m.idx.size / 3) for (e in 0 until 3) {
            val a = m.idx[t * 3 + e]; val b = m.idx[t * 3 + (e + 1) % 3]
            assertTrue("triangolo degenere", a != b)
            val key = a.toLong() shl 32 or b.toLong()
            edges[key] = (edges[key] ?: 0) + 1
        }
        for ((key, count) in edges) {
            assertEquals("lato ripetuto nello stesso verso (non-manifold)", 1, count)
            val a = (key ushr 32).toInt(); val b = (key and 0xffffffffL).toInt()
            assertEquals("lato senza gemello: mesh aperta", 1, edges[b.toLong() shl 32 or a.toLong()] ?: 0)
        }
    }

    @Test
    fun surfaceNetsSphereIsClosedWithRightVolume() {
        val n = 40; val r = 14f
        val m = SurfaceNets.build(sphere(n, r), n)
        assertTrue(m.idx.isNotEmpty())
        assertClosed(m)
        val expected = 4.0 / 3.0 * PI * r * r * r
        val v = m.volume()
        assertTrue("volume ${v.toInt()} contro ${expected.toInt()}", abs(v - expected) / expected < 0.08)
    }

    @Test
    fun surfaceNetsWithInsideTouchingBorderStaysClosedAfterBorderClamp() {
        // la griglia tocca il bordo: Printable forza i bordi «fuori» proprio per chiuderla
        val n = 24
        val f = FloatArray(n * n * n) { 1f }
        for (q in f.indices) {
            val i = q % n; val j = (q / n) % n; val k = q / (n * n)
            if (i == 0 || j == 0 || k == 0 || i == n - 1 || j == n - 1 || k == n - 1) f[q] = -1f
        }
        assertClosed(SurfaceNets.build(f, n))
    }

    @Test
    fun printableSphereHasRequestedSizeAndIsClosed() {
        val n = 48
        val res = Printable.build(sphere(n, 18f), n, 0f, 1f,
            PrintParams(dimMm = 50f, dimAxis = "max", flatBase = false, cutMm = 0f, up = Up.PZ),
            colorFn = null, progress = { _, _ -> })
        assertClosed(res.mesh)
        val maxDim = res.dimsMm.max()
        assertTrue("lato più lungo $maxDim mm invece di 50", abs(maxDim - 50f) < 1.5f)
        assertTrue("volume non positivo", res.volumeCm3 > 0)
        // sfera di 50 mm: ~65,4 cm³ (la levigatura toglie un po')
        assertTrue("volume ${res.volumeCm3} cm³", res.volumeCm3 in 55.0..70.0)
    }
}
