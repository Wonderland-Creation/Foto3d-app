package it.nik.foto3d.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.hypot
import kotlin.math.sqrt

/** Teste di profilo: dove cercarle, quando crederci, stampo chiuso, griglia più fitta. */
class HeadMoldTest {
    private fun hair(vararg blobs: FloatArray) = HeadMold.Mask(0f, 0f, 2f, 300, 400, BooleanArray(300 * 400) { q -> val x = (q % 300) * 2f; val y = (q / 300) * 2f; blobs.any { hypot(x - it[0], y - it[1]) < it[2] } })

    @Test
    fun hairOfKnownFacesIsSkipped() {
        val m = hair(floatArrayOf(400f, 100f, 60f), floatArrayOf(100f, 500f, 50f), floatArrayOf(300f, 700f, 6f))
        assertEquals("tutte e due le chiome, non il puntino", 2, HeadMold.looks(m, emptyList(), 80f).size)
        val l = HeadMold.looks(m, listOf(floatArrayOf(400f, 160f, 130f)), 80f)
        assertEquals(1, l.size); assertTrue(l[0].all { hypot(it.cx - 100f, it.cy - 500f) < 40f }); assertTrue(l[0].map { it.deg }.distinct().size == 5)
    }

    @Test
    fun lookGoesBackToThePhoto() {
        // il centro resta centro; con 90° la destra del riquadro è il basso della foto
        val k = HeadMold.Look(200f, 300f, 256f, 90f); val b = k.back(floatArrayOf(256f, 256f, 0f, 512f, 256f, 10f), 512)
        assertEquals(200f, b[0], 1e-3f); assertEquals(300f, b[1], 1e-3f); assertEquals(200f, b[3], 1e-3f); assertEquals(428f, b[4], 1e-3f); assertEquals(5f, b[5], 1e-3f)
    }

    private fun face(dx: Float, dy: Float) = FloatArray(478 * 3) { i -> when (i % 3) { 0 -> dx + (i / 3 % 20) * 5f; 1 -> dy + (i / 3 / 20) * 5f; else -> 0f } }.also { it[31] = dy; it[457] = dy + 120f; it[30] = dx; it[456] = dx }

    @Test
    fun onlyLooksThatAgreeCount() {
        assertNull("poche", HeadMold.agree(List(4) { face(100f, 100f) }))
        assertNull("sparse", HeadMold.agree(List(9) { face(100f + it * 60f, 100f) }))
        val p = HeadMold.agree(List(7) { face(100f + it % 3, 100f) } + face(400f, 300f) + face(20f, 0f))
        assertNotNull(p); assertEquals(101f, p!![0], 1.1f)
    }

    @Test
    fun moldHolesAreClosed() {
        // un cubo senza la faccia di sotto: chiuso ne ha una in più, e ogni spigolo ha il suo gemello
        val v = floatArrayOf(0f, 0f, 0f, 1f, 0f, 0f, 1f, 1f, 0f, 0f, 1f, 0f, 0f, 0f, 1f, 1f, 0f, 1f, 1f, 1f, 1f, 0f, 1f, 1f)
        val t = intArrayOf(4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7)
        val c = HeadMold.closed(HeadFit.Fit(v, t, FloatArray(0), emptyList(), 0f, 1f, false)); assertEquals(27, c.v.size); val e = HashSet<Pair<Int, Int>>()
        for (q in 0 until c.tri.size / 3) for (k in 0..2) assertTrue(e.add(c.tri[q * 3 + k] to c.tri[q * 3 + (k + 1) % 3]))
        assertTrue(e.all { (it.second to it.first) in e })
    }

    @Test
    fun finerGridKeepsTheSurface() {
        val n = 33; val r = 0.87f; val g = FloatArray(n * n * n) { q -> val x = q % n - 16f; val y = q / n % n - 16f; val z = q / (n * n) - 16f; 25f + (10f - sqrt(x * x + y * y + z * z)) * 5f }
        val f = HeadPatch.regrid(g, n, 65)
        for (p in listOf(floatArrayOf(0.3f, 0.1f, -0.2f), floatArrayOf(-0.5f, 0.2f, 0.1f))) assertEquals(HeadPatch.sample(g, n, r, p), HeadPatch.sample(f, 65, r, p), 0.6f)
    }
}
