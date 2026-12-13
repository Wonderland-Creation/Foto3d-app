package it.nik.foto3d.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Test
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Teste a parte: la posa dalla foto ritrova scala e posizione di una testa nota, e il campo innestato vale la testa
 * dentro il ritaglio e il gruppo fuori.
 * Scena: testa (sfera r 0.28 in (Y 0.3, Z 0.2)) su un busto (scatola); foto con 0.002 unità per pixel, centro (500, 400).
 */
class HeadGraftTest {
    private val b = 1f
    private val s = 0.002f
    private fun u(y: Float) = 500f + y / s
    private fun v(z: Float) = 400f - z / s

    private fun grid(n: Int, f: (Float, Float, Float) -> Float): FloatArray {
        val step = 2f * b / (n - 1)
        return FloatArray(n * n * n) { q -> val i = q % n; val j = (q / n) % n; val k = q / (n * n); f(-b + i * step, -b + j * step, -b + k * step) }
    }

    private fun sphere(x: Float, y: Float, z: Float, cx: Float, cy: Float, cz: Float, r: Float) =
        (r - sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy) + (z - cz) * (z - cz))) * 50f

    private fun box(x: Float, y: Float, z: Float) =
        minOf(0.2f - kotlin.math.abs(x), minOf(y + 0.5f, 0.6f - y), minOf(z + 0.8f, -0.1f - z)) * 50f

    private val k = 0.4f
    private val t = floatArrayOf(0.05f, 0.3f, 0.2f)
    private val n = 97
    private val nh = 97
    private val group = grid(n) { x, y, z -> max(sphere(x, y, z, t[0], t[1], t[2], 0.28f), box(x, y, z)) }
    private val head = grid(nh) { x, y, z -> sphere(x, y, z, 0f, 0f, 0f, 0.7f) }
    private val crop = intArrayOf(480, 140, 820, 480)

    private fun placement(): HeadGraft.Placement {
        val gMap = HeadGraft.pixelMap(group, n, b, u(-0.5f), u(0.6f), v(0.48f), v(-0.8f))
        assertNotNull(gMap)
        val pl = HeadGraft.place(group, n, gMap!!, head, nh, b, crop, u(0.02f), u(0.58f), v(0.48f), v(-0.08f))
        assertNotNull(pl)
        return pl!!
    }

    @Test fun poseFromPhoto() {
        val pl = placement()
        val cell = 2f * b / (n - 1)
        assertEquals(k, pl.k, 0.03f)
        assertEquals(t[0], pl.tx, 2 * cell)
        assertEquals(t[1], pl.ty, 2 * cell)
        assertEquals(t[2], pl.tz, 2 * cell)
    }

    @Test fun fieldIsHeadInsideCropAndGroupOutside() {
        val pl = placement()
        val headVal: (FloatArray) -> FloatArray = { p -> FloatArray(p.size / 3) { 7f } }
        val f = HeadGraft.Field(b, HeadGraft.gridLookup(group, n, b), listOf(pl to headVal))
        // centro della testa: peso 1, valore della testa in unità di gruppo (k·7)
        val inside = f.values(floatArrayOf(t[0], t[1], t[2]))[0]
        assertEquals(pl.k * 7f, inside, 1e-4f)
        // busto, fuori dal ritaglio: resta il gruppo
        val p = floatArrayOf(0f, -0.4f, -0.5f)
        assertEquals(HeadGraft.gridLookup(group, n, b)(p)[0], f.values(p)[0], 1e-6f)
        // peso: 1 al centro del ritaglio, 0 fuori, in mezzo sulla sfumatura
        assertEquals(1f, pl.weight(t[1], t[2]), 1e-6f)
        assertEquals(0f, pl.weight(-0.4f, -0.5f), 1e-6f)
    }

    @Test fun refineFixesAWrongScale() {
        val pl = placement()
        // posa sbagliata del 10% in scala e di 0.03 in altezza: l'ICP la riporta indietro
        val bad = pl.copyWith(pl.k * 1.1f, pl.tx, pl.ty, pl.tz + 0.03f)
        val hs = Parts.surfacePoints(head, nh, 0f, b, 20_000)
        val gs = Parts.surfacePoints(group, n, 0f, b, 60_000)
        val r = HeadGraft.refine(bad, hs, gs, 2f * b / (n - 1))
        val cell = 2f * b / (n - 1)
        assertEquals(k, r.k, 0.02f)
        assertEquals(t[2], r.tz, 1.5f * cell)
        assertEquals(t[1], r.ty, 1.5f * cell)
    }

    @Test fun widenVeilGrowsOnlyRealSurfaces() {
        // velo sottile (un piano dentro, 1 cella) e una valle debole (resta fuori): il massimo 3×3×3 allarga il velo a 3 celle
        val m = 9
        val g = FloatArray(m * m * m) { q -> val i = q % m; if (i == 4) 1f else if (i == 1) -0.5f else -3f }
        HeadGraft.widenVeil(g, m)
        val row = FloatArray(m) { g[it + m * (4 + m * 4)] }
        assertEquals(1f, row[3], 0f); assertEquals(1f, row[5], 0f); assertEquals(-0.5f, row[2], 0f)
        assertEquals(-0.5f, row[0], 0f)
        // campionatore: nei nodi vale la griglia, fra due nodi la media
        val s = HeadGraft.sampler(g, m, 1f)
        val step = 2f / (m - 1)
        assertEquals(1f, s(floatArrayOf(-1f + 4 * step, 0f, 0f))[0], 1e-5f)
        assertEquals(0.25f, s(floatArrayOf(-1f + 1.5f * step, 0f, 0f))[0], 1e-5f)
    }

    @Test fun headBoxFromOval() {
        // viso largo 100 px: ovale fra x 450..550, y 300..420
        val pts = FloatArray(478 * 3)
        for ((c, q) in HeadGraft.OVAL.withIndex()) {
            val a = 2 * Math.PI * c / HeadGraft.OVAL.size
            pts[q * 3] = (500 + 50 * kotlin.math.sin(a)).toFloat(); pts[q * 3 + 1] = (360 - 60 * kotlin.math.cos(a)).toFloat()
        }
        val bx = HeadGraft.headBox(pts, 2000, 2000)
        // sopra 0.9 larghezze, sotto 0.6: alto 120 + 150 = 270, quadrato centrato sul viso
        assertEquals((300 - 90).toFloat(), bx[1].toFloat(), 1f)
        assertEquals((420 + 60).toFloat(), bx[3].toFloat(), 1f)
        assertEquals((500 - 135).toFloat(), bx[0].toFloat(), 1f)
        assertEquals((500 + 135).toFloat(), bx[2].toFloat(), 1f)
    }
}
