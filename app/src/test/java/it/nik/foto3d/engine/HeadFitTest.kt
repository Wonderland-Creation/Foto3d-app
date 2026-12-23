package it.nik.foto3d.engine

import it.nik.foto3d.mesh.Printable
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/** La testa adattata fusa nel volume: una palla fa da testa, il motore ne ha fatto solo la buccia davanti. */
class HeadFitTest {
    private val n = 97; private val r = 0.87f; private val cell = 2 * r / (n - 1); private val thr = 25f; private val k = 25f / 0.05f
    private val size = 256
    /** si guarda da +X: destra +Y, su +Z */
    private val view = ShapeGuide.View(1f, 0f, 0f, 1f, 200f, 128f, -200f, 128f, size)

    private fun ball(rad: Float, zc: Float = 0f): HeadFit.Fit {
        val a = 48; val b = 24; val v = ArrayList<Float>(); val t = ArrayList<Int>()
        for (j in 0..b) for (i in 0 until a) { val p = PI * j / b; val q = 2 * PI * i / a
            v.add((rad * sin(p) * cos(q)).toFloat()); v.add((rad * sin(p) * sin(q)).toFloat()); v.add(zc + (rad * cos(p)).toFloat()) }
        for (j in 0 until b) for (i in 0 until a) { val p = j * a + i; val q = j * a + (i + 1) % a; t.addAll(listOf(p, p + a, q, q, p + a, q + a)) }
        return HeadFit.Fit(v.toFloatArray(), t.toIntArray(), FloatArray(0), emptyList(), 0f, 2 * rad, false)
    }
    private fun field(f: (Float, Float, Float) -> Float) = FloatArray(n * n * n) { q -> thr - f(-r + (q % n) * cell, -r + (q / n % n) * cell, -r + (q / (n * n)) * cell) * k }
    private fun at(g: FloatArray, x: Float, y: Float, z: Float) = g[Math.round((x + r) / cell) + n * (Math.round((y + r) / cell) + n * Math.round((z + r) / cell))]
    private fun disc(rad: Float) = FloatArray(size * size) { q -> val y = (q % size + 0.5f - 128) / 200; val z = (128 - q / size - 0.5f) / 200; if (sqrt(y * y + z * z) < rad) 1f else 0f }
    private val shell = field { x, y, z -> val d = sqrt(x * x + y * y + z * z); maxOf(d - 0.4f, 0.32f - d, 0.12f - x) }

    @Test
    fun fillsFromTheFaceToTheNape() {
        val g = shell.copyOf(); val head = ball(0.4f)
        val guide = HeadFit.guide(head, view, g, n, r, k, thr, disc(0.4f)) { _, _ -> true }
        assertTrue("è una maschera: ${guide.deep}", guide.deep < HeadFit.DEEP_ENOUGH)
        assertTrue(HeadFit.missing(g, n, r, thr, guide) > 0.4f)
        assertTrue(HeadFit.apply(g, n, r, guide, thr) > 0)
        // niente vuoto fra il viso e la nuca (la vecchia fusione lasciava una seconda testa staccata)
        var x = 0.36f; while (x > -0.34f) { assertTrue("vuoto a x=$x", at(g, x, 0f, 0.1f) > thr); x -= cell }
        // davanti non cambia niente, fuori dalla sagoma neanche
        for (y in listOf(0f, 0.1f, 0.2f)) assertEquals(at(shell, 0.42f, y, 0.05f) > thr, at(g, 0.42f, y, 0.05f) > thr)
        assertTrue(at(g, -0.45f, 0f, 0.1f) <= thr); assertTrue(at(g, 0f, 0.46f, 0.1f) <= thr)
    }

    @Test
    fun wholeHeadIsLeftAlone() {
        val g = field { x, y, z -> sqrt(x * x + y * y + z * z) - 0.42f }
        val guide = HeadFit.guide(ball(0.4f), view, g, n, r, k, thr, disc(0.42f)) { _, _ -> true }
        assertTrue(guide.deep > 0.95f)
        assertTrue(HeadFit.missing(g, n, r, thr, guide) < Thresholds.HEAD_MIN_MISSING)
    }

    @Test
    fun templateIsShrunkInsideTheSilhouetteNotSliced() {
        val f = HeadFit.inside(ball(0.4f), view, disc(0.34f), { _, _ -> true }, 0f)
        val z = (0 until f.v.size / 3).maxOf { f.v[it * 3 + 2] }; val y = (0 until f.v.size / 3).maxOf { abs(f.v[it * 3 + 1]) }
        assertTrue("cima $z", z in 0.31f..0.36f); assertTrue("larga $y", y < 0.37f)
        // la cima resta tonda: solo il polo sta alla quota massima
        assertTrue((0 until f.v.size / 3).count { f.v[it * 3 + 2] > z - 0.002f } <= 48)
    }

    @Test
    fun headCutByThePhotoGetsARoundTop() {
        // la foto finisce a z = 0,2: il motore chiude in piano; con i capelli è più larga della testa adattata
        val vTop = 128 - 0.2f * 200
        val g = field { x, y, z -> maxOf(sqrt(x * x + y * y + z * z) - 0.45f, z - 0.2f) }
        val seen: (Float, Float) -> Boolean = { _, v -> v >= vTop }
        val mask = disc(0.45f).also { m -> for (q in m.indices) if (q / size < vTop) m[q] = 0f }
        val head = HeadFit.inside(ball(0.4f), view, mask, seen, 0f)
        val guide = HeadFit.guide(head, view, g, n, r, k, thr, mask, inPhoto = seen)
        HeadFit.apply(g, n, r, guide, thr)
        val c = HeadFit.crown(head, guide, view, g, n, r, k, thr, mask, seen, 0f)
        assertNotNull(c); HeadFit.apply(g, n, r, c!!, thr)
        assertTrue(at(g, 0f, 0f, 0.38f) > thr); assertTrue(at(g, 0f, 0f, 0.55f) <= thr)
        // continua i capelli: sopra il taglio è più larga della testa nuda, e si stringe salendo
        fun wide(z: Float) = (0 until n).count { at(g, 0f, -r + it * cell, z) > thr }
        assertTrue(wide(0.24f) > 2 * sqrt(0.16f - 0.24f * 0.24f) / cell); assertTrue(wide(0.24f) <= wide(0.18f) + 1); assertTrue(wide(0.36f) < wide(0.24f))
        // foto intera: niente calotta
        assertNull(HeadFit.crown(ball(0.4f), guide, view, g, n, r, k, thr, disc(0.45f), { _, _ -> true }, 0f))
    }

    @Test
    fun specksAreDropped() {
        val g = shell.copyOf(); val q = 3 + n * (48 + n * 48); g[q] = thr + 100f
        assertEquals(1, Printable.dropSpecks(g, n, thr)); assertTrue(g[q] <= thr); assertEquals(at(shell, 0.36f, 0f, 0f), at(g, 0.36f, 0f, 0f), 0.01f)
    }
}
