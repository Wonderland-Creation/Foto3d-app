package it.nik.foto3d.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/** Un ellissoide con un naso (così davanti e lati non sono uguali), visto da foto ortografiche fatte qui. */
class PhotoAlignTest {
    private val size = 256

    /** Mesh del soggetto: semiassi (profondità lungo X, larghezza lungo Y, altezza lungo Z), più un naso verso +X. */
    private fun subject(depth: Float): Pair<FloatArray, IntArray> {
        val nu = 96; val nv = 48
        val p = FloatArray(nu * (nv + 1) * 3); val idx = ArrayList<Int>()
        for (j in 0..nv) for (i in 0 until nu) {
            val a = i * 2 * Math.PI / nu; val b = Math.PI * j / nv
            val x = (sin(b) * cos(a)).toFloat(); val y = (sin(b) * sin(a)).toFloat(); val z = -cos(b).toFloat()
            val nose = if (x > 0.9f) (x - 0.9f) * 4f else 0f
            val q = (j * nu + i) * 3
            p[q] = depth * (x * 0.5f + nose); p[q + 1] = 0.4f * y; p[q + 2] = 0.7f * z
            if (j < nv) { val r = j * nu + (i + 1) % nu; val s = q / 3; idx += listOf(s, r, s + nu, r, r + nu, s + nu) }
        }
        return p to idx.toIntArray()
    }

    /** Maschera del soggetto da una direzione (gradi attorno a Z, 0 = davanti). */
    private fun photo(m: Pair<FloatArray, IntArray>, deg: Double): FloatArray {
        val t = Math.toRadians(deg); val c = cos(t).toFloat(); val s = sin(t).toFloat()
        val d = PhotoMeasure.draw(m.first, m.second, ShapeGuide.View(c, s, -s, c, 130f, 128f, -130f, 128f, size))
        return FloatArray(size * size) { if (d.hit[(it / size * PhotoMeasure.G / size) * PhotoMeasure.G + it % size * PhotoMeasure.G / size]) 1f else 0f }
    }
    private val inside = { _: Float, _: Float -> true }

    @Test
    fun theFrontIsFound() {
        val m = subject(1f)
        val c = PhotoAlign.candidates(size, photo(m, 0.0), inside, m.first, (0 until 8).toList())
        val best = c.maxOf { it.iou }
        assertTrue("$best", best > 0.93f)
        assertEquals(1f, c.filter { it.iou >= best - 0.03f }.maxBy { it.view.dx }.view.dx, 1e-3f)
    }

    @Test
    fun aSidePhotoSaysHowDeepTheSubjectIs() {
        val real = subject(1f); val flat = subject(0.75f)   // il motore l'ha fatto troppo piatto
        val d = PhotoAlign.depthFromSide(size, photo(real, 90.0), inside, flat.first, 1f, 0f, listOf(1, 2, 3))
        assertNotNull(d)
        assertEquals(1.33f, d!!.scale, 0.08f)
        // applicata al volume: i punti tornano dove devono
        val src = PhotoAlign.stretch(flat.first, 1.005f, 1f, 0f, d.scale)!!
        val back = src(floatArrayOf(0.3f, 0.1f, 0.2f))
        assertEquals(0.1f, back[1], 1e-6f); assertEquals(0.2f, back[2], 1e-6f); assertTrue(back[0] < 0.3f)
    }

    @Test
    fun aGoodDepthIsLeftAloneAndAFrontPhotoSaysNothing() {
        val real = subject(1f)
        assertNull(PhotoAlign.depthFromSide(size, photo(real, 90.0), inside, real.first, 1f, 0f, listOf(1, 2, 3)))
        assertNull(PhotoAlign.depthFromSide(size, photo(real, 0.0), inside, real.first, 1f, 0f, listOf(0, 4)))
    }

    /** Il voto sul pezzo finito vede forma e dettaglio, non solo la sagoma. */
    @Test
    fun theMeasureSeesTheSurface() {
        val (p, idx) = subject(1f)
        val view = ShapeGuide.View(1f, 0f, 0f, 1f, 130f, 128f, -130f, 128f, size)
        val bumpy = p.copyOf().also { for (v in 0 until it.size / 3) if (it[v * 3] > 0.1f) it[v * 3] += 0.03f * sin(it[v * 3 + 1] * 40f) * sin(it[v * 3 + 2] * 30f) }
        // le normali della «foto» sono quelle del soggetto con i rilievi
        val d = PhotoMeasure.draw(bumpy, idx, view)
        val nm = NormalMap(0f, 0f, size.toFloat() / PhotoMeasure.G, PhotoMeasure.G, PhotoMeasure.G, d.n)
        val mask = photo(p to idx, 0.0); val same: (Float, Float, FloatArray) -> Unit = { u, v, o -> o[0] = u; o[1] = v }
        val good = PhotoMeasure.measure(PhotoMeasure.draw(bumpy, idx, view), view, mask, inside, nm, same)
        val smooth = PhotoMeasure.measure(PhotoMeasure.draw(p, idx, view), view, mask, inside, nm, same)
        assertTrue("${good.detail} ${smooth.detail}", good.detail!! > 0.95f && smooth.detail!! < 0.75f)
        assertEquals(good.iou, smooth.iou, 0.01f)
        val ball = FloatArray(p.size) { k -> val v = k / 3; val l = sqrt(p[v * 3] * p[v * 3] + p[v * 3 + 1] * p[v * 3 + 1] + p[v * 3 + 2] * p[v * 3 + 2]); p[k] / l * 0.55f }
        val wrong = PhotoMeasure.measure(PhotoMeasure.draw(ball, idx, view), view, mask, inside, nm, same)
        assertTrue("${wrong.iou} ${wrong.shape}", wrong.iou < 0.85f && abs(good.shape!!) > wrong.shape!!)
    }
}
