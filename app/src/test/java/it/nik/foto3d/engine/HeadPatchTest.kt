package it.nik.foto3d.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/** Teste a parte con TripoSR: sagoma del ritaglio e ritorno al posto giusto. */
class HeadPatchTest {
    private val n = 97; private val r = 0.87f; private val cell = 2 * r / (n - 1); private val thr = 25f
    private val oval = intArrayOf(10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
        152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)

    /** viso largo [w] centrato in (cx, cy), i punti a cupola: z piccolo = vicino */
    private fun face(cx: Float, cy: Float, w: Float): FloatArray {
        val p = FloatArray(478 * 3)
        for (q in 0 until 478) { val a = q * 2.4; val d = sqrt((q % 97) / 97.0) * 0.45; p[q * 3] = cx + (w * d * cos(a)).toFloat(); p[q * 3 + 1] = cy + (w * 1.3 * d * sin(a)).toFloat() }
        for ((k, q) in oval.withIndex()) { val a = -PI / 2 + 2 * PI * k / 36; p[q * 3] = cx + (w / 2 * cos(a)).toFloat(); p[q * 3 + 1] = cy + (w * 0.65 * sin(a)).toFloat() }
        for (q in 0 until 478) { val x = (p[q * 3] - cx) / w; val y = (p[q * 3 + 1] - cy) / w; p[q * 3 + 2] = w * (x * x + y * y) * 1.2f }
        return p
    }

    @Test
    fun freeSidesTakeTheShoulders() {
        val s = HeadPatch.shape(face(500f, 400f, 100f), 1000, 1000)!!
        assertFalse(s.tightTop)
        assertTrue("capelli larghi", s.crop(585f, 380f) > 0f); assertTrue("spalle", s.crop(610f, 560f) > 0f); assertTrue("sotto le spalle no", s.crop(500f, 640f) < 0f)
        // nel volume torna solo la testa con il collo, che sfuma
        assertEquals(1f, s.weight(500f, 400f), 0f); assertEquals(0f, s.weight(610f, 560f), 0f)
        assertTrue(s.weight(500f, 475f) in 0.05f..0.95f)
    }

    @Test
    fun photoBorderAndHandMakeItTight() {
        // il bordo destro della foto taglia i capelli, in alto pure; a sinistra una mano
        val hand = FloatArray(63) { i -> when (i % 3) { 0 -> 425f - i / 3; 1 -> 330f - i; else -> 0f } }
        val s = HeadPatch.shape(face(500f, 90f + 65f, 100f), 575, 1000, listOf(hand.also { for (q in 0 until 21) it[q * 3 + 1] = 190f - q * 5 }))!!
        assertTrue(s.tightTop); assertEquals(0.6f, s.left, 0f); assertEquals(0.6f, s.right, 0f)
        assertTrue("niente spalle", s.crop(560f, 330f) < 0f)
        assertEquals("i resti della testa piatta fino al bordo si tolgono", 1f, s.weight(573f, 120f), 0f)
        assertEquals("la mano resta", 0f, s.weight(425f, 150f), 0f)
        assertTrue("la cima resta tonda dentro la foto", s.depth(500f, 1f) < 6f)
    }

    private fun view() = ShapeGuide.View(1f, 0f, 0f, 1f, 200f, 128f, -200f, 128f, 256)
    private fun field(f: (Float, Float, Float) -> Float) = FloatArray(n * n * n) { q -> thr - f(-r + (q % n) * cell, -r + (q / n % n) * cell, -r + (q / (n * n)) * cell) * 500f }
    private fun at(g: FloatArray, x: Float, y: Float, z: Float) = HeadPatch.sample(g, n, r, floatArrayOf(x, y, z))

    @Test
    fun roundHeadReplacesTheFlatOne() {
        // corpo: una lastra (testa compresa); testa: una palla. Foto 1000 px: 1 px = 256/1000 dell'immagine preparata
        val slab = field { x, y, z -> maxOf(kotlin.math.abs(x) - 0.05f, kotlin.math.abs(y) - 0.12f, kotlin.math.abs(z) - 0.6f) }
        val ball = field { x, y, z -> sqrt(x * x + y * y + z * z) - 0.5f }
        val body = HeadPatch.Frame(view(), 0f, 0f, 1000f / 256)
        // testa al centro del volume del corpo in alto: z = 0,4 → v = 48 → y = 187 px; diametro 0,24 → 187 px
        val w = 150f; val p = face(500f, 187f, w); val shape = HeadPatch.shape(p, 1000, 1000)!!
        val head = HeadPatch.Frame(view(), 500f - 128f * 0.94f, 187f - 128f * 0.94f, 0.94f)
        val pl = HeadPatch.place(body, slab, n, head, ball, n, thr, r, shape, p)
        assertNotNull(pl); assertEquals(0.94f * 256 / 1000, pl!!.k, 0.01f)
        val g = slab.copyOf(); assertTrue(HeadPatch.apply(g, n, r, thr, pl, ball, n) > 0)
        // il davanti resta dov'era, dietro la testa ora è tonda e profonda; il corpo sotto non cambia
        assertTrue(at(g, -0.12f, 0f, 0.4f) > thr); assertTrue(at(slab, -0.12f, 0f, 0.4f) <= thr); assertTrue(at(g, 0.12f, 0f, 0.4f) <= thr)
        assertEquals(at(slab, 0f, 0f, -0.3f), at(g, 0f, 0f, -0.3f), 0f); assertTrue(at(g, -0.12f, 0f, -0.3f) <= thr)
        // per la rifinitura i valori vengono dalla testa, nel suo sistema
        val v = HeadPatch.values(floatArrayOf(-0.1f, 0f, 0.4f, 0f, 0f, -0.3f), floatArrayOf(-1f, -1f), g, n, r, pl) { q -> FloatArray(q.size / 3) { 77f } }
        assertEquals(77f, v[0], 0f); assertEquals(-1f, v[1], 0f)
    }

    @Test
    fun inwardFaceIsRefused() {
        val slab = field { x, y, z -> maxOf(kotlin.math.abs(x) - 0.05f, kotlin.math.abs(y) - 0.2f, kotlin.math.abs(z) - 0.6f) }
        // TripoSR al contrario: una scodella, il viso all'incavo
        val bowl = field { x, y, z -> val d = sqrt((x - 0.3f) * (x - 0.3f) + y * y + z * z); maxOf(d - 0.55f, 0.5f - d, x - 0.2f) }
        val p = face(500f, 187f, 150f); val head = HeadPatch.Frame(view(), 500f - 128f * 0.94f, 187f - 128f * 0.94f, 0.94f)
        assertNull(HeadPatch.place(HeadPatch.Frame(view(), 0f, 0f, 1000f / 256), slab, n, head, bowl, n, thr, r, HeadPatch.shape(p, 1000, 1000)!!, p))
    }

    @Test
    fun featuresGoBackWhereThePhotoHasThem() {
        val p = face(500f, 400f, 100f); val made = p.copyOf()
        // naso, bocca e mento 10 px più in alto, fronte ferma
        for (q in 0 until 478) { val y = p[q * 3 + 1]; made[q * 3 + 1] = y - 10f * ((y - 380f) / 60f).coerceIn(0f, 1f) }
        val w = HeadPatch.warp(p, made, 100f)!!; val o = FloatArray(2)
        w.at(500f, 450f, o); assertEquals(-9.5f, o[1], 1.5f); assertEquals(0f, o[0], 0.5f)
        w.at(500f, 350f, o); assertEquals(0f, o[1], 1f)
        w.at(500f, 560f, o); assertEquals("lontano dal viso niente", 0f, o[1], 0f)
        // un altro viso, lontano: non si usa
        assertNull(HeadPatch.warp(p, FloatArray(p.size) { p[it] + 60f }, 100f))
    }

    @Test
    fun cutSideIsClosedFrontIsKept() {
        val p = face(500f, 187f, 150f); val f = HeadPatch.Frame(view(), 500f - 128f * 0.94f, 187f - 128f * 0.94f, 0.94f)
        // una palla con un solco profondo sul fianco e uno sul viso, tagliata dal bordo destro della foto
        val ball = field { x, y, z -> maxOf(sqrt(x * x + y * y + z * z) - 0.5f, 0.05f - maxOf(kotlin.math.abs(x + 0.05f), 0.4f - y), 0.03f - maxOf(kotlin.math.abs(y), 0.4f - x)) }
        val shape = HeadPatch.shape(p, 600, 1000)!!; val g = ball.copyOf()
        assertTrue(at(ball, -0.05f, 0.44f, 0f) <= thr); assertTrue(at(ball, 0.44f, 0f, 0f) <= thr)
        assertTrue(HeadPatch.mend(g, n, thr, r, f, shape) > 0)
        assertTrue("il solco di lato è chiuso", at(g, -0.05f, 0.44f, 0f) > thr); assertEquals("il viso non si tocca", at(ball, 0.44f, 0f, 0f), at(g, 0.44f, 0f, 0f), 0f)
        // con tutti e due i lati liberi non si fa niente
        assertEquals(0, HeadPatch.mend(g, n, thr, r, f, HeadPatch.shape(p, 1000, 1000)!!))
    }
}
