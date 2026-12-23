package it.nik.foto3d.engine

import it.nik.foto3d.mesh.Mesh
import it.nik.foto3d.mesh.Sculpt
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.sin
import kotlin.math.sqrt

/** Il viso di troppo sulla nuca: una testa tonda (raggio 0,5) con o senza orbite e naso dietro. Il viso è largo 0,5; chi scatta sta a +X. */
class NapeTest {
    private val cam = Nape.Cam(ShapeGuide.View(1f, 0f, 0f, 1f, 200f, 128f, -200f, 128f, 256, 0.1f, 0.2f), 0f, 0f, 2f)
    private val w = 0.5f

    /** punti del viso (478) in coordinate (destra, su) attorno al centro, in larghezze di viso */
    private fun spots(): Array<FloatArray> {
        val p = Array(478) { floatArrayOf(0f, 0f) }
        val oval = intArrayOf(10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)
        for ((k, q) in oval.withIndex()) { val a = 2 * PI * k / 36; p[q] = floatArrayOf((0.5 * sin(a)).toFloat(), (0.65 * cos(a)).toFloat()) }
        for (q in intArrayOf(159, 145, 158, 153)) p[q] = floatArrayOf(-0.2f, 0.1f); for (q in intArrayOf(386, 374, 385, 380)) p[q] = floatArrayOf(0.2f, 0.1f)
        for (q in intArrayOf(105, 66, 63)) p[q] = floatArrayOf(-0.2f, 0.27f); for (q in intArrayOf(334, 296, 293)) p[q] = floatArrayOf(0.2f, 0.27f)
        p[9] = floatArrayOf(0f, 0.25f); p[151] = floatArrayOf(0f, 0.35f); return p
    }

    /** palla con il rilievo [k] di un viso dietro: due orbite e un naso */
    private fun head(k: Float): Mesh {
        val a = 240; val b = 120; val pos = FloatArray((a * (b - 1) + 2) * 3); val idx = ArrayList<Int>()
        fun put(q: Int, x: Double, y: Double, z: Double) {
            var r = 0.5; if (x < 0) { val u = y / (0.5 * w * 2); val v = z / w
                fun g(cx: Double, cy: Double, s: Double) = exp(-((u - cx) * (u - cx) + (v - cy) * (v - cy)) / (2 * s * s))
                r += k * w * (-0.06 * g(-0.2, 0.1, 0.07) - 0.06 * g(0.2, 0.1, 0.07) + 0.09 * g(0.0, 0.0, 0.06)) }
            pos[q * 3] = (x / 0.5 * r).toFloat(); pos[q * 3 + 1] = (y / 0.5 * r).toFloat(); pos[q * 3 + 2] = (z / 0.5 * r).toFloat() }
        for (j in 1 until b) for (i in 0 until a) { val t = PI * j / b; val f = 2 * PI * i / a; put((j - 1) * a + i, 0.5 * sin(t) * cos(f), 0.5 * sin(t) * sin(f), 0.5 * cos(t)) }
        val n = a * (b - 1); put(n, 0.0, 0.0, 0.5); put(n + 1, 0.0, 0.0, -0.5)
        for (i in 0 until a) { val e = (i + 1) % a; idx += listOf(n, i, e, n + 1, (b - 2) * a + e, (b - 2) * a + i)
            for (j in 0 until b - 2) { val p = j * a + i; val q = j * a + e; idx += listOf(p, p + a, q, q, p + a, q + a) } }
        return Mesh(pos, idx.toIntArray())
    }

    /** il viso visto da davanti, in pixel della foto */
    private fun photo() = FloatArray(478 * 3).also { o -> val c = FloatArray(3); for ((q, s) in spots().withIndex()) { cam.project(0.4f, s[0] * w, s[1] * w, c); o[q * 3] = c[0]; o[q * 3 + 1] = c[1] } }

    /** un rilevatore che dietro trova sempre un viso, al posto giusto */
    private fun always(pts: FloatArray): (IntArray, Int) -> FloatArray? {
        var look = 0; val all = HeadPatch.window(pts)
        return { _, size -> val g = floatArrayOf(1f, 0.68f, 1f)[look++]; val side = all[2] * g; val x0 = all[0] + (all[2] - side) / 2; val y0 = all[1] + (all[2] - side) / 2; val c = FloatArray(3)
            FloatArray(478 * 3).also { o -> for ((q, s) in spots().withIndex()) { cam.project(-0.45f, s[0] * w, s[1] * w, c); o[q * 3] = size - (c[0] - x0) * size / side; o[q * 3 + 1] = (c[1] - y0) * size / side } } }
    }

    private fun run(m: Mesh, detect: (IntArray, Int) -> FloatArray?) = Sculpt.adjacency(m).let { Nape.clean(cam, m.pos, m.idx, Sculpt.vertexNormals(m), it.vStart, it.vNb, photo(), detect) }

    @Test
    fun cameraGoesThereAndBack() {
        val a = FloatArray(3); val b = FloatArray(3)
        cam.project(0.3f, -0.2f, 0.4f, a); cam.point(a[0], a[1], a[2], b)
        assertEquals(0.3f, b[0], 1e-4f); assertEquals(-0.2f, b[1], 1e-4f); assertEquals(0.4f, b[2], 1e-4f)
    }

    @Test
    fun secondFaceIsFlattenedAndTheRestStays() {
        val m = head(1f); val r = run(m, always(photo()))!!
        assertNotNull("orbite ${r.eyes}", r.pos)
        fun off(p: FloatArray, back: Boolean): Double { var s = 0.0; var c = 0
            for (v in 0 until m.vCount) { val x = m.pos[v * 3]; if (back != (x < -0.35f)) continue
                s += abs(sqrt(p[v * 3] * p[v * 3] + p[v * 3 + 1] * p[v * 3 + 1] + p[v * 3 + 2] * p[v * 3 + 2]) - 0.5f); c++ }; return s / c }
        assertTrue("dietro ${off(m.pos, true)} → ${off(r.pos!!, true)}", off(r.pos!!, true) < 0.55 * off(m.pos, true))
        val again = run(Mesh(r.pos!!, m.idx), always(photo()))!!
        assertNull("dopo non c'è più un viso", again.pos); assertTrue("orbite ${r.eyes} → ${again.eyes}", again.eyes < 0.2f * r.eyes)
        for (v in 0 until m.vCount) if (m.pos[v * 3] > 0f) for (a in 0..2) assertEquals(m.pos[v * 3 + a], r.pos!![v * 3 + a], 0f)
    }

    @Test
    fun trueNapeIsLeftAlone() {
        // MediaPipe si sbaglia e vede un viso su una nuca liscia: niente orbite, non si tocca
        assertNull(run(head(0f), always(photo()))!!.pos)
        assertNull(run(head(1f)) { _, _ -> null })
    }
}
