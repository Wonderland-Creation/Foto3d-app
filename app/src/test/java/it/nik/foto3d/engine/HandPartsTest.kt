package it.nik.foto3d.engine

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max

/** Mano rifatta dai 21 punti: libera si scrive, appoggiata a qualcosa si lascia quella del motore. */
class HandPartsTest {
    private val n = 97; private val r = 0.87f; private val cell = 2 * r / (n - 1); private val thr = 25f; private val k = 500f

    /** mano aperta verso l'alto (z), palmo largo 0,14, polso in z = 0 */
    private fun hand(): HandParts.Hand {
        val p = FloatArray(63); fun set(i: Int, y: Float, z: Float) { p[i * 3 + 1] = y; p[i * 3 + 2] = z }
        set(0, 0f, 0f)
        for (f in 0..4) for (s in 0..3) if (f == 0) set(1 + s, -0.05f - s * 0.035f, 0.05f + s * 0.035f) else set(1 + f * 4 + s, -0.07f + (f - 1) * 0.047f, 0.16f + s * 0.05f)
        return HandParts.Hand(p, 0.14f)
    }
    private fun field(f: (Float, Float, Float) -> Float) = FloatArray(n * n * n) { q -> thr - f(-r + (q % n) * cell, -r + (q / n % n) * cell, -r + (q / (n * n)) * cell).coerceIn(-0.1f, 0.1f) * k }
    /** il braccio, e una moffola al posto della mano */
    private val arm = { x: Float, y: Float, z: Float -> minOf(max(hypot(x, y) - 0.05f, max(z - 0.02f, -0.7f - z)), max(max(abs(x) - 0.03f, abs(y) - 0.09f), max(z - 0.33f, -z))) }

    @Test
    fun freeHandIsRebuilt() {
        val g = field(arm); assertTrue(HandParts.apply(g, n, thr, r, hand(), k) > 0)
    }

    @Test
    fun handOnTheHeadIsLeftAlone() {
        // dietro la mano una testa: togliendole il posto resterebbe un buco
        val g = field { x, y, z -> minOf(arm(x, y, z), max(max(abs(x + 0.2f) - 0.2f, abs(y) - 0.35f), abs(z - 0.25f) - 0.3f)) }; val was = g.copyOf()
        assertEquals(-1, HandParts.apply(g, n, thr, r, hand(), k)); assertArrayEquals(was, g, 0f)
    }

    @Test
    fun looseHandIsLeftAlone() {
        val g = field { x, y, z -> max(max(abs(x) - 0.03f, abs(y) - 0.09f), max(z - 0.33f, 0.1f - z)) }; val was = g.copyOf()
        assertEquals(-1, HandParts.apply(g, n, thr, r, hand(), k)); assertArrayEquals(was, g, 0f)
    }
}
