package it.nik.foto3d.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.hypot

/** Le parti in Kotlin puro dello scontorno offline: ingresso come rembg, uscita alla misura della foto. */
class OfflineSegmenterTest {
    @Test
    fun inputIsScaledByTheBrightestValue() {
        // due pixel: grigio 100 e bianco 200 → diviso per 200, meno 0,5
        val x = OfflineSegmenter.input(intArrayOf(0xFF646464.toInt(), 0xFFC8C8C8.toInt()), 1) // lato 1: si converte solo il primo, il massimo è su tutti
        assertEquals(100f / 200f - 0.5f, x[0], 1e-6f)
    }

    @Test
    fun outputBecomesAMaskOfThePhotoSize() {
        // uscita 64×64 con un disco «alto» (soggetto) su fondo «basso», valori qualsiasi (logit)
        val side = 64
        val raw = FloatArray(side * side) { q -> if (hypot(q % side - 31.5, q / side - 31.5) < 20) 7f else -3f }
        val w = 300; val h = 200
        val a = OfflineSegmenter.alpha(raw, side, w, h)!!
        // il disco, stirato sulla foto, è un'ellisse con semiassi 20/64 della foto
        val truth = BooleanArray(w * h) { q ->
            val x = (q % w + 0.5) / w * side - 32.0; val y = (q / w + 0.5) / h * side - 32.0
            hypot(x, y) < 20
        }
        val iou = OfflineSegmenter.iou(a, truth)
        assertTrue("IoU $iou", iou > 0.95f)
        assertEquals(255, a[(h / 2) * w + w / 2].toInt() and 0xFF)
        assertEquals(0, a[0].toInt() and 0xFF)
    }

    @Test
    fun flatOutputOrTinySubjectMeansNothingFound() {
        assertNull(OfflineSegmenter.alpha(FloatArray(16 * 16) { 1f }, 16, 100, 100))
        val raw = FloatArray(64 * 64) { if (it == 64 * 32 + 32) 5f else 0f }   // un pixel solo
        assertNull(OfflineSegmenter.alpha(raw, 64, 1000, 1000))
    }
}
