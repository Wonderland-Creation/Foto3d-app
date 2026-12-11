package it.nik.foto3d.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** Varianti: vince la forma la cui sagoma frontale assomiglia alla foto, a qualunque scala e posizione. */
class SeedScreenTest {
    private val res = 41

    /** Scatola nella griglia (coordinate i=X verso chi scatta, j=Y destra foto, k=Z su), positivo dentro. */
    private fun box(j0: Int, j1: Int, k0: Int, k1: Int): FloatArray = FloatArray(res * res * res) { q ->
        val i = q % res; val j = (q / res) % res; val k = q / (res * res)
        if (i in 15..25 && j in j0..j1 && k in k0..k1) 1f else -1f
    }

    /** Foto 256×256: rettangolo alto e stretto (persona in piedi), in un punto qualsiasi dell'immagine. */
    private fun tallPhoto(): FloatArray = FloatArray(256 * 256) { p -> val x = p % 256; val y = p / 256; if (x in 100..139 && y in 30..229) 1f else 0f }

    @Test fun tallBeatsWide() {
        val photo = tallPhoto()
        val tall = SeedScreen.score(photo, 256, 256, box(16, 23, 2, 38), res)   // alta e stretta, scala diversa dalla foto
        val wide = SeedScreen.score(photo, 256, 256, box(2, 38, 16, 23), res)   // sdraiata
        val cube = SeedScreen.score(photo, 256, 256, box(10, 30, 10, 30), res)
        assertTrue("alta $tall, larga $wide", tall > 0.75f && wide < 0.3f)
        assertTrue(tall > cube && cube > wide)
        assertEquals(0, SeedScreen.best(listOf(tall, wide, cube)))
    }

    @Test fun frontMaskOrientation() {
        // pezzo solo in alto a destra della foto (+Y, +Z): nella maschera deve stare in alto (righe basse), a destra
        val g = box(30, 38, 30, 38)
        val m = SeedScreen.frontMask(g, res)
        assertEquals(1f, m[(res - 1 - 34) * res + 34])
        assertEquals(0f, m[(res - 1 - 5) * res + 5])
    }

    @Test fun emptyScoresZero() {
        assertEquals(0f, SeedScreen.score(tallPhoto(), 256, 256, FloatArray(res * res * res) { -1f }, res))
    }

    @Test fun screenStepsBounds() {
        assertEquals(9, SeedScreen.screenSteps(30))
        assertEquals(15, SeedScreen.screenSteps(50))
        assertEquals(3, SeedScreen.screenSteps(10))
        assertEquals(3, SeedScreen.seeds(42L, 3).toSet().size)
    }
}
