package it.nik.foto3d.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class FidelityTest {
    @Test
    fun weightsAndMissingParts() {
        assertEquals(100, Fidelity.of(1f, listOf(1f), 1f, 1f).score)
        // senza altre foto né normali vale la sola sagoma principale
        assertEquals(80, Fidelity.of(0.8f, emptyList()).score)
        // 0,35·0,9 + 0,15·0,6 + 0,3·0,8 + 0,2·0,5 = 0,745
        assertEquals(75, Fidelity.of(0.9f, listOf(0.5f, 0.7f), 0.95f, 0.3f).score)
        assertEquals(0, Fidelity.of(-1f, listOf(-2f), 0.2f, -1f).score)
    }

    @Test
    fun aModelGoodOnlyFromTheFrontLosesPoints() {
        assertTrue(Fidelity.of(0.92f, listOf(0.55f, 0.6f), 0.95f, 0.3f).score < Fidelity.of(0.9f, listOf(0.85f, 0.84f), 0.95f, 0.3f).score)
    }

    /** Numeri veri del banco (Max Planck): la forma a pezzi e quella rifinita male devono perdere contro quella buona. */
    @Test
    fun theBrokenShapesOfTheBenchLose() {
        val good = Fidelity.of(0.885f, emptyList(), 0.973f, 0.120f).score
        val shattered = Fidelity.of(0.581f, emptyList(), 0.834f, 0.003f).score
        val overRefined = Fidelity.of(0.920f, emptyList(), 0.960f, 0.001f).score
        assertTrue("$good $shattered $overRefined", good > shattered + 20 && good > overRefined)
    }

    @Test
    fun bestNeedsTwoScoresAndARealDifference() {
        assertNull(Fidelity.best(listOf(80)))
        assertNull(Fidelity.best(listOf(80, null)))
        assertNull(Fidelity.best(listOf(80, 81)))
        assertEquals(2, Fidelity.best(listOf(70, null, 85, 79)))
    }
}
