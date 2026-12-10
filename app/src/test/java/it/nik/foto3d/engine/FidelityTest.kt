package it.nik.foto3d.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class FidelityTest {
    @Test
    fun weightsAndMissingParts() {
        assertEquals(100, Fidelity.of(1f, listOf(1f), 1f).score)
        // senza altre foto né profondità vale la sola sagoma principale
        assertEquals(80, Fidelity.of(0.8f, emptyList(), null).score)
        // 0,5·0,9 + 0,3·0,6 + 0,2·0,9 = 0,81
        assertEquals(81, Fidelity.of(0.9f, listOf(0.5f, 0.7f), null).score)
        assertEquals(0, Fidelity.of(-1f, listOf(-2f), -1f).score)
    }

    @Test
    fun aModelGoodOnlyFromTheFrontLosesPoints() {
        val front = Fidelity.of(0.92f, listOf(0.55f, 0.6f), 0.9f).score
        val allRound = Fidelity.of(0.88f, listOf(0.85f, 0.84f), 0.9f).score
        assertTrue("$front < $allRound", front < allRound)
    }

    @Test
    fun bestNeedsTwoScoresAndARealDifference() {
        assertNull(Fidelity.best(listOf(80)))
        assertNull(Fidelity.best(listOf(80, null)))
        assertNull(Fidelity.best(listOf(80, 81)))
        assertEquals(2, Fidelity.best(listOf(70, null, 85, 79)))
    }
}
