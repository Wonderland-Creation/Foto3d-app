package it.nik.foto3d.engine

import org.junit.Assert.assertTrue
import org.junit.Test

class ThresholdsTest {
    @Test
    fun bandsAreOrdered() {
        assertTrue(Thresholds.DEPTH_MIN_AGREEMENT < Thresholds.DEPTH_FULL_TRUST)
        assertTrue(Thresholds.HEAD_MIN_INSIDE < Thresholds.HEAD_GOOD_INSIDE)
        assertTrue(Thresholds.HEAD_GOOD_INSIDE < Thresholds.HEAD_FULL_INSIDE)
        listOf(Thresholds.DEPTH_MIN_AGREEMENT, Thresholds.DEPTH_FULL_TRUST, Thresholds.HEAD_MIN_INSIDE, Thresholds.HEAD_FULL_INSIDE,
            Thresholds.HAND_MIN_INSIDE, Thresholds.EXTRA_VIEW_MIN_IOU, Thresholds.HEAD_FIT_MAX_ERROR).forEach { assertTrue(it in 0f..1f) }
    }

    @Test
    fun headBandsDiffer() {
        val labels = listOf(0.65f, 0.8f, 0.9f).map(Thresholds::headBand).toSet()
        assertTrue(labels.size == 3)
    }

    /** Il LEGGIMI cita le soglie per nome: ogni nome citato deve esistere (si legge il file dal progetto). */
    @Test
    fun leggimiNamesExist() {
        val f = generateSequence(java.io.File("").absoluteFile) { it.parentFile }.map { java.io.File(it, "LEGGIMI.md") }.firstOrNull { it.exists() } ?: return
        val names = Thresholds::class.java.declaredFields.map { it.name }.toSet()
        Regex("Thresholds\\.([A-Z_]+)").findAll(f.readText()).forEach { m ->
            assertTrue("il LEGGIMI cita ${m.value}, che non esiste", m.groupValues[1] in names)
        }
    }
}
