package it.nik.foto3d.engine

import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class RemoteCheckTest {
    @Test fun slabFromHunyuanIsRejected() {
        val v = RemoteCheck.verdict("PC", listOf(95.6f, 10.6f, 100f), listOf("Base piana non riuscita (ModuleNotFoundError): modello intero"))
        assertNotNull(v)
        assertTrue(v!!.startsWith(RemoteCheck.PREFIX))
        assertTrue(v.contains("PC"))
        assertTrue(!v.contains("Mac"))
    }

    @Test fun missingModuleNameIsReported() {
        val v = RemoteCheck.verdict("PC", listOf(80f, 4f, 80f), listOf("ModuleNotFoundError: No module named 'timm'"))!!
        assertTrue(v.contains("«timm»"))
    }

    @Test fun realFigureIsKept() {
        assertNull(RemoteCheck.verdict("PC", listOf(42f, 30f, 100f), emptyList()))
    }

    @Test fun missingDimsIsRejected() {
        assertNotNull(RemoteCheck.verdict("Mac", emptyList(), emptyList()))
    }

    @Test fun degenerateCrossOfPlanesIsRejected() {
        val v = RemoteCheck.verdict("PC", listOf(99.4f, 100f, 99f),
            listOf("Nessuna quota: lato più lungo portato a 100 mm", "Modello degenere: occupa solo il 1.2% del suo ingombro (piani o lastre, non una figura)"))
        assertNotNull(v)
        assertTrue(v!!.contains("1.2%"))
    }

    @Test fun fragmentedModelIsRejected() {
        val v = RemoteCheck.verdict("Mac", listOf(60f, 45f, 100f),
            listOf("Modello a pezzi: 9 parti staccate, la più grande ha solo il 31% della forma (il motore non ha riconosciuto la figura)"))
        assertNotNull(v)
        assertTrue(v!!.contains("9 parti"))
        assertTrue(v.startsWith(RemoteCheck.PREFIX))
    }
}
