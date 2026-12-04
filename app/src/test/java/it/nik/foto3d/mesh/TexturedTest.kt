package it.nik.foto3d.mesh

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class TexturedTest {
    /** Cubo di lato 10, chiuso, colori grigi sui vertici. */
    private fun cube(): Mesh {
        val p = floatArrayOf(0f, 0f, 0f, 10f, 0f, 0f, 10f, 10f, 0f, 0f, 10f, 0f, 0f, 0f, 10f, 10f, 0f, 10f, 10f, 10f, 10f, 0f, 10f, 10f)
        val i = intArrayOf(0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3)
        return Mesh(p, i, FloatArray(p.size) { 0.5f })
    }

    @Test fun senza_foto_come_prima() {
        val m = cube()
        val a = Textured.bake(m, m, 256)
        val grey = (0xFF shl 24) or (128 shl 16) or (128 shl 8) or 128
        assertTrue(a.argb.any { it == grey })
    }

    @Test fun pixel_dalla_funzione_con_punti_sulla_superficie() {
        val m = cube()
        var calls = 0; var pts = 0; var outside = 0
        val a = Textured.bake(m, m, 256, texelColor = { p, base ->
            calls++; pts += p.size / 3
            for (k in p.indices) if (p[k] < -1e-3f || p[k] > 10.001f) outside++
            // il colore di base arriva com'è (grigio dai vertici)
            for (k in base.indices) assertEquals(0.5f, base[k], 1e-4f)
            FloatArray(p.size) { if (it % 3 == 0) 1f else 0f }   // rosso
        })
        assertTrue(calls >= 1)
        assertTrue(pts > 1000)
        assertEquals(0, outside)
        val red = (0xFF shl 24) or (255 shl 16)
        val filled = a.argb.count { it != 0 }
        assertEquals(filled, a.argb.count { it == red })
    }

    @Test fun se_la_funzione_fallisce_resta_il_colore_di_base() {
        val m = cube()
        val a = Textured.bake(m, m, 128, texelColor = { _, _ -> throw IllegalStateException("prova") })
        val grey = (0xFF shl 24) or (128 shl 16) or (128 shl 8) or 128
        val filled = a.argb.count { it != 0 }
        assertTrue(filled > 0)
        assertEquals(filled, a.argb.count { it == grey })
    }
}
