package it.nik.foto3d.mesh

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CloudMeshTest {
    /** Scatola chiusa in coordinate glTF: larga 2 (X), alta 4 (Y), profonda 1 (Z), vertici NON condivisi tra facce. */
    private fun gltfBox(): Mesh {
        val c = arrayOf(
            floatArrayOf(-1f, 0f, -0.5f), floatArrayOf(1f, 0f, -0.5f), floatArrayOf(1f, 4f, -0.5f), floatArrayOf(-1f, 4f, -0.5f),
            floatArrayOf(-1f, 0f, 0.5f), floatArrayOf(1f, 0f, 0.5f), floatArrayOf(1f, 4f, 0.5f), floatArrayOf(-1f, 4f, 0.5f),
        )
        val quads = listOf(intArrayOf(0, 3, 2, 1), intArrayOf(4, 5, 6, 7), intArrayOf(0, 1, 5, 4),
            intArrayOf(2, 3, 7, 6), intArrayOf(1, 2, 6, 5), intArrayOf(0, 4, 7, 3))
        val pos = ArrayList<Float>(); val idx = ArrayList<Int>()
        for (q in quads) {
            val b = pos.size / 3
            q.forEach { pos.addAll(c[it].toList()) }  // come le cuciture della texture: vertici doppi
            idx.addAll(listOf(b, b + 1, b + 2, b, b + 2, b + 3))
        }
        return Mesh(pos.toFloatArray(), idx.toIntArray())
    }

    @Test fun gltfYupBecomesZupAndScalesToHeight() {
        val m = CloudMesh.prepare(gltfBox(), Up.PZ, 120f, "altezza", flatBase = false, cutMm = 0f)
        val e = m.extents()
        assertEquals(120f, e[2], 1e-3f)          // l'altezza glTF (Y) è diventata Z, alla quota chiesta
        assertEquals(60f, e[0], 1e-3f)           // larghezza in proporzione
        assertEquals(30f, e[1], 1e-3f)           // profondità glTF (Z) è diventata Y
        val (mn, mx) = m.bounds()
        assertEquals(0f, mn[2], 1e-4f)            // appoggiata sul piatto
        assertEquals(0f, (mn[0] + mx[0]) / 2, 1e-4f); assertEquals(0f, (mn[1] + mx[1]) / 2, 1e-4f)
    }

    @Test fun withoutDimLongestSideIsDefault() {
        val e = CloudMesh.prepare(gltfBox(), Up.PZ, null, "altezza", false, 0f).extents()
        assertEquals(CloudMesh.DEFAULT_MM, maxOf(e[0], e[1], e[2]), 1e-3f)
    }

    @Test fun flatBaseCutsAndStaysOnPlate() {
        val m = CloudMesh.prepare(gltfBox(), Up.PZ, 100f, "altezza", flatBase = true, cutMm = 2f)
        assertEquals(98f, m.extents()[2], 1e-3f)
        assertEquals(0f, m.bounds().first[2], 1e-4f)
        assertTrue(CloudMesh.isClosed(m))
    }

    @Test fun closedDetectsWeldedSeamsAndHoles() {
        val box = gltfBox()
        assertTrue(CloudMesh.isClosed(box))
        val open = Mesh(box.pos, box.idx.copyOf(box.idx.size - 6))  // tolta una faccia
        assertFalse(CloudMesh.isClosed(open))
    }
}
