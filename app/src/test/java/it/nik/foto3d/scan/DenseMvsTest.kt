package it.nik.foto3d.scan

import it.nik.foto3d.mesh.SurfaceNets
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Fotogrammetria densa senza profondità di ARCore: la stessa sfera con rilievo dei test della rifinitura,
 * fotografata da 32 punti in una «stanza» con trama. La forma deve uscire dalle sole foto.
 */
class DenseMvsTest {
    private val scene = MvsRefineTest()

    @Test
    fun shapeFromPhotosAlone() {
        val n = 100; val size = 0.22f
        val fu = Fusion(n, size / n, floatArrayOf(-size / 2, -size / 2, -size / 2))
        val out = DenseMvs.run(fu, scene.views(room = true), guide = null)
        val m = SurfaceNets.build(fu.finalFieldInPlace(), n)
        // la parte che le camere vedono (sopra l'equatore: la camera più bassa è a -10°); sotto il volume resta
        // pieno per scelta, come nello scanner con la profondità
        val errUp = ArrayList<Float>(); var inner = 0
        for (v in 0 until m.vCount) {
            val x = fu.min[0] + (m.pos[v * 3] + 0.5f) * fu.voxel
            val y = fu.min[1] + (m.pos[v * 3 + 1] + 0.5f) * fu.voxel
            val z = fu.min[2] + (m.pos[v * 3 + 2] + 0.5f) * fu.voxel
            val r = sqrt(x * x + y * y + z * z); val rt = scene.rTrue(x, y, z)
            if (y >= 0f) errUp.add(abs(r - rt))
            if (rt - r > 0.006f) inner++     // superficie scavata dentro l'oggetto
        }
        errUp.sort()
        val med = if (errUp.isEmpty()) 1f else errUp[errUp.size / 2]
        val near = errUp.count { it < 0.004f }.toFloat() / errUp.size.coerceAtLeast(1)
        val innerShare = inner.toFloat() / m.vCount.coerceAtLeast(1)
        val msg = "mappe ${out.maps}/${out.tried}, vertici ${m.vCount}, parte vista: errore mediano %.2f mm, entro 4 mm %.0f%%, scavato dentro %.1f%%"
            .format(med * 1000, near * 100, innerShare * 100)
        println("Fotogrammetria densa: $msg")
        assertTrue(msg, out.mode == DenseMvs.Mode.PHOTOS_ONLY)
        assertTrue(msg, out.maps >= 16)
        assertTrue(msg, errUp.size > 3000)
        assertTrue(msg, med < 0.0015f)
        assertTrue(msg, near > 0.75f)
        assertTrue(msg, innerShare < 0.05f)
    }

    @Test
    fun neighborsHaveUsefulParallax() {
        val v = scene.views()
        val sm = v.map { DenseMvs.shrink(it, 160) }
        val nb = DenseMvs.neighbors(sm, 0, 0f, 0f, 0f)
        assertTrue("vicine: ${nb.size}", nb.size in 2..4)
        assertTrue(0 !in nb)
    }
}
