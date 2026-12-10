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
        val err = ArrayList<Float>()
        for (v in 0 until m.vCount) {
            val x = fu.min[0] + (m.pos[v * 3] + 0.5f) * fu.voxel
            val y = fu.min[1] + (m.pos[v * 3 + 1] + 0.5f) * fu.voxel
            val z = fu.min[2] + (m.pos[v * 3 + 2] + 0.5f) * fu.voxel
            err.add(abs(sqrt(x * x + y * y + z * z) - scene.rTrue(x, y, z)))
        }
        err.sort()
        val med = if (err.isEmpty()) 1f else err[err.size / 2]
        val near = err.count { it < 0.004f }.toFloat() / err.size.coerceAtLeast(1)
        val msg = "mappe ${out.maps}/${out.tried}, vertici ${m.vCount}, errore mediano %.2f mm, entro 4 mm %.0f%%".format(med * 1000, near * 100)
        println("Fotogrammetria densa: $msg")
        assertTrue(msg, out.maps >= 16)
        assertTrue(msg, m.vCount > 2000)
        assertTrue(msg, med < 0.002f)
        assertTrue(msg, near > 0.7f)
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
