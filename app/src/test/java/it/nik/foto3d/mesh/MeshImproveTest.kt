package it.nik.foto3d.mesh

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class MeshImproveTest {
    /** Cubo di lato 10 (12 triangoli, normali verso fuori), vertici doppi come in uno STL. */
    private fun cubeStl(dropOne: Boolean = false): Mesh {
        val v = arrayOf(
            floatArrayOf(0f, 0f, 0f), floatArrayOf(10f, 0f, 0f), floatArrayOf(10f, 10f, 0f), floatArrayOf(0f, 10f, 0f),
            floatArrayOf(0f, 0f, 10f), floatArrayOf(10f, 0f, 10f), floatArrayOf(10f, 10f, 10f), floatArrayOf(0f, 10f, 10f),
        )
        val f = mutableListOf(
            intArrayOf(0, 2, 1), intArrayOf(0, 3, 2), intArrayOf(4, 5, 6), intArrayOf(4, 6, 7),
            intArrayOf(0, 1, 5), intArrayOf(0, 5, 4), intArrayOf(2, 3, 7), intArrayOf(2, 7, 6),
            intArrayOf(1, 2, 6), intArrayOf(1, 6, 5), intArrayOf(0, 4, 7), intArrayOf(0, 7, 3),
        )
        if (dropOne) f.removeAt(2)
        val pos = FloatArray(f.size * 9)
        f.forEachIndexed { t, tri -> for (k in 0..2) for (a in 0..2) pos[t * 9 + k * 3 + a] = v[tri[k]][a] }
        return Mesh(pos, IntArray(f.size * 3) { it })
    }

    private fun closed(m: Mesh): Boolean {
        val edges = HashMap<Long, Int>()
        for (t in 0 until m.tCount) for (e in 0..2) {
            val a = m.idx[t * 3 + e]; val b = m.idx[t * 3 + (e + 1) % 3]
            val k = minOf(a, b).toLong() * 10_000_000L + maxOf(a, b)
            edges[k] = (edges[k] ?: 0) + 1
        }
        return edges.values.all { it == 2 }
    }

    @Test fun saldatura() {
        val w = MeshImprove.weld(cubeStl())
        assertEquals(8, w.vCount)
        assertEquals(12, w.tCount)
    }

    @Test fun cubo_rifatto_chiuso_e_fedele() {
        val r = MeshImprove.run(cubeStl(), MeshImprove.Options(res = 64))
        assertTrue(r.watertight)
        assertTrue(closed(r.mesh))
        val ext = r.mesh.extents()
        for (a in 0..2) assertEquals(10f, ext[a], 0.25f)
        assertEquals(1000.0, abs(r.mesh.volume()), 40.0)
    }

    @Test fun cubo_con_un_buco_si_chiude() {
        val r = MeshImprove.run(cubeStl(dropOne = true), MeshImprove.Options(res = 64))
        assertTrue(closed(r.mesh))
        assertEquals(1000.0, abs(r.mesh.volume()), 80.0)
    }

    @Test fun pezzetti_staccati_tolti() {
        val big = cubeStl()
        val small = cubeStl().let { m -> Mesh(FloatArray(m.pos.size) { m.pos[it] * 0.05f + 30f }, m.idx) }
        val both = Mesh(big.pos + small.pos, big.idx + small.idx.map { it + big.vCount }.toIntArray())
        val (k, removed) = MeshImprove.keepIslands(MeshImprove.weld(both), 60f)
        assertEquals(1, removed)
        assertEquals(12, k.tCount)
    }

    @Test fun obj_e_stl_testo() {
        val obj = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n"
        val m = MeshRead.read(obj.toByteArray(), "quadrato.obj")
        assertEquals(2, m.tCount)
        val stl = "solid x\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid x\n"
        val s = MeshRead.read(stl.toByteArray(), "t.stl")
        assertEquals(1, s.tCount)
        assertTrue(abs(s.pos[3] - 1f) < 1e-6f)
    }
}
