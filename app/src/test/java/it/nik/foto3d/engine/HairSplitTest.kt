package it.nik.foto3d.engine

import it.nik.foto3d.scan.MvsRefineTest
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.sqrt

/**
 * Testa sferica vista di fronte (verso +Z): nella foto i capelli coprono la calotta sopra Y = 0,3. Davanti
 * devono essere capelli solo i punti sopra quella linea; dietro, la nuca fino alla riga più bassa dei capelli.
 */
class HairSplitTest {
    private fun setup(maskOn: (Int, Int) -> Boolean): Triple<it.nik.foto3d.mesh.Mesh, HairSplit.Out?, FloatArray> {
        val m = MvsRefineTest().icosphere(4)
        val nv = m.vCount; val r = 0.08f
        val size = 200
        val x = FloatArray(nv); val y = FloatArray(nv); val vis = FloatArray(nv); val back = FloatArray(nv)
        val yy = FloatArray(nv)
        for (v in 0 until nv) {
            val X = m.pos[v * 3] / r; val Y = m.pos[v * 3 + 1] / r; val Z = m.pos[v * 3 + 2] / r
            x[v] = 100f + 80f * X; y[v] = 100f - 80f * Y; yy[v] = Y
            vis[v] = if (Z > 0.05f) 1f else 0f
            // nella sua colonna: davanti il punto più vicino (0), dietro il più lontano (1)
            back[v] = if (Z >= 0f) 0.5f - 0.5f * Z / sqrt(1f - minOf(1f, X * X + Y * Y)).coerceAtLeast(1e-3f) else
                0.5f + 0.5f * (-Z) / sqrt(1f - minOf(1f, X * X + Y * Y)).coerceAtLeast(1e-3f)
        }
        val mask = BooleanArray(size * size) { q -> maskOn(q % size, q / size) }
        return Triple(m, HairSplit.label(m.idx, nv, x, y, vis, back, mask, size, size), yy)
    }

    @Test
    fun capAndNapeBecomeHair() {
        val (m, out, yy) = setup { px, py ->
            val X = (px + 0.5f - 100f) / 80f; val Y = (100f - py - 0.5f) / 80f
            X * X + Y * Y < 1f && Y > 0.3f
        }
        assertNotNull(out); out!!
        var right = 0
        val nt = m.tCount
        for (t in 0 until nt) {
            val cy = (yy[m.idx[t * 3]] + yy[m.idx[t * 3 + 1]] + yy[m.idx[t * 3 + 2]]) / 3f
            val expected = cy > 0.3f
            if (out.tri[t] == expected) right++
        }
        val acc = right.toFloat() / nt
        assertTrue("triangoli giusti ${"%.1f".format(acc * 100)}%", acc > 0.93f)
    }

    @Test
    fun noHairNoPaint() {
        val (_, out, _) = setup { _, _ -> false }
        assertNull(out)
    }
}
