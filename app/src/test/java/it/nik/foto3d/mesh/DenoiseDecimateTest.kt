package it.nik.foto3d.mesh

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.random.Random

class DenoiseDecimateTest {
    /** Sfera geodetica di raggio [r] (icosaedro suddiviso), chiusa e orientata verso fuori. */
    private fun sphere(level: Int, r: Float = 10f): Mesh {
        val t = (1f + sqrt(5f)) / 2f
        val pts = arrayListOf(
            floatArrayOf(-1f, t, 0f), floatArrayOf(1f, t, 0f), floatArrayOf(-1f, -t, 0f), floatArrayOf(1f, -t, 0f),
            floatArrayOf(0f, -1f, t), floatArrayOf(0f, 1f, t), floatArrayOf(0f, -1f, -t), floatArrayOf(0f, 1f, -t),
            floatArrayOf(t, 0f, -1f), floatArrayOf(t, 0f, 1f), floatArrayOf(-t, 0f, -1f), floatArrayOf(-t, 0f, 1f),
        )
        var faces = listOf(
            intArrayOf(0, 11, 5), intArrayOf(0, 5, 1), intArrayOf(0, 1, 7), intArrayOf(0, 7, 10), intArrayOf(0, 10, 11),
            intArrayOf(1, 5, 9), intArrayOf(5, 11, 4), intArrayOf(11, 10, 2), intArrayOf(10, 7, 6), intArrayOf(7, 1, 8),
            intArrayOf(3, 9, 4), intArrayOf(3, 4, 2), intArrayOf(3, 2, 6), intArrayOf(3, 6, 8), intArrayOf(3, 8, 9),
            intArrayOf(4, 9, 5), intArrayOf(2, 4, 11), intArrayOf(6, 2, 10), intArrayOf(8, 6, 7), intArrayOf(9, 8, 1),
        )
        repeat(level) {
            val mid = HashMap<Long, Int>()
            fun m(a: Int, b: Int): Int {
                val k = minOf(a, b).toLong() * 1_000_000 + maxOf(a, b)
                return mid.getOrPut(k) { pts.add(FloatArray(3) { (pts[a][it] + pts[b][it]) / 2f }); pts.size - 1 }
            }
            faces = faces.flatMap { f ->
                val ab = m(f[0], f[1]); val bc = m(f[1], f[2]); val ca = m(f[2], f[0])
                listOf(intArrayOf(f[0], ab, ca), intArrayOf(f[1], bc, ab), intArrayOf(f[2], ca, bc), intArrayOf(ab, bc, ca))
            }
        }
        val pos = FloatArray(pts.size * 3)
        pts.forEachIndexed { i, p -> val l = sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]); for (a in 0..2) pos[i * 3 + a] = p[a] / l * r }
        return Mesh(pos, faces.flatMap { it.toList() }.toIntArray())
    }

    /** Cubo di lato 10 con ogni faccia divisa in n×n quadrati (vertici condivisi), chiuso e orientato verso fuori. */
    private fun gridCube(n: Int): Mesh {
        val key = HashMap<Triple<Int, Int, Int>, Int>()
        val pos = ArrayList<Float>(); val idx = ArrayList<Int>()
        fun v(i: Int, j: Int, k: Int): Int = key.getOrPut(Triple(i, j, k)) {
            pos.add(i * 10f / n); pos.add(j * 10f / n); pos.add(k * 10f / n); pos.size / 3 - 1
        }
        // per ogni asse, le due facce; (u, w) sono gli altri due assi in ordine destrorso
        for (ax in 0..2) for (side in 0..1) {
            val u = (ax + 1) % 3; val w = (ax + 2) % 3
            for (a in 0 until n) for (b in 0 until n) {
                fun at(du: Int, dw: Int): Int {
                    val c = IntArray(3); c[ax] = side * n; c[u] = a + du; c[w] = b + dw
                    return v(c[0], c[1], c[2])
                }
                val p00 = at(0, 0); val p10 = at(1, 0); val p11 = at(1, 1); val p01 = at(0, 1)
                if (side == 1) { idx += listOf(p00, p10, p11, p00, p11, p01) } else { idx += listOf(p00, p11, p10, p00, p01, p11) }
            }
        }
        return Mesh(pos.toFloatArray(), idx.toIntArray())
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

    private fun signedVolume(m: Mesh): Double {
        var v = 0.0
        for (t in 0 until m.tCount) {
            val a = m.idx[t * 3] * 3; val b = m.idx[t * 3 + 1] * 3; val c = m.idx[t * 3 + 2] * 3
            val p = m.pos
            v += p[a] * (p[b + 1] * p[c + 2] - p[b + 2] * p[c + 1]) - p[a + 1] * (p[b] * p[c + 2] - p[b + 2] * p[c]) +
                p[a + 2] * (p[b] * p[c + 1] - p[b + 1] * p[c])
        }
        return v / 6.0
    }

    private fun radiusSpread(m: Mesh, r: Float): Double {
        var s = 0.0
        for (i in 0 until m.vCount) {
            val l = sqrt(m.pos[i * 3] * m.pos[i * 3] + m.pos[i * 3 + 1] * m.pos[i * 3 + 1] + m.pos[i * 3 + 2] * m.pos[i * 3 + 2])
            s += (l - r).toDouble().let { it * it }
        }
        return sqrt(s / m.vCount)
    }

    @Test fun pulizia_toglie_il_rumore_della_sfera() {
        val m = sphere(4)
        val rnd = Random(7)
        val n = m.normals()
        for (i in 0 until m.vCount) { val d = (rnd.nextFloat() - 0.5f) * 0.4f; for (a in 0..2) m.pos[i * 3 + a] += n[i * 3 + a] * d }
        val before = radiusSpread(m, 10f)
        Denoise.run(m)
        val after = radiusSpread(m, 10f)
        assertTrue("rumore prima $before dopo $after", after < before * 0.5)
        assertTrue(closed(m))
    }

    @Test fun pulizia_tiene_spigoli_e_misure_del_cubo() {
        val m = gridCube(10)
        val rnd = Random(3)
        // rumore solo nei vertici interni alle facce, lungo la normale della faccia
        for (i in 0 until m.vCount) {
            val c = FloatArray(3) { m.pos[i * 3 + it] }
            val onFace = (0..2).filter { abs(c[it]) < 1e-4f || abs(c[it] - 10f) < 1e-4f }
            if (onFace.size == 1) m.pos[i * 3 + onFace[0]] += (rnd.nextFloat() - 0.5f) * 0.3f
        }
        Denoise.run(m)
        // gli angoli restano angoli e le facce tornano piatte
        val ext = m.extents()
        for (a in 0..2) assertEquals(10f, ext[a], 0.15f)
        var worst = 0f
        for (i in 0 until m.vCount) {
            val c = FloatArray(3) { m.pos[i * 3 + it] }
            val d = (0..2).minOf { minOf(abs(c[it]), abs(c[it] - 10f)) }
            worst = maxOf(worst, d)
        }
        assertTrue("distanza massima dalla faccia $worst", worst < 0.1f)
    }

    @Test fun semplificazione_sfera_resta_chiusa_e_fedele() {
        val m = sphere(4)   // 5120 triangoli
        val v0 = signedVolume(m)
        val r = Decimate.run(m, 1000)
        assertTrue("triangoli ${r.mesh.tCount}", r.mesh.tCount in 900..1000)
        assertTrue(closed(r.mesh))
        val v1 = signedVolume(r.mesh)
        assertTrue("volume $v0 → $v1", v1 > 0 && abs(v1 - v0) / v0 < 0.03)
        assertTrue(radiusSpread(r.mesh, 10f) < 0.1)
    }

    @Test fun semplificazione_cubo_toglie_le_facce_piatte() {
        val m = gridCube(8)   // 768 triangoli, tutti su 6 facce piatte
        val r = Decimate.run(m, 12)
        assertTrue(closed(r.mesh))
        assertTrue("triangoli ${r.mesh.tCount}", r.mesh.tCount <= 40)
        assertEquals(1000.0, signedVolume(r.mesh), 1.0)
        val ext = r.mesh.extents()
        for (a in 0..2) assertEquals(10f, ext[a], 1e-3f)
    }

    @Test fun semplificazione_non_serve_se_gia_leggera() {
        val m = sphere(1)
        val r = Decimate.run(m, 10_000)
        assertEquals(m.tCount, r.mesh.tCount)
        assertEquals(0, r.collapses)
    }

    @Test fun miglioratore_con_pulizia_e_triangoli() {
        val r = MeshImprove.run(sphere(3), MeshImprove.Options(res = 64, denoise = 1, targetTris = 2000))
        assertTrue(closed(r.mesh))
        assertTrue(r.mesh.tCount <= 2000)
        assertTrue(radiusSpread(r.mesh, 10f) < 0.25)
    }
}
