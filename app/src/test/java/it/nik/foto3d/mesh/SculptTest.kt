package it.nik.foto3d.mesh

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/** Scalpello: spigoli vivi dove ci sono, niente spigoli inventati, dettaglio dalle ombre nel verso giusto. */
class SculptTest {
    private fun closed(m: Mesh) {
        val edges = HashMap<Long, Int>()
        for (t in 0 until m.idx.size / 3) for (e in 0 until 3) {
            val a = m.idx[t * 3 + e]; val b = m.idx[t * 3 + (e + 1) % 3]
            val key = a.toLong() shl 32 or b.toLong()
            edges[key] = (edges[key] ?: 0) + 1
        }
        for ((key, count) in edges) {
            assertEquals(1, count)
            val a = (key ushr 32).toInt(); val b = (key and 0xffffffffL).toInt()
            assertEquals(1, edges[b.toLong() shl 32 or a.toLong()] ?: 0)
        }
    }

    @Test
    fun cubeCornersBecomeSharp() {
        val n = 41; val h = 0.5f; val cell = 2f / (n - 1)
        fun f(x: Float, y: Float, z: Float) = h - max(abs(x), max(abs(y), abs(z)))
        val grid = FloatArray(n * n * n) { q -> f(-1 + (q % n) * cell, -1 + ((q / n) % n) * cell, -1 + (q / (n * n)) * cell) }
        val dens: (FloatArray) -> FloatArray = { p -> FloatArray(p.size / 3) { f(p[it * 3], p[it * 3 + 1], p[it * 3 + 2]) } }
        val m = SurfaceNets.build(grid, n)
        val fixed = BooleanArray(m.vCount)
        Printable.taubin(m, 2, fixed, 2)
        val toW: (Float) -> Float = { -1f + cell * it }
        fun meanDist(): Double { var s = 0.0; for (v in 0 until m.vCount) s += abs(f(toW(m.pos[v * 3]), toW(m.pos[v * 3 + 1]), toW(m.pos[v * 3 + 2]))); return s / m.vCount / cell }
        val before = meanDist()
        val gm = FloatArray(m.vCount)
        val nor = Sculpt.fieldNormals(m, toW, cell, dens, gm)
        val feat = Sculpt.sharpen(m, nor, Sculpt.adjacency(m), fixed, check = dens, toWorld = toW, cell = cell, gradMag = gm)
        val after = meanDist()
        closed(m)
        assertTrue("spigoli trovati: $feat", feat > 50)
        assertTrue("distanza media dalla superficie: prima $before, dopo $after celle", after < before * 0.5)
    }

    @Test
    fun sphereStaysRound() {
        val n = 41; val cell = 2f / (n - 1)
        val sph: (Float, Float, Float) -> Float = { x, y, z -> 0.6f - sqrt(x * x + y * y + z * z) }
        val g = FloatArray(n * n * n) { q -> sph(-1 + (q % n) * cell, -1 + ((q / n) % n) * cell, -1 + (q / (n * n)) * cell) }
        val d: (FloatArray) -> FloatArray = { p -> FloatArray(p.size / 3) { sph(p[it * 3], p[it * 3 + 1], p[it * 3 + 2]) } }
        val r = Printable.build(g, n, 0f, 1f, PrintParams(100f, "max", false, 0f, Up.PZ), null, { _, _ -> }, d, sculpt = true)
        closed(r.mesh)
        for (v in 0 until r.mesh.vCount) {
            val x = r.mesh.pos[v * 3]; val y = r.mesh.pos[v * 3 + 1]; val z = r.mesh.pos[v * 3 + 2] - 50f
            val rr = sqrt(x * x + y * y + z * z)
            assertTrue("raggio $rr invece di 50", abs(rr - 50f) < 0.6f)
        }
    }

    @Test
    fun shadingRecoversBumpsInTheRightDirection() {
        val n = 81; val R = 30f; val c = 40f; val a = 0.8f
        fun bump(x: Float, y: Float, z: Float): Float { val r = sqrt(x * x + y * y + z * z); return a * sin(6 * acos(z / r)) * sin(6 * atan2(y, x)) }
        val grid = FloatArray(n * n * n) { q -> val i = q % n; val j = (q / n) % n; val k = q / (n * n); R - sqrt((i - c) * (i - c) + (j - c) * (j - c) + (k - c) * (k - c)) }
        val m = SurfaceNets.build(grid, n)
        Printable.taubin(m, 3, BooleanArray(m.vCount), 2)
        for (v in 0 until m.vCount) {
            val x = m.pos[v * 3] - c; val y = m.pos[v * 3 + 1] - c; val z = m.pos[v * 3 + 2] - c; val r = sqrt(x * x + y * y + z * z)
            for (q in 0..2) m.pos[v * 3 + q] = c + (m.pos[v * 3 + q] - c) * R / r
        }
        val nor = m.normals()
        val lum = FloatArray(m.vCount); val vis = FloatArray(m.vCount)
        val l0 = floatArrayOf(0.6f, 0.3f, 0.5f); val ll = sqrt(l0[0] * l0[0] + l0[1] * l0[1] + l0[2] * l0[2])
        val e = 1e-3f
        for (v in 0 until m.vCount) {
            val x = m.pos[v * 3] - c; val y = m.pos[v * 3 + 1] - c; val z = m.pos[v * 3 + 2] - c
            fun F(px: Float, py: Float, pz: Float) = (R + bump(px, py, pz)) - sqrt(px * px + py * py + pz * pz)
            var gx = F(x + e, y, z) - F(x - e, y, z); var gy = F(x, y + e, z) - F(x, y - e, z); var gz = F(x, y, z + e) - F(x, y, z - e)
            val gl = sqrt(gx * gx + gy * gy + gz * gz); gx /= -gl; gy /= -gl; gz /= -gl
            lum[v] = (0.45f + 0.4f * (l0[0] * gx + l0[1] * gy + l0[2] * gz) / ll).coerceIn(0f, 1f)
            vis[v] = if (x > 0.2f * R) 1f else 0f
        }
        val rep = Sculpt.shadeDetail(m, nor, Sculpt.adjacency(m), BooleanArray(m.vCount), lum, vis, 0.9f)
        assertTrue(rep.note, rep.used)
        var sxy = 0.0; var sxx = 0.0; var syy = 0.0
        for (v in 0 until m.vCount) if (vis[v] > 0) {
            val x = m.pos[v * 3] - c; val y = m.pos[v * 3 + 1] - c; val z = m.pos[v * 3 + 2] - c
            val dd = (sqrt(x * x + y * y + z * z) - R).toDouble(); val b = bump(x, y, z).toDouble()
            sxy += dd * b; sxx += dd * dd; syy += b * b
        }
        val corr = sxy / sqrt(sxx * syy)
        assertTrue("correlazione col rilievo vero $corr", corr > 0.45)
        closed(m)
    }
}
