package it.nik.foto3d.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Rilievo dei volti: l'app deve fare lo stesso calcolo misurato sul banco (tools/bench/volti.py, relief_grid).
 * Sfera di raggio 0,6 sulla griglia dell'app, punti veri di un viso (Lee Perry-Smith, dalla foto del banco):
 * i valori attesi li ha scritti la versione Python.
 */
class FaceReliefTest {
    private fun res(name: String) = File(javaClass.classLoader!!.getResource(name)!!.toURI()).readText()

    @Test
    fun sameAsTheBench() {
        val rows = res("rilievo_atteso.txt").trim().lines()
        val h = rows[0].split(' ')
        val n = h[0].toInt(); val b = h[1].toFloat(); val R = h[2].toFloat()
        val st = 2f * b / (n - 1)
        val grid = FloatArray(n * n * n) { q ->
            val i = q % n; val j = (q / n) % n; val k = q / (n * n)
            val x = -b + i * st; val y = -b + j * st; val z = -b + k * st
            R - sqrt(x * x + y * y + z * z)
        }
        val lm = res("viso_lee.txt").trim().split(',').map { it.toFloat() }.toFloatArray()
        val tri = FaceRelief.parseTriangles(File("src/main/assets/viso_triangoli.txt").readText())
        val plan = FaceRelief.plan(grid, n, b, listOf(lm), h[3].toFloat(), h[4].toFloat(), h[5].toFloat(), h[6].toFloat(), tri)
        assertNotNull(plan)
        val out = FaceRelief.applyGrid(grid, n, plan!!)
        var worst = 0f
        for (row in rows.drop(1)) {
            val r = row.split(' ')
            val v = out[r[0].toInt() + n * (r[1].toInt() + n * r[2].toInt())]
            worst = maxOf(worst, abs(v - r[3].toFloat()))
        }
        // stesso calcolo, salvo arrotondamenti (float contro double)
        assertTrue("scarto massimo dal banco: $worst", worst < 2e-3f)
    }

    @Test
    fun leavesTheBackAlone() {
        val n = 65; val b = 1.005f; val st = 2f * b / (n - 1)
        val grid = FloatArray(n * n * n) { q ->
            val i = q % n; val j = (q / n) % n; val k = q / (n * n)
            val x = -b + i * st; val y = -b + j * st; val z = -b + k * st
            0.6f - sqrt(x * x + y * y + z * z)
        }
        val lm = res("viso_lee.txt").trim().split(',').map { it.toFloat() }.toFloatArray()
        val tri = FaceRelief.parseTriangles(File("src/main/assets/viso_triangoli.txt").readText())
        val plan = FaceRelief.plan(grid, n, b, listOf(lm), 562f, 520f, 962f, 920f, tri)!!
        val out = FaceRelief.applyGrid(grid, n, plan)
        // metà posteriore (X < 0, lontano da chi scatta): invariata
        for (k in 0 until n) for (j in 0 until n) for (i in 0 until n / 2 - 2) {
            val c = i + n * (j + n * k)
            assertEquals(grid[c], out[c], 1e-6f)
        }
    }
}
