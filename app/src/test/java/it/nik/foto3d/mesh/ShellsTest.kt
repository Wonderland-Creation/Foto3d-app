package it.nik.foto3d.mesh

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/** Campo a distanza come quello di TripoSG: circa 1,2 per cella vicino alla superficie, saturo a ±12. */
class ShellsTest {
    private val n = 65
    private val r = 1f
    private val cell = 2f * r / (n - 1)

    private fun field(d: (Float, Float, Float) -> Float) = FloatArray(n * n * n) { p ->
        val x = -r + cell * (p % n); val y = -r + cell * ((p / n) % n); val z = -r + cell * (p / (n * n))
        (-d(x, y, z) / cell * 1.2f).coerceIn(-12f, 12f)
    }
    private fun sphere(x: Float, y: Float, z: Float, s: Float) = sqrt(x * x + y * y + z * z) - s
    private fun at(i: Int, j: Int, k: Int) = i + n * (j + n * k)
    private val mid = n / 2

    /** Buccia di mezza cella di spessore attorno alla sfera di raggio 0,6, tagliata da [cut] (positivo = tolto). */
    private fun shell(cut: (Float, Float, Float) -> Float) = { x: Float, y: Float, z: Float ->
        max(abs(sphere(x, y, z, 0.6f)) - 0.25f * cell, cut(x, y, z))
    }

    @Test
    fun aThinClosedShellBecomesSolid() {
        val g = field(shell { _, _, _ -> -9f })
        val rep = Shells.repair(g, n, 0f, r, Up.PZ, null)
        assertTrue("riempite ${rep.filled}", rep.filled > 20_000)
        assertTrue(g[at(mid, mid, mid)] > 0f)
        assertTrue(g[at(1, 1, 1)] < 0f)
        // volume vicino a quello della sfera piena
        val inside = g.count { it > 0f } * cell * cell * cell
        assertEquals(4f / 3 * Math.PI.toFloat() * 0.216f, inside, 0.08f)
    }

    @Test
    fun aBustOpenAtTheNeckIsFilledButACupIsNot() {
        val bust = field(shell { _, _, z -> -0.45f - z })   // manca il fondo
        assertTrue(Shells.repair(bust, n, 0f, r, Up.PZ, null).filled > 15_000)
        assertTrue(bust[at(mid, mid, mid)] > 0f)
        val cup = field(shell { _, _, z -> z - 0.3f })      // manca il sopra
        assertEquals(0, Shells.repair(cup, n, 0f, r, Up.PZ, null).filled)
        // la stessa tazza con «su» rovesciato è un busto
        val turned = field(shell { _, _, z -> z - 0.3f })
        assertTrue(Shells.repair(turned, n, 0f, r, Up.NZ, null).filled > 10_000)
    }

    /** Dove la buccia si attacca a una parte piena (la calotta di una testa) non resta nessuna crepa fra le due. */
    @Test
    fun noCrackWhereTheWallMeetsASolidPart() {
        val wall = shell { _, _, _ -> -9f }
        val g = field { x, y, z -> min(wall(x, y, z), max(sphere(x, y, z, 0.6f - 1.6f * cell), 0.2f + 0.1f * x - z)) }
        // la parete lì vicino ha buchini appena sotto la soglia
        for (q in g.indices) if (g[q] > 0f && g[q] < 0.25f && (q * 7919) % 5 == 0) g[q] = -0.3f
        assertTrue(Shells.repair(g, n, 0f, r, Up.PZ, null).filled > 10_000)
        var holes = 0
        for (q in g.indices) { val x = -r + cell * (q % n); val y = -r + cell * ((q / n) % n); val z = -r + cell * (q / (n * n)); if (sphere(x, y, z, 0.6f) < -1.2f * cell && g[q] <= 0f) holes++ }
        assertEquals(0, holes)
    }

    @Test
    fun aWindowKeepsTheInsideEmpty() {
        val g = field(shell { x, y, z -> min(0.35f - sqrt(y * y + z * z), 9f).let { if (x > 0f) it else -9f } })
        assertEquals(0, Shells.repair(g, n, 0f, r, Up.PZ, null).filled)
    }

    @Test
    fun pinholesInTheWallDoNotLetTheAirIn() {
        val g = field(shell { _, _, _ -> -9f })
        // due buchi larghi una cella nella parete
        for (q in g.indices) { val j = (q / n) % n; val k = q / (n * n); if (j == mid && k == mid && g[q] > -11f) g[q] = -12f }
        assertTrue(Shells.repair(g, n, 0f, r, Up.PZ, null).filled > 20_000)
    }

    @Test
    fun aSolidIsLeftAlone() {
        val g = field { x, y, z -> sphere(x, y, z, 0.6f) }
        val before = g.copyOf()
        val rep = Shells.repair(g, n, 0f, r, Up.PZ, null)
        assertEquals(0, rep.filled); assertNull(rep.solid)
        for (q in g.indices) assertEquals(before[q], g[q], 1e-5f)
    }

    @Test
    fun aWallBetweenTwoNodesIsFoundByAskingTheEngine() {
        // lamina a metà fra due strati di nodi, spessa un terzo di cella: nessun nodo la vede
        val z0 = -r + cell * (mid + 0.5f)
        val d = { x: Float, y: Float, z: Float -> max(abs(z - z0) - cell / 6f, max(abs(x), abs(y)) - 0.5f) }
        val g = field(d)
        assertEquals(0, g.count { it > 0f })
        val (found, asked) = Shells.rescue(g, n, r, 1.2f) { p -> FloatArray(p.size / 3) { -d(p[it * 3], p[it * 3 + 1], p[it * 3 + 2]) / cell * 1.2f } }
        assertTrue("ritrovati $found su $asked", found > 700)
    }

    /** Una lamiera curva aperta (mezzo tubo) di mezza cella: prima ne andava persa una parte, ora resta intera e spessa due celle. */
    @Test
    fun anOpenThinSheetIsThickenedInsteadOfLost() {
        val d = { x: Float, y: Float, z: Float ->
            max(abs(sqrt(x * x + z * z) - 0.55f) - 0.25f * cell, max(abs(y) - 0.6f, -0.1f - z)) }
        val dens = { p: FloatArray -> FloatArray(p.size / 3) { (-d(p[it * 3], p[it * 3 + 1], p[it * 3 + 2]) / cell * 1.2f).coerceIn(-12f, 12f) } }
        val g = field(d)
        val params = PrintParams(null, "max", false, 0f, Up.PZ)
        val old = runCatching { Printable.build(g.copyOf(), n, 0f, r, params, null, { _, _ -> }, densityFn = dens).mesh.tCount }.getOrDefault(0)
        val rep = Shells.repair(g, n, 0f, r, Up.PZ, dens)
        assertEquals(0, rep.filled)
        val add = Shells.added(rep.sheet!!, n, r)
        val res = Printable.build(g, n, 0f, r, params, null, { _, _ -> }, densityFn = { p -> val v = dens(p); val a = add(p); FloatArray(v.size) { v[it] + a[it] } })
        assertTrue("prima $old, ora ${res.mesh.tCount}", res.mesh.tCount > old * 3 / 2 && res.mesh.tCount > 5000)
        // spessore: volume / area di una faccia
        val area = Math.PI.toFloat() * 0.55f * 1.2f + 2 * 0.1f * 1.2f
        val vol = Mesh(res.world, res.mesh.idx).volume().toFloat()
        assertEquals(2.1f * cell, abs(vol) / area, 0.6f * cell)
    }

    @Test
    fun aSolidWithASharpEdgeIsNotThickened() {
        val g = field { x, y, z -> max(max(abs(x), abs(y)), abs(z)) - 0.5f }
        assertNull(Shells.repair(g, n, 0f, r, Up.PZ, null).sheet)
    }

    @Test
    fun theFinishedSurfaceStaysOnTheOuterWall() {
        val d = shell { _, _, z -> -0.45f - z }
        val g = field(d)
        val rep = Shells.repair(g, n, 0f, r, Up.PZ, null)
        val res = Printable.build(g, n, 0f, r, PrintParams(null, "max", false, 0f, Up.PZ), colorFn = null, progress = { _, _ -> },
            densityFn = { p -> FloatArray(p.size / 3) { (-d(p[it * 3], p[it * 3 + 1], p[it * 3 + 2]) / cell * 1.2f).coerceIn(-12f, 12f) } },
            solidFn = rep.solid?.let { Shells.inSolid(it, n, r) })
        var far = 0; var cnt = 0
        for (v in 0 until res.world.size / 3) {
            val z = res.world[v * 3 + 2]; if (z < -0.35f) continue
            cnt++
            if (abs(sphere(res.world[v * 3], res.world[v * 3 + 1], z, 0.6f)) > 0.75f * cell) far++
        }
        assertTrue("$far punti su $cnt lontani dalla parete", far < cnt / 100)
    }
}
