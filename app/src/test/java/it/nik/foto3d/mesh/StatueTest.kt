package it.nik.foto3d.mesh

import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.random.Random

/** «Statua»: toglie la buccia e rinforza le forme, senza far dimagrire o gonfiare la figura. */
class StatueTest {
    /** Sfera da un ottaedro suddiviso (chiusa, vertici condivisi), raggio 30. */
    private fun sphere(levels: Int): Pair<FloatArray, IntArray> {
        val pts = ArrayList<FloatArray>()
        fun add(x: Float, y: Float, z: Float): Int { val l = sqrt(x * x + y * y + z * z); pts.add(floatArrayOf(x / l, y / l, z / l)); return pts.size - 1 }
        for (p in listOf(floatArrayOf(1f, 0f, 0f), floatArrayOf(-1f, 0f, 0f), floatArrayOf(0f, 1f, 0f),
            floatArrayOf(0f, -1f, 0f), floatArrayOf(0f, 0f, 1f), floatArrayOf(0f, 0f, -1f))) add(p[0], p[1], p[2])
        var tris = mutableListOf(
            intArrayOf(0, 2, 4), intArrayOf(2, 1, 4), intArrayOf(1, 3, 4), intArrayOf(3, 0, 4),
            intArrayOf(2, 0, 5), intArrayOf(1, 2, 5), intArrayOf(3, 1, 5), intArrayOf(0, 3, 5),
        )
        repeat(levels) {
            val mid = HashMap<Long, Int>()
            fun m(a: Int, b: Int): Int {
                val k = minOf(a, b).toLong() * 1_000_000 + maxOf(a, b)
                return mid.getOrPut(k) { val p = pts[a]; val q = pts[b]; add(p[0] + q[0], p[1] + q[1], p[2] + q[2]) }
            }
            val nt = ArrayList<IntArray>(tris.size * 4)
            for (t in tris) {
                val ab = m(t[0], t[1]); val bc = m(t[1], t[2]); val ca = m(t[2], t[0])
                nt.add(intArrayOf(t[0], ab, ca)); nt.add(intArrayOf(ab, t[1], bc)); nt.add(intArrayOf(ca, bc, t[2])); nt.add(intArrayOf(ab, bc, ca))
            }
            tris = nt
        }
        val pos = FloatArray(pts.size * 3); pts.forEachIndexed { i, p -> for (a in 0..2) pos[i * 3 + a] = p[a] }
        return pos to IntArray(tris.size * 3) { tris[it / 3][it % 3] }
    }

    private fun feat(x: Float, y: Float) = sin(12f * x) * cos(10f * y)

    /** (quanto delle forme c'è, rumore che resta, raggio medio − 30) rispetto alla sfera ideale. */
    private fun measure(unit: FloatArray, pos: FloatArray): Triple<Float, Float, Float> {
        val nv = unit.size / 3
        val r = FloatArray(nv) { v -> sqrt(pos[v * 3] * pos[v * 3] + pos[v * 3 + 1] * pos[v * 3 + 1] + pos[v * 3 + 2] * pos[v * 3 + 2]) - 30f }
        val f = FloatArray(nv) { v -> feat(unit[v * 3], unit[v * 3 + 1]) }
        var rf = 0.0; var ff = 0.0
        for (v in 0 until nv) { rf += r[v] * f[v]; ff += f[v] * f[v] }
        val amp = (rf / ff).toFloat()
        var s = 0.0; var mean = 0.0
        for (v in 0 until nv) { val e = r[v] - amp * f[v]; s += e * e; mean += r[v] }
        return Triple(amp, sqrt(s / nv).toFloat(), (mean / nv).toFloat())
    }

    private fun noisy(): Pair<FloatArray, Mesh> {
        val (unit, idx) = sphere(6)
        val rnd = Random(1)
        val pos = FloatArray(unit.size)
        for (v in 0 until unit.size / 3) {
            val g = (rnd.nextFloat() + rnd.nextFloat() + rnd.nextFloat() - 1.5f) * 0.6f   // scaglie ~0,3 mm
            val k = 30f + feat(unit[v * 3], unit[v * 3 + 1]) + g
            for (a in 0..2) pos[v * 3 + a] = unit[v * 3 + a] * k
        }
        return unit to Mesh(pos, idx)
    }

    private fun run(o: Statue.Options): Triple<Float, Float, Float> {
        val (unit, m) = noisy()
        val opts = Statue.Options(res = 0, pulizia = o.pulizia, scala = o.scala, definizione = o.definizione, piani = o.piani, pieghe = o.pieghe)
        val r = Statue.run(m, opts)
        return measure(unit, r.mesh.pos)
    }

    @Test fun cleansAndDefines() {
        val (unit, m) = noisy()
        val before = measure(unit, m.pos)
        val light = run(Statue.Options.LEGGERA)
        val mid = run(Statue.Options.MEDIA)
        val strong = run(Statue.Options.FORTE)
        println("prima $before · leggera $light · media $mid · forte $strong")
        assertTrue("la leggera toglie la buccia: ${light.second} vs ${before.second}", light.second < before.second * 0.7f)
        assertTrue("la media toglie la buccia: ${mid.second} vs ${before.second}", mid.second < before.second * 0.9f)
        assertTrue("la media rinforza le forme: ${mid.first}", mid.first > 1.05f)
        assertTrue("la forte rinforza più della media: ${strong.first} vs ${mid.first}", strong.first > mid.first)
        for (x in listOf(light, mid, strong)) assertTrue("la figura non dimagrisce né si gonfia: ${x.third}", abs(x.third) < 0.15f)
    }

    @Test fun keepsMeshValid() {
        val (_, m) = noisy()
        val r = Statue.run(m, Statue.Options(res = 0))
        assertTrue(r.mesh.pos.all { it.isFinite() })
        assertTrue(r.mesh.tCount == m.tCount)
    }
}
