package it.nik.foto3d.mesh

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.floor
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

    /**
     * Sfera di raggio 30 celle con bozzi (ampiezza a celle, frequenza f), foto con luce di lato; stripes = strisce di
     * colore stampate sopra (albedo 55% e cromaticità diversa), che non sono rilievo. Ritorna (correlazione col
     * rilievo vero, ampiezza ricostruita / vera, rilievo medio inventato se a = 0).
     */
    private fun shadeCase(a: Float, f: Int, stripes: Boolean, strength: Float = 1f, noise: Float = 0f,
                          exclude: Boolean = true, denoise: Int = 0): Triple<Double, Double, Double> {
        val rnd = java.util.Random(7)
        val n = 81; val R = 30f; val c = 40f
        fun bump(x: Float, y: Float, z: Float): Float { val r = sqrt(x * x + y * y + z * z); return a * sin(f * acos(z / r)) * sin(f * atan2(y, x)) }
        val grid = FloatArray(n * n * n) { q -> val i = q % n; val j = (q / n) % n; val k = q / (n * n); R - sqrt((i - c) * (i - c) + (j - c) * (j - c) + (k - c) * (k - c)) }
        val m = SurfaceNets.build(grid, n)
        Printable.taubin(m, 3, BooleanArray(m.vCount), 2)
        for (v in 0 until m.vCount) {
            val x = m.pos[v * 3] - c; val y = m.pos[v * 3 + 1] - c; val z = m.pos[v * 3 + 2] - c; val r = sqrt(x * x + y * y + z * z)
            for (q in 0..2) m.pos[v * 3 + q] = c + (m.pos[v * 3 + q] - c) * R / r
        }
        val nor = m.normals()
        val lum = FloatArray(m.vCount); val vis = FloatArray(m.vCount); val chroma = FloatArray(m.vCount * 2) { 1f / 3 }
        val l0 = floatArrayOf(0.6f, 0.3f, 0.5f); val ll = sqrt(l0[0] * l0[0] + l0[1] * l0[1] + l0[2] * l0[2])
        val e = 1e-3f
        for (v in 0 until m.vCount) {
            val x = m.pos[v * 3] - c; val y = m.pos[v * 3 + 1] - c; val z = m.pos[v * 3 + 2] - c
            fun F(px: Float, py: Float, pz: Float) = (R + bump(px, py, pz)) - sqrt(px * px + py * py + pz * pz)
            var gx = F(x + e, y, z) - F(x - e, y, z); var gy = F(x, y + e, z) - F(x, y - e, z); var gz = F(x, y, z + e) - F(x, y, z - e)
            val gl = sqrt(gx * gx + gy * gy + gz * gz); gx /= -gl; gy /= -gl; gz /= -gl
            var alb = 1f
            if (stripes && (floor(z / 4f).toInt() and 1) == 0) { alb = 0.55f; chroma[v * 2] = 0.5f; chroma[v * 2 + 1] = 0.25f }
            lum[v] = (alb * (0.45f + 0.4f * (l0[0] * gx + l0[1] * gy + l0[2] * gz) / ll) * (1f + noise * rnd.nextGaussian().toFloat())).coerceIn(0.03f, 1f)
            vis[v] = if (x > 0.2f * R) 1f else 0f
        }
        val rep = Sculpt.shadeDetail(m, nor, Sculpt.adjacency(m), BooleanArray(m.vCount), lum, vis, strength, chroma = chroma, exclude = exclude, denoise = denoise)
        assertTrue(rep.note, rep.used)
        closed(m)
        var sxy = 0.0; var sxx = 0.0; var syy = 0.0; var k = 0
        for (v in 0 until m.vCount) if (vis[v] > 0) {
            val x = m.pos[v * 3] - c; val y = m.pos[v * 3 + 1] - c; val z = m.pos[v * 3 + 2] - c
            val dd = (sqrt(x * x + y * y + z * z) - R).toDouble(); val b = bump(x, y, z).toDouble()
            sxy += dd * b; sxx += dd * dd; syy += b * b; k++
        }
        return if (syy > 0) Triple(sxy / sqrt(sxx * syy), sxy / syy, 0.0) else Triple(0.0, 0.0, sqrt(sxx / k))
    }

    /** Ponte delle normali: con le normali vere dei bozzi, la sfera liscia li riprende nel verso e nella misura giusti. */
    @Test
    fun normalsBridgeRecoversBumps() = bridge { m, nor, ns -> Sculpt.normalDetail(m, nor, Sculpt.adjacency(m), BooleanArray(m.vCount), ns, 1f, 3f) }

    /** Lo stesso senza cicatrici: dove finisce la zona vista dalla foto il rilievo si spegne piano, e il retro resta fermo. */
    @Test
    fun theReliefFadesOutWithoutScars() {
        /** Il salto più grande fra due vertici vicini a cavallo del bordo della zona vista (x = 6), e quanto si muove il retro. */
        fun jump(run: (Mesh, FloatArray, NormalSample) -> Sculpt.ShadeReport): Pair<Float, Float> {
            var before = FloatArray(0); var out: Mesh? = null
            bridge { m, nor, ns -> before = m.pos.copyOf(); run(m, nor, ns).also { out = m } }
            val m = out!!; val c = 40f
            val d = FloatArray(m.vCount) { v -> var a = 0f; var b = 0f; for (q in 0..2) { a += (m.pos[v * 3 + q] - c).let { it * it }; b += (before[v * 3 + q] - c).let { it * it } }; sqrt(a) - sqrt(b) }
            val adj = Sculpt.adjacency(m); var j = 0f; var back = 0f
            for (v in 0 until m.vCount) { val x = before[v * 3] - c
                if (x < -28f) back = max(back, abs(d[v]))
                if (x > 6f) for (q in adj.vStart[v] until adj.vStart[v + 1]) { val u = adj.vNb[q]; if (before[u * 3] - c <= 6f) j = max(j, abs(d[v] - d[u])) } }
            return j to back
        }
        val old = jump { m, nor, ns -> Sculpt.normalDetail(m, nor, Sculpt.adjacency(m), BooleanArray(m.vCount), ns, 1f, 3f) }
        val new = jump { m, nor, ns -> Sculpt.normalRelief(m, nor, Sculpt.adjacency(m), BooleanArray(m.vCount), ns, 1f, 3f) }
        assertTrue("gradino al bordo: prima ${old.first}, ora ${new.first}", new.first < 0.33f && new.first < 0.75f * old.first)
        assertTrue("il retro si muove di ${new.second}", new.second < 0.05f)
    }

    private fun bridge(run: (Mesh, FloatArray, NormalSample) -> Sculpt.ShadeReport) {
        val n = 81; val R = 30f; val c = 40f; val a = 0.8f; val f = 6
        fun bump(x: Float, y: Float, z: Float): Float { val r = sqrt(x * x + y * y + z * z); return a * sin(f * acos(z / r)) * sin(f * atan2(y, x)) }
        val grid = FloatArray(n * n * n) { q -> val i = q % n; val j = (q / n) % n; val k = q / (n * n); R - sqrt((i - c) * (i - c) + (j - c) * (j - c) + (k - c) * (k - c)) }
        val m = SurfaceNets.build(grid, n)
        Printable.taubin(m, 3, BooleanArray(m.vCount), 2)
        for (v in 0 until m.vCount) {
            val x = m.pos[v * 3] - c; val y = m.pos[v * 3 + 1] - c; val z = m.pos[v * 3 + 2] - c; val r = sqrt(x * x + y * y + z * z)
            for (q in 0..2) m.pos[v * 3 + q] = c + (m.pos[v * 3 + q] - c) * R / r
        }
        val nor = Sculpt.vertexNormals(m)
        val tn = FloatArray(m.vCount * 3); val vis = FloatArray(m.vCount)
        val e = 1e-3f
        for (v in 0 until m.vCount) {
            val x = m.pos[v * 3] - c; val y = m.pos[v * 3 + 1] - c; val z = m.pos[v * 3 + 2] - c
            fun F(px: Float, py: Float, pz: Float) = (R + bump(px, py, pz)) - sqrt(px * px + py * py + pz * pz)
            var gx = F(x + e, y, z) - F(x - e, y, z); var gy = F(x, y + e, z) - F(x, y - e, z); var gz = F(x, y, z + e) - F(x, y, z - e)
            val gl = sqrt(gx * gx + gy * gy + gz * gz); gx /= -gl; gy /= -gl; gz /= -gl
            // stesso verso delle normali della mesh (nell'app lo sceglie l'allineamento)
            val s = if (nor[v * 3] * x + nor[v * 3 + 1] * y + nor[v * 3 + 2] * z >= 0) 1f else -1f
            tn[v * 3] = s * gx; tn[v * 3 + 1] = s * gy; tn[v * 3 + 2] = s * gz
            vis[v] = if (x > 0.2f * R) 1f else 0f
        }
        val rep = run(m, nor, NormalSample(tn, vis, 1f, 0))
        assertTrue(rep.note, rep.used)
        closed(m)
        var sxy = 0.0; var sxx = 0.0; var syy = 0.0
        for (v in 0 until m.vCount) if (vis[v] > 0) {
            val x = m.pos[v * 3] - c; val y = m.pos[v * 3 + 1] - c; val z = m.pos[v * 3 + 2] - c
            val dd = (sqrt(x * x + y * y + z * z) - R).toDouble(); val b = bump(x, y, z).toDouble()
            sxy += dd * b; sxx += dd * dd; syy += b * b
        }
        val corr = sxy / sqrt(sxx * syy); val amp = sxy / syy
        assertTrue("correlazione col rilievo vero $corr", corr > 0.8)
        assertTrue("ampiezza ricostruita $amp del rilievo vero", amp > 0.5)
    }

    @Test
    fun shadingRecoversBumpsInTheRightDirectionAndSize() {
        // prima versione: correlazione 0,69, ampiezza 0,11 (vertici che inseguivano le normali a piccoli passi)
        val (corr, amp, _) = shadeCase(0.8f, 6, false)
        assertTrue("correlazione col rilievo vero $corr", corr > 0.72)
        assertTrue("ampiezza ricostruita $amp del rilievo vero", amp > 0.45)
        val (corr2, amp2, _) = shadeCase(0.8f, 10, false)
        assertTrue("rilievo più fitto: correlazione $corr2", corr2 > 0.75)
        assertTrue("rilievo più fitto: ampiezza $amp2", amp2 > 0.45)
    }

    @Test
    fun colorStripesAreNotRelief() {
        // prima versione: le strisce di colore inventavano 0,105 celle di rilievo e coprivano quello vero (corr. 0,03)
        val (_, _, fake) = shadeCase(0f, 6, true)
        assertTrue("rilievo inventato dalle strisce: $fake celle", fake < 0.04)
        val (corr, amp, _) = shadeCase(0.8f, 6, true)
        assertTrue("rilievo vero sotto le strisce: correlazione $corr", corr > 0.6)
        assertTrue("rilievo vero sotto le strisce: ampiezza $amp", amp > 0.25)
    }

    @Test
    fun strengthScalesTheRelief() {
        val (_, a1, _) = shadeCase(0.8f, 10, false, 0.5f)
        val (_, a2, _) = shadeCase(0.8f, 10, false, 1.5f)
        assertTrue("forza 0,5 → $a1, forza 1,5 → $a2", a2 > a1 * 1.8)
    }

    @Test
    fun excludeSwitchControlsStripes() {
        // spento, le strisce tornano a sembrare rilievo: l'interruttore fa davvero qualcosa
        val (_, _, on) = shadeCase(0f, 6, true)
        val (_, _, off) = shadeCase(0f, 6, true, exclude = false)
        assertTrue("strisce: con esclusione $on, senza $off", off > on * 2)
    }

    @Test
    fun denoiseRemovesSensorNoise() {
        // rumore del 6% (foto a ISO alto) su una sfera liscia: senza riduzione inventa rilievo «sabbioso»
        val (_, _, raw) = shadeCase(0f, 6, false, noise = 0.06f)
        val (_, _, clean) = shadeCase(0f, 6, false, noise = 0.06f, denoise = 2)
        assertTrue("rilievo inventato dal rumore: senza riduzione $raw, con $clean", clean < raw * 0.6)
        // e il rilievo vero sopravvive
        val (corr, amp, _) = shadeCase(0.8f, 6, false, noise = 0.06f, denoise = 2)
        assertTrue("rilievo vero con riduzione: correlazione $corr, ampiezza $amp", corr > 0.5 && amp > 0.15)
    }
}
