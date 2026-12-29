package it.nik.foto3d.mesh

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Naso, bocca e occhi fusi nel modello da stampare, senza motori e senza MediaPipe. Il modello è la testa dell'app vista di fronte, impastata come fa un motore e
 * chiusa dietro da un piano: una superficie sola, chiusa, com'è quella che va in stampa. Quello che ne esce deve esserlo ancora.
 */
class PrintFaceTest {
    private val I = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    private val lips = MouthMold.read(File("src/main/assets/bocca/bocca.bin").readBytes()); private val nose = NoseMold.read(File("src/main/assets/naso/naso.bin").readBytes())
    private val p = DoubleArray(478 * 3) { Double.NaN }; private val solid: Mesh; private val wide: Double; private val W: Double; private val L: Double; private val N = 330; private val st: Double; private val x0: Double; private val y0: Double; private val z = FloatArray(N * N)
    private fun X(i: Int) = p[i * 3]
    private fun Y(i: Int) = p[i * 3 + 1]
    private fun high(x: Double, y: Double) = Fields.at(z, N, N, (x - x0) / st, (y - y0) / st).toDouble()

    init {        // qui Y in su, davanti +Z; il modello poi va in mm con Z in su
        val b = File("src/main/assets/testa/testa.bin").readBytes(); val bb = ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN); val n = bb.getInt(4); val h = JSONObject(String(b, 8, n)); val nv = h.getInt("n"); val nt = h.getInt("t")
        val raw = FloatArray(nv * 3) { bb.getFloat(8 + n + it * 4) }; val idx = IntArray(nt * 3) { bb.getInt(8 + n + nv * 12 + it * 4) }; val v = FloatArray(raw.size) { when (it % 3) { 0 -> raw[it]; 1 -> raw[it + 1]; else -> -raw[it - 1] } }
        fun put(k: Int, x: Double, y: Double, z: Double) { p[k * 3] = x; p[k * 3 + 1] = y; p[k * 3 + 2] = z }
        val lm = h.getJSONArray("landmarks"); for (i in 0 until lm.length()) { val a = lm.getJSONArray(i); val q = a.getInt(1) * 3; put(a.getInt(0), v[q].toDouble(), v[q + 1].toDouble(), v[q + 2].toDouble()) }
        wide = abs(X(454) - X(234)); st = 1.5 * wide / (N - 1); x0 = (X(454) + X(234)) / 2 - .75 * wide; y0 = (Y(10) + Y(152)) / 2 - .75 * wide; W = hypot(X(61) - X(291), Y(61) - Y(291)); L = hypot(X(129) - X(358), Y(129) - Y(358))
        val none = FloatArray(0); val fr = Body(v, idx, none, none, IntArray(0)).front(v, null, x0, y0, st, N); val low = Fields.percentile(DoubleArray(N * N) { if (fr.seen(it)) fr.z[it].toDouble() else -1e9 }.filter { it > -1e8 }.toDoubleArray(), 2.0)
        for (k in z.indices) z[k] = max(if (fr.seen(k)) fr.z[k].toDouble() else low, low).toFloat()
        // impastato: le fessure di occhi, labbra e narici si chiudono, i bordi si arrotondano
        Fields.gauss(Fields.closing(z, N, N, (.10 * W / st).toFloat()), N, N, (.030 * W / st).toFloat()).copyInto(z)
        // i punti che la testa non ha: gli occhi a sinistra si specchiano, il resto sta sulla pelle
        for (tab in listOf(EyeFaces.UP, EyeFaces.DOWN)) { for (i in tab[0].indices) if (X(tab[0][i]).isFinite()) put(tab[1][i], -X(tab[0][i]), Y(tab[0][i]), 0.0)
            for (l in 0..1) { val k = tab[l].indices.filter { X(tab[l][it]).isFinite() }.map { it.toDouble() }.toDoubleArray(); val gx = DoubleArray(k.size) { X(tab[l][k[it].toInt()]) }; val gy = DoubleArray(k.size) { Y(tab[l][k[it].toInt()]) }
                for (i in tab[l].indices) put(tab[l][i], Fields.interp(i.toDouble(), k, gx), Fields.interp(i.toDouble(), k, gy), 0.0) } }
        for (l in 0..1) { val e = EyeFaces.UP[l] + EyeFaces.DOWN[l]; val cx = e.sumOf { X(it) } / 18; val cy = e.sumOf { Y(it) } / 18; val i = EyeFaces.IRIS[l]; put(i, cx, cy, 0.0); for (q in 0..3) put(i + 1 + q, cx + (if (q % 2 == 0) 5.6 - 5.6 * q else 0.0), cy + (if (q % 2 == 1) 11.2 - 5.6 * q else 0.0), 0.0) }
        val c = X(2); val base = nose.lm.indexOf(NoseFit.BASE); fun at(j: Int, a: Int) = nose.mark(j) { nose.P[it * 3 + a].toDouble() }
        val bx = X(2); val by = Y(2); for ((j, i) in nose.lm.withIndex()) put(i, bx + (at(j, 0) - at(base, 0)) * L / nose.wide, by + (at(j, 1) - at(base, 1)) * L / nose.wide, 0.0)
        for (k in 0 until 468) if (!X(k).isFinite()) put(k, c + (k % 21 - 10) * .04 * wide, by + (k / 21 - 11) * .04 * wide, 0.0)
        for (k in 0 until 478) p[k * 3 + 2] = high(X(k), Y(k))
        // davanti la griglia, dietro un piano, e un muro tutto attorno
        val back = (low - .25 * wide).toFloat(); val f = IntList(N * N * 14); val pos = FloatArray(N * N * 6) { val k = it / 3 % (N * N); when (it % 3) { 0 -> (x0 + st * (k % N)).toFloat(); 1 -> -(if (it / 3 < N * N) z[k] else back); else -> (y0 + st * (k / N)).toFloat() } }
        for (j in 0 until N - 1) for (i in 0 until N - 1) { val a = j * N + i; for (q in intArrayOf(a, a + 1, a + N + 1, a, a + N + 1, a + N)) f.add(q); val d = a + N * N; for (q in intArrayOf(d, d + N + 1, d + 1, d, d + N, d + N + 1)) f.add(q) }
        fun wall(a: Int, e: Int) { val d = N * N; for (q in intArrayOf(e, a, a + d, e, a + d, e + d)) f.add(q) }
        for (i in 0 until N - 1) { wall(i, i + 1); wall((N - 1) * N + i + 1, (N - 1) * N + i); wall((i + 1) * N, i * N); wall(i * N + N - 1, (i + 1) * N + N - 1) }
        solid = Mesh(pos, f.toArray(), FloatArray(pos.size) { floatArrayOf(.78f, .58f, .48f)[it % 3] })
    }

    /** Una bocca aperta di [gap] larghezze, attorno agli angoli della testa. */
    private fun mouth(gap: Double): DoubleArray {
        val q = p.copyOf(); val cup = doubleArrayOf(0.0, .42, .72, .93, 1.0, .90, 1.0, .93, .72, .42, 0.0); val cx = (X(61) + X(291)) / 2; val cy = (Y(61) + Y(291)) / 2
        for (k in 0..10) { val x = k / 5.0 - 1; val arc = sqrt(max(0.0, 1 - x * x))
            for ((t, y, l) in listOf(Triple(MouthFit.EDGE[0], .17 * cup[k] + gap / 2 * arc, .5), Triple(MouthFit.EDGE[1], -.19 * arc - gap / 2 * arc, .5), Triple(MouthFit.LINE[0], gap / 2 * arc, .44), Triple(MouthFit.LINE[1], -gap / 2 * arc, .44))) {
                q[t[k] * 3] = cx + x * l * W; q[t[k] * 3 + 1] = cy + y * W; q[t[k] * 3 + 2] = high(q[t[k] * 3], q[t[k] * 3 + 1]) } }
        return q
    }
    private fun run(q: DoubleArray, m: Mesh = solid, ahead: Double = 0.0, mm: MouthMold? = lips, nm: NoseMold? = nose, eyes: Boolean = true, size: Double = 1.0): PrintFace.Result {
        val a = Mesh(FloatArray(m.pos.size) { (m.pos[it] * size).toFloat() }, m.idx, m.col); val s = DoubleArray(q.size) { q[it] * size }
        return PrintFace.onFaces(a, LayeredEyes.body(a), listOf(EyeFaces.Face(I, s, wide * size, doubleArrayOf(ahead, ahead), s)), null, emptyList(), mm, nm, eyes) { _, _ -> }
    }
    /** Lati che non hanno un triangolo per verso, coi punti che cadono nello stesso posto fusi: è come la vede chi rilegge l'STL. */
    private fun open(m: Mesh): Int {
        val id = HashMap<Triple<Float, Float, Float>, Int>(); val w = IntArray(m.vCount) { id.getOrPut(Triple(m.pos[it * 3], m.pos[it * 3 + 1], m.pos[it * 3 + 2])) { id.size } }; val f = IntList(m.idx.size)
        for (t in 0 until m.tCount) { val a = w[m.idx[t * 3]]; val b = w[m.idx[t * 3 + 1]]; val c = w[m.idx[t * 3 + 2]]; if (a != b && b != c && a != c) { f.add(a); f.add(b); f.add(c) } }
        return Sheet(DoubleArray(0), f.toArray(), FloatArray(0)).open()
    }
    /** La quota davanti di un modello finito, in un punto. */
    private fun top(m: Mesh, x: Double, y: Double): Double { val b = LayeredEyes.body(m); return b.front(b.v, null, x, y, 1.0, 1).z[0].toDouble() }
    private fun sound(r: PrintFace.Result, name: String) {
        assertTrue("$name: nessun numero sbagliato", r.mesh.pos.all { it.isFinite() } && r.mesh.idx.all { it in 0 until r.mesh.vCount } && r.mesh.col!!.size == r.mesh.pos.size)
        assertEquals("$name: chiusa, un triangolo per verso su ogni lato", 0, open(r.mesh)); val a = solid.extents(); val b = r.mesh.extents(); val k = b[0] / a[0]; assertTrue("$name: larghezza e altezza sono quelle ($k, ${b[2] / a[2]})", abs(b[2] / a[2] - k) < 1e-3)
    }

    @Test fun tuttoInUnPezzoSolo() {
        assertEquals("il modello di partenza è chiuso", 0, open(solid)); assertTrue("ed è pieno", solid.volume() > 0)
        val q = mouth(0.0); val r = run(q); assertEquals(r.report.toString(), 1, r.noses); assertEquals(r.report.toString(), 1, r.mouths); assertEquals(r.report.toString(), 2, r.eyes); assertTrue(r.note!!, r.note!!.startsWith(PrintFace.DONE) && "denti" !in r.note!!); sound(r, "chiusa")
        assertEquals("il volume cambia appena", 1.0, r.mesh.volume() / solid.volume(), .02)
        // le narici sono cave, viste da sotto: fra la base del naso e la punta la pelle rientra
        val b = LayeredEyes.body(r.mesh); val cx = X(2); val cy = Y(2)
        for (l in -1..1 step 2) { var hi = -1e9; for (i in 0 until b.v.size / 3) { val x = b.v[i * 3] - cx; val y = b.v[i * 3 + 1] - cy; if (abs(x - l * .24 * L) < .05 * L && y > -.2 * L && y < .5 * L && b.nor[i * 3 + 1] < -.3 && b.v[i * 3 + 2] > p[2 * 3 + 2]) hi = max(hi, y) }
            assertTrue("la narice sale di ${hi / L} nasi", hi > .10 * L) }
        // l'iride è un gradino sotto al bianco, la pupilla un altro
        for (l in 0..1) { val c = EyeFaces.IRIS[l] * 3; val x = q[c]; val y = q[c + 1]; val out = (top(r.mesh, x + 7.6, y) + top(r.mesh, x - 7.6, y)) / 2; val iris = (top(r.mesh, x + 3.6, y) + top(r.mesh, x - 3.6, y)) / 2; val hole = top(r.mesh, x, y)
            assertTrue("pupilla $hole, iride $iris, bianco $out", iris > hole && iris - hole < 2.0 && out > iris - 1.5) }
        // le due labbra e il solco in mezzo
        val my = (Y(61) + Y(291)) / 2; val mx = (X(61) + X(291)) / 2; assertTrue("fra le labbra c'è il solco", minOf(top(r.mesh, mx, my + .08 * W), top(r.mesh, mx, my - .09 * W)) > top(r.mesh, mx, my) + .01 * W)
    }

    @Test fun apertaHaIDentiAttaccatiAlFondo() {
        val r = run(mouth(.26)); assertEquals(r.report.toString(), 1, r.mouths); assertTrue(r.note!!, r.teeth && "coi denti" in r.note!!); sound(r, "aperta")
        val mx = (X(61) + X(291)) / 2; val my = (Y(61) + Y(291)) / 2; val lip = top(r.mesh, mx, my - .22 * W); for (y in listOf(-.06, 0.0, .06)) { val d = (lip - top(r.mesh, mx, my + y * W)) / W; assertTrue("in fondo alla bocca si va giù di $d larghezze", d > .01 && d < .36) }
    }

    @Test fun piccoloEGrandeRestaChiuso() { for (k in doubleArrayOf(.12, 2.5)) { val r = run(mouth(.10), size = k); assertTrue(r.report.toString(), r.noses == 1 && r.mouths == 1 && r.eyes == 2); sound(r, "in scala $k") } }

    @Test fun quelloCheNonSiPuoResta() {
        val q = mouth(0.0); val g = run(q, ahead = .5, mm = null, nm = null); assertTrue("dietro agli occhiali niente", !g.changed && g.note == null && g.mesh.tCount == solid.tCount)
        assertEquals("solo il naso", listOf(1, 0, 0), run(q, mm = null, eyes = false).let { listOf(it.noses, it.mouths, it.eyes) })
        // un modello bucato altrove non peggiora
        val cut = Mesh(solid.pos, solid.idx.copyOf(solid.idx.size - 30), solid.col); val was = open(cut); assertTrue(was > 0); val r = run(q, cut); assertTrue(r.report.toString(), r.noses == 1 && r.mouths == 1 && r.eyes == 2); assertEquals("i buchi sono quelli di prima", was, open(r.mesh))
        // e senza colori si fa lo stesso, e senza colori resta
        assertTrue("senza visi il modello è lo stesso", PrintFace.build(Mesh(solid.pos, solid.idx), null, { emptyList() }, null, null).let { !it.changed && it.mesh.pos === solid.pos })
    }

    @Test fun iCapelliRestanoDipinti() {
        val r = run(mouth(0.0)); val line = Y(10) - .15 * wide; val mark = BooleanArray(solid.tCount) { t -> (0..2).sumOf { solid.pos[solid.idx[t * 3 + it] * 3 + 2].toDouble() } / 3 > line }; val got = PrintFace.carry(solid, mark, r.mesh); assertEquals(r.mesh.tCount, got.size); var bad = 0
        for (t in got.indices) { val y = (0..2).sumOf { r.mesh.pos[r.mesh.idx[t * 3 + it] * 3 + 2].toDouble() } / 3; if (got[t] != y > line && abs(y - line) > 2 * st) bad++ }
        assertEquals("triangoli coi capelli sbagliati", 0, bad); assertTrue(got.count { it } > 1000)
    }
}
