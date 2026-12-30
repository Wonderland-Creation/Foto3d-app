package it.nik.foto3d.mesh

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.sin

/** Orecchie vere e capelli, barba e baffi a ciocche, senza motori e senza MediaPipe: la testa è un ovale con due gobbe al posto delle orecchie (come server/prova/prova_peli.py). */
class EarsAndHairTest {
    private fun asset(n: String) = File("src/main/assets/$n").readBytes()
    private val ear = EarMold.read(asset("orecchio/orecchio.bin")); private val head = FaceMold.read(asset("viso/viso.bin"))
    private val poses = arrayOf(RealEar.Pose(.3, -.2, .95, 1.05, .10), RealEar.Pose(-.4, .3, 1.05, .92, -.08))
    private val I = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    private val v: FloatArray; private val f: IntArray; private val col: FloatArray; private val p = DoubleArray(478 * 3) { Double.NaN }

    init {        // centimetri, Y in su, davanti +Z
        val a = 300; val b = 440; val n = (a + 1) * b; v = FloatArray(n * 3); col = FloatArray(n * 3); val ix = IntList(a * b * 6)
        for (j in 0..a) for (i in 0 until b) {
            val t = PI * j / a; val u = 2 * PI * i / b; val k = (j * b + i) * 3; var x = 7.45 * sin(t) * cos(u); val y = 12 * cos(t) + 1.2; val z = 9.6 * sin(t) * sin(u) + .3
            if (abs(x) > 3) { val s = if (x < 0) 0 else 1; val q = poses[s]; val m = q.bx(-z - ear.cx, y - ear.cy); val o = q.by(-z - ear.cx, y - ear.cy); var h = 0.0; var d = .5
                for (e in 0 until ear.bump.size / 3) { val r = hypot(ear.bump[e * 3] - m, ear.bump[e * 3 + 1] - o); if (r < d) { d = r; h = ear.bump[e * 3 + 2] } }; x += if (s == 0) -h else h }
            v[k] = x.toFloat(); v[k + 1] = y.toFloat(); v[k + 2] = z.toFloat()
            val hair = y > 6.5 - .55 * (-z).coerceIn(0.0, 9.0) && z < 8.6; val beard = y < -3.2 && z > 2 || y < -1.0 && z > 5 && abs(x) < 3.4; val w = (1 + .35 * sin(x * 9)).toFloat()
            val c = if (hair || beard) floatArrayOf(.13f * w, .09f * w, .07f * w) else floatArrayOf(.80f, .58f, .47f); for (e in 0..2) col[k + e] = c[e]
            if (j < a) { val r = (i + 1) % b; for (q in intArrayOf(j * b + i, j * b + r, (j + 1) * b + i, j * b + r, (j + 1) * b + r, (j + 1) * b + i)) ix.add(q) }
        }
        f = ix.toArray().let { t -> var s = 0.0; for (q in 0 until t.size / 3) { val x = t[q * 3] * 3; val y = t[q * 3 + 1] * 3; val z = t[q * 3 + 2] * 3; s += v[x] * (v[y + 1] * v[z + 2] - v[y + 2] * v[z + 1]) - v[x + 1] * (v[y] * v[z + 2] - v[y + 2] * v[z]) + v[x + 2] * (v[y] * v[z + 1] - v[y + 1] * v[z]) }
            if (s > 0) t else IntArray(t.size) { t[it / 3 * 3 + 2 - it % 3] } }
        for (k in 0 until 468) { var d = 1e9; val m = head.mean; for (i in 0 until n) if (v[i * 3 + 2] > 1) { val x = v[i * 3] - m[k * 3]; val y = v[i * 3 + 1] - m[k * 3 + 1]; val z = v[i * 3 + 2] - m[k * 3 + 2] - 1.5; val e = x * x + y * y + z * z; if (e < d) { d = e; for (c in 0..2) p[k * 3 + c] = v[i * 3 + c].toDouble() } } }
        for (k in 468 until 478) for (c in 0..2) p[k * 3 + c] = p[33 * 3 + c]
    }

    /** Capelli = quello che è scuro nella metà di sopra di quello che si vede. */
    private fun net(im: Pixels): FloatArray { val dark = { k: Int -> im.r(k) + im.g(k) + im.b(k) }; val on = (0 until im.h).filter { y -> (0 until im.w).any { dark(y * im.w + it) < 760 } }; val low = on.first() + .42 * (on.last() - on.first())
        return FloatArray(im.w * im.h) { if (it / im.w < low && dark(it) < 270) 1f else 0f } }

    /** Una foto disegnata: le guance lisce, il mento liscio o coi peli. */
    private fun photo(beard: Boolean): Pair<FloatArray, Pixels> { val r = java.util.Random(0)
        return FloatArray(478 * 3) { when (it % 3) { 0 -> 300 + p[it] * 30; 1 -> 300 - p[it] * 30; else -> 0.0 }.toFloat() } to Pixels(640, 640, IntArray(640 * 640) { val s = if (beard && it / 640 > 335) 110 + r.nextGaussian() * 55 else 170 + r.nextGaussian() * 5; val c = s.toInt().coerceIn(0, 255); (255 shl 24) or (c shl 16) or (c shl 8) or c }) }

    private fun run(ph: Pair<FloatArray, Pixels>?, ears: Boolean = true, grow: Boolean = true, hair: ((Pixels) -> FloatArray?)? = ::net): LayeredEyes.Result {
        val mesh = Mesh(FloatArray(v.size) { when (it % 3) { 0 -> v[it]; 1 -> -v[it + 1]; else -> v[it - 1] } }, f, col)          // Z in su: il davanti è −Y
        return LayeredEyes.onFaces(mesh, LayeredEyes.body(mesh), listOf(EyeFaces.Face(I, p, 14.4, doubleArrayOf(0.0, 0.0), p)), ph?.second, listOfNotNull(ph?.first), { emptyList() }, null, { _, _ -> }, null, false, null,
            LayeredEyes.Around(if (ears) ({ asset("orecchio/orecchio.bin") }) else null, hair, grow) { asset("viso/viso.bin") })
    }
    private fun sound(r: LayeredEyes.Result) = assertTrue("nessun numero sbagliato", r.pieces.all { x -> x.v.all { it.isFinite() } && x.nor.all { it.isFinite() } && x.f.all { it in 0 until x.v.size / 3 } && x.col!!.all { it in 0f..1f } })

    @Test fun mold() {
        assertArrayEquals("assets/orecchio/orecchio.bin è una copia di server/orecchio.bin", File("../server/orecchio.bin").readBytes(), asset("orecchio/orecchio.bin"))
        val h = (0 until ear.n).filter { ear.P[it * 3 + 2] > .3 }.map { ear.P[it * 3 + 1] }; assertTrue("alto 5-6,5 cm", h.max() - h.min() in 5.0..6.5); assertTrue((0 until ear.n).maxOf { ear.P[it * 3 + 2] } in 1.4..2.2)
    }

    @Test fun earsAndStrands() {
        val r = run(null); sound(r); assertEquals(r.report.joinToString("\n"), 2, r.ears)
        for (l in 0..1) {
            val x = r.pieces.first { it.name == "Orecchio " + if (l == 0) "destro" else "sinistro" }; val s = if (l == 0) -1 else 1; val n = x.v.size / 3
            val o = (0 until n).map { x.v[it * 3] * s }.sorted()[(n * .8).toInt()]; val top = (0 until n).filter { x.v[it * 3] * s > o }; val cx = top.map { -x.v[it * 3 + 2] - ear.cx }.average(); val cy = top.map { x.v[it * 3 + 1] - ear.cy }.average()
            val hi = (0 until ear.n).map { ear.P[it * 3 + 2] }.sorted()[(ear.n * .8).toInt()]; val own = (0 until ear.n).filter { ear.P[it * 3 + 2] > hi }; val q = poses[l]
            val ex = own.map { q.tx(ear.P[it * 3], ear.P[it * 3 + 1]) }.average(); val ey = own.map { q.ty(ear.P[it * 3], ear.P[it * 3 + 1]) }.average()
            assertTrue("${x.name} sta sulla gobba: ${hypot(cx - ex, cy - ey)} cm", hypot(cx - ex, cy - ey) < .6)
            var out = 0.0; for (t in 0 until x.f.size / 3) { val a = x.f[t * 3] * 3; val b = x.f[t * 3 + 1] * 3; val c = x.f[t * 3 + 2] * 3; out += (x.v[b + 1] - x.v[a + 1]) * (x.v[c + 2] - x.v[a + 2]) - (x.v[b + 2] - x.v[a + 2]) * (x.v[c + 1] - x.v[a + 1]) }
            assertTrue("${x.name} guarda in fuori", out * s > 0)
        }
        assertTrue("la pelle vecchia sotto è tolta", r.gone.count { it } > 200)
        assertEquals(listOf("capelli", "barba", "baffi"), r.hairs)
        for (n in listOf("Capelli", "Barba", "Baffi")) {
            val x = r.pieces.first { it.name == n }; var far = 0; val step = max(1, x.v.size / 3 / 800); var many = 0
            for (i in 0 until x.v.size / 3 step step) { many++; var d = 1e9f; for (k in v.indices step 3) { val a = v[k] - x.v[i * 3]; val b = v[k + 1] - x.v[i * 3 + 1]; val c = v[k + 2] - x.v[i * 3 + 2]; d = minOf(d, a * a + b * b + c * c) }; if (d > 1.3f * 1.3f) far++ }
            assertTrue("$n attaccati alla testa ($far su $many)", far < .02 * many)
        }
        val h = r.pieces.first { it.name == "Capelli" }; val m = h.v.size / 48; assertTrue("tanti", m > 900); assertTrue("i capelli scendono dal vortice", (0 until m).count { h.v[it * 48 + 43] < h.v[it * 48 + 1] } > .7 * m)
        assertTrue("niente capelli sotto il mento", (0 until h.v.size / 3).count { h.v[it * 3 + 1] < p[152 * 3 + 1] } < .01 * h.v.size / 3)
    }

    @Test fun photoDecidesTheBeard() {
        assertEquals("rasato nella foto: niente barba, anche se il modello è scuro", listOf("capelli"), run(photo(false), ears = false).hairs)
        assertEquals(listOf("capelli", "barba", "baffi"), run(photo(true), ears = false).hairs)
    }

    @Test fun withoutTheNet() { val r = run(null, hair = null); assertEquals("le orecchie si fanno lo stesso", 2, r.ears); assertTrue(r.hairs.isEmpty()); assertEquals(0, run(null, ears = false, grow = false).pieces.size) }

    @Test fun hatsAreNotHair() { assertTrue(Strands.natural(.6f, .02f, .02f) < .1); assertTrue(Strands.natural(.02f, .4f, .05f) < .1); for (c in listOf(floatArrayOf(.35f, .10f, .03f), floatArrayOf(.02f, .015f, .012f), floatArrayOf(.8f, .78f, .75f))) assertTrue(Strands.natural(c[0], c[1], c[2]) > .9) }

    /** Lo stesso, fuso nel modello da stampare: [size] millimetri per centimetro. */
    private fun print(size: Float, colours: Boolean = true, ears: Boolean = true, grow: Boolean = true): Pair<Mesh, PrintFace.Result> {
        fun r(x: Float) = Math.round(x * 1e4f)
        val id = HashMap<Triple<Int, Int, Int>, Int>(); val one = IntArray(v.size / 3) { val i = it; id.getOrPut(Triple(r(v[i * 3]), r(v[i * 3 + 1]), r(v[i * 3 + 2]))) { i } }          // ai poli tanti punti stanno nello stesso posto: qui uno solo
        val fit = IntList(this.f.size); for (t in 0 until this.f.size / 3) { val a = one[this.f[t * 3]]; val b = one[this.f[t * 3 + 1]]; val c = one[this.f[t * 3 + 2]]; if (a != b && b != c && a != c) { fit.add(a); fit.add(b); fit.add(c) } }; val f = fit.toArray()
        val m = Mesh(FloatArray(v.size) { size * when (it % 3) { 0 -> v[it]; 1 -> -v[it + 1]; else -> v[it - 1] } }, f, if (colours) col else null); val q = DoubleArray(p.size) { p[it] * size }
        return m to PrintFace.onFaces(m, LayeredEyes.body(if (colours) m else Mesh(m.pos, f, FloatArray(v.size) { floatArrayOf(.78f, .58f, .48f)[it % 3] })), listOf(EyeFaces.Face(I, q, 14.4 * size, doubleArrayOf(0.0, 0.0), q)), null, emptyList(), null, null, false,
            LayeredEyes.Around(if (ears) ({ asset("orecchio/orecchio.bin") }) else null, ::net, grow) { asset("viso/viso.bin") }) { _, _ -> }
    }
    /** Lati che non hanno un triangolo per verso, coi punti che cadono nello stesso posto fusi. */
    private fun open(m: Mesh): Int {
        val id = HashMap<Triple<Float, Float, Float>, Int>(); val w = IntArray(m.vCount) { id.getOrPut(Triple(m.pos[it * 3] + 0f, m.pos[it * 3 + 1] + 0f, m.pos[it * 3 + 2] + 0f)) { id.size } }; val o = IntList(m.idx.size)
        for (t in 0 until m.tCount) { val a = w[m.idx[t * 3]]; val b = w[m.idx[t * 3 + 1]]; val c = w[m.idx[t * 3 + 2]]; if (a != b && b != c && a != c) { o.add(a); o.add(b); o.add(c) } }
        return Sheet(DoubleArray(0), o.toArray(), FloatArray(0)).open()
    }

    @Test fun printedInOnePiece() {
        for (size in floatArrayOf(2f, 5f)) {
            val (m, r) = print(size); val why = "a $size mm per cm: " + r.report.joinToString("\n"); assertEquals(why, 2, r.ears); assertEquals(why, listOf("capelli", "barba", "baffi"), r.hairs)
            assertTrue(r.note!!, r.note!!.startsWith(PrintFace.DONE) && "orecchie (2)" in r.note!! && "in rilievo" in r.note!!); assertTrue(r.mesh.pos.all { it.isFinite() } && r.mesh.col!!.all { it in 0f..1f })
            assertEquals("quella di partenza è chiusa", 0, open(m)); assertEquals("$why: e resta chiusa", 0, open(r.mesh)); assertEquals("il volume cambia appena", 1.0, r.mesh.volume() / m.volume(), .03)
            assertEquals("pieno dietro solo sulle teste piccole", size < 3, "pieno dietro" in why)
            val a = m.extents(); val b = r.mesh.extents(); for (c in 0..2) assertEquals("le misure restano", a[c], b[c], .06f * a[c])
        }
    }

    @Test fun printedWithWhatThereIs() {
        val (_, r) = print(5f, colours = false); assertEquals(r.report.toString(), 2, r.ears); assertTrue("senza colori niente ciocche", r.hairs.isEmpty() && r.mesh.col == null)
        val (m, t) = print(.5f, ears = false); assertTrue("su una testa di 7 mm niente", !t.changed && t.mesh === m)
        val (_, e) = print(5f, grow = false); assertTrue(e.report.toString(), e.ears == 2 && e.hairs.isEmpty() && "rilievo" !in e.note!!)
    }
}
