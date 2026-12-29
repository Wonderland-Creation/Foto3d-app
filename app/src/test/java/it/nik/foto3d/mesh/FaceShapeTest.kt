package it.nik.foto3d.mesh

import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.cos
import kotlin.math.sqrt

/** La fisionomia sul telefono, senza motori e senza MediaPipe: gli stessi modelli e gli stessi numeri di server/prova/prova_fisionomia.py. */
class FaceShapeTest {
    private val mold = FaceMold.read(File("src/main/assets/viso/viso.bin").readBytes())
    private val mean = DoubleArray(mold.mean.size) { mold.mean[it].toDouble() }; private val W = dist(mean, 454, 234)
    private val NX = 101; private val NY = 131; private val N = NX * NY; private val SC = .01
    /** Il viso medio, sfocato come fanno i motori, su una lastra chiusa (cm). I 468 punti sono vertici: si ritrovano sempre. */
    private val v = DoubleArray(N * 6); private val f: IntArray; private val at: IntArray
    private val Rt = spin(0.0, 3.0, 0.0)

    private fun dist(p: DoubleArray, a: Int, b: Int) = sqrt((0..2).sumOf { val d = p[a * 3 + it] - p[b * 3 + it]; d * d })

    init {
        val n = mean.size / 3; var low = 1e9
        for (j in 0 until NY) for (i in 0 until NX) {
            val x = (i - 50) * .2; val y = (j - 65) * .2 + 1; var s = 0.0; var t = 0.0; var near = 1e9
            for (q in 0 until n) { val a = x - mean[q * 3]; val b = y - mean[q * 3 + 1]; val d = a * a + b * b; val k = exp(-d / (2 * .35 * .35)) + 1e-9 * exp(-d / 18); s += k * mean[q * 3 + 2]; t += k; near = min(near, d) }
            val e = ((sqrt(near) - .6) / 2).coerceIn(0.0, 1.0); val k = (j * NX + i) * 3; v[k] = x; v[k + 1] = y; v[k + 2] = s / t - 9 * e * e; low = min(low, v[k + 2])
        }
        for (i in 0 until N) { v[(N + i) * 3] = v[i * 3]; v[(N + i) * 3 + 1] = v[i * 3 + 1]; v[(N + i) * 3 + 2] = low - 2 }
        val o = IntList(320000); fun c(x: Int, y: Int) = y * NX + x
        for (y in 0 until NY - 1) for (x in 0 until NX - 1) { val a = c(x, y); val b = c(x + 1, y); val d = c(x + 1, y + 1); val e = c(x, y + 1); for (q in intArrayOf(a, b, d, a, d, e, d + N, b + N, a + N, e + N, d + N, a + N)) o.add(q) }
        val rim = (0 until NX).map { c(it, 0) } + (1 until NY).map { c(NX - 1, it) } + (NX - 2 downTo 0).map { c(it, NY - 1) } + (NY - 2 downTo 1).map { c(0, it) }
        for (i in rim.indices) { val a = rim[i]; val b = rim[(i + 1) % rim.size]; for (q in intArrayOf(a, a + N, b, b, a + N, b + N)) o.add(q) }
        f = o.toArray(); at = IntArray(468) { l -> (0 until N).minByOrNull { val a = v[it * 3] - mean[l * 3]; val b = v[it * 3 + 1] - mean[l * 3 + 1]; a * a + b * b }!! }
    }

    private fun spin(x: Double, y: Double, z: Double): DoubleArray {
        val a = sqrt(x * x + y * y + z * z); val u = x / a; val q = y / a; val w = z / a; val r = Math.toRadians(a); val s = sin(r); val t = 1 - cos(r)
        return doubleArrayOf(1 - t * (q * q + w * w), -s * w + t * u * q, s * q + t * u * w, s * w + t * u * q, 1 - t * (u * u + w * w), -s * u + t * q * w, -s * q + t * u * w, s * u + t * q * w, 1 - t * (u * u + q * q))
    }

    /** I modi dello stampo: sono privati, ma la forma di un'altra persona si ottiene lo stesso leggendo il file. */
    private fun person(): DoubleArray {
        val t = MoldFile(File("src/main/assets/viso/viso.bin").readBytes()); val m = t.s("modi"); val by = t.head.getDouble("scala_modi"); val n = mean.size
        return DoubleArray(n) { i -> mean[i] + listOf(0 to 1.2, 1 to -1.1, 2 to .9, 3 to 1.0, 5 to -.8).sumOf { (k, a) -> a * m[k * n + i] * by } }
    }

    /** La foto di una forma: girata, vista da vicino; tre numeri per punto, in pixel. */
    private fun photo(X: DoubleArray, R: DoubleArray = spin(-6.0, 12.0, 4.0), near: Double = .2, S: Double = 1000.0): FloatArray {
        val n = X.size / 3; val c = DoubleArray(3) { a -> (0 until n).sumOf { X[it * 3 + a] } / n }; val o = FloatArray(n * 3); val k = .42 * S / W
        for (i in 0 until n) { val w = DoubleArray(3) { r -> (0..2).sumOf { R[r * 3 + it] * (X[i * 3 + it] - c[it]) } }; val l = 1 / (1 - w[2] * near / W); o[i * 3] = (S / 2 + w[0] * l * k).toFloat(); o[i * 3 + 1] = (S / 2 - w[1] * l * k).toFloat(); o[i * 3 + 2] = (-w[2] * k).toFloat() }
        return o
    }

    private val col = FloatArray(v.size) { floatArrayOf(.78f, .58f, .48f)[it % 3] }
    private fun body(p: DoubleArray = v): Body { val q = FloatArray(p.size) { (p[it] * SC).toFloat() }; return Body(q, f, col, Body.normals(q, f), IntArray(f.size / 3) { it }) }
    private fun face(b: Body, ahead: DoubleArray = DoubleArray(2)): EyeFaces.Face {
        val p = DoubleArray(478 * 3) { val i = at[it / 3 % 468] * 3; (0..2).sumOf { a -> Rt[it % 3 * 3 + a] * b.v[i + a] } }; return EyeFaces.Face(Rt, p, W * SC, ahead, p)
    }
    private fun fit(b: Body, fc: EyeFaces.Face, px: FloatArray, blind: Boolean = false) =
        FaceShape.build(mold, b, fc, px, { emptyList() }, true) { w, _ -> if (blind) null else DoubleArray(468 * 3) { w[at[it / 3] * 3 + it % 3].toDouble() } }

    /** Ogni lato fra due triangoli, percorso nei due versi. */
    private fun closed(f: IntArray): Boolean { val s = HashMap<Long, Int>(); for (t in 0 until f.size / 3) for (k in 0..2) { val a = f[t * 3 + k]; val b = f[t * 3 + (k + 1) % 3]; s.merge(min(a, b).toLong() shl 32 or max(a, b).toLong(), if (a < b) 1 else -1, Int::plus) }; return s.values.all { it == 0 } }

    @Test fun loStampoELoStessoDelPc() {
        assertArrayEquals("assets/viso/viso.bin è una copia di server/viso.bin", File("../server/viso.bin").readBytes(), File("src/main/assets/viso/viso.bin").readBytes())
        assertTrue(mold.n > 900 && W > 12 && W < 16); assertTrue(closed(f))
    }

    @Test fun dallaFotoAllaForma() {
        val X = person(); val px = photo(X); val s = mold.shape(px); val a = EyeFaces.fit(s, X, 1); val b = EyeFaces.fit(mean, X, 1)
        fun off(p: DoubleArray) = (0 until X.size / 3).sumOf { i -> sqrt((0..2).sumOf { val d = p[i * 3 + it] - X[i * 3 + it]; d * d }) } / (X.size / 3) * 10
        assertTrue("${off(a)} mm dalla persona vera, il viso medio ${off(b)}", off(a) < .5 * off(b))
        val cam = Shot(X.copyOf(468 * 3), DoubleArray(468 * 2) { px[it / 2 * 3 + it % 2].toDouble() }); assertTrue("la macchina della foto si ritrova: ${cam.off}, ${cam.p.toList()}", cam.off < 1e-3 && abs(cam.p[6] - .2) < .03 && abs(Math.toDegrees(cam.p[1]) - 12) < .6)
        assertArrayEquals("andata e ritorno", X, cam.back(cam.see(X)), 1e-9)
    }

    @Test fun ilVisoPrendeLaFormaDellaFoto() {
        val b = body(); val fc = face(b); val (m, why) = fit(b, fc, photo(person())); assertNotNull(why, m); m!!
        // gli stessi numeri del PC
        assertEquals("prima", .0167, m.before, .0004); assertEquals("dopo", .0057, m.after, .0006); assertTrue(m.deep)
        val pc = mapOf("viso" to 1.0845, "terzo inferiore" to .4689, "fronte" to .7235, "lunghezza del naso" to .3719, "sporgenza del naso" to .2010, "bocca" to .4029, "orbite" to .0119, "mento" to -.0283)
        for ((k, x) in pc) assertEquals("$k, come sul PC", x, m.measures.getValue(k)[1], .006)
        assertTrue(m.note, m.note.startsWith("Fisionomia corretta sui punti della foto: naso più sporgente"))
        assertEquals("tutte le proporzioni", 12, m.measures.size); assertTrue("più vicine alla foto o già giuste: ${m.measures.mapValues { it.value.toList() }}", m.measures.values.count { abs(it[1] - it[2]) < abs(it[0] - it[2]) + .004 } >= 10)
        // un punto qualsiasi si porta dietro allo stesso modo, e si sa da dove viene; lontano non si muove niente
        for (l in intArrayOf(4, 152, 234, 61)) { val i = at[l] * 3; val q = DoubleArray(3) { b.v[i + it].toDouble() }; m.move(q, 0); for (a in 0..2) assertEquals(m.v[i + a].toDouble(), q[a], 1e-6) }
        val back = m.source(FloatArray(30) { m.v[at[it / 3 * 40] * 3 + it % 3] }); for (k in 0 until 30) assertEquals("da dove viene", b.v[at[k / 3 * 40] * 3 + k % 3], back[k], (.004 * W * SC).toFloat())
        val far = doubleArrayOf(0.0, -2 * W * SC, 0.0); m.move(far, 0); assertArrayEquals(doubleArrayOf(0.0, -2 * W * SC, 0.0), far, 1e-12); assertTrue(m.v.all { it.isFinite() })
    }

    @Test fun restaComEra() {
        val b = body(); val px = photo(person()); assertNull("da lì non si vede un viso", fit(b, face(b), px, true).first)
        val fc = face(b); for (i in 0 until 478 step 2) for (a in 0..2) fc.p[i * 3 + a] = Double.NaN; assertNull("mezzo viso nascosto", fit(b, fc, px).first)
        val same = DoubleArray(468 * 3) { v[at[it / 3] * 3 + it % 3] }; val m = fit(b, face(b), photo(same)).first
        if (m != null) { val d = FloatArray(N) { i -> (0..2).maxOf { abs(m.v[i * 3 + it] - b.v[i * 3 + it]) } }; d.sort(); assertTrue("un viso già giusto resta quasi com'è: ${d[N / 2] / SC / W}", d[N / 2] < .01 * W * SC) }
    }

    @Test fun unaManoDavantiNonSiSchiaccia() {
        val X = person(); val p = v.copyOf(); for (i in 0 until N) { val a = v[i * 3] - X[13 * 3]; val c = v[i * 3 + 1] - X[13 * 3 + 1]; val r = sqrt(a * a + c * c) / 2.2; p[i * 3 + 2] += 1.5 * exp(-r * r * r * r) }
        val b = body(p); val fc = face(b); val i = at[13] * 3 + 2; val free = b.v[i] - fit(b, fc, photo(X)).first!!.v[i]
        // quanto sporge quello che copre la bocca lo dice la distanza fra i punti e dove dovrebbero essere
        val e = fc.expect.copyOf(); for (k in 0 until 468) if (max(abs(v[at[k] * 3] - X[13 * 3]), abs(v[at[k] * 3 + 1] - X[13 * 3 + 1])) < 3) e[k * 3 + 2] -= .15 * W * SC; val hid = EyeFaces.Face(fc.R, fc.p, fc.wide, fc.ahead, e); assertTrue("${RealMouth.ahead(hid.p, hid.expect)}", RealMouth.ahead(hid.p, hid.expect) > .22)
        val shut = b.v[i] - (fit(b, hid, photo(X)).first?.v?.get(i) ?: b.v[i]); assertTrue("coperta $shut, libera $free", free > .5 * SC && shut < .6 * free)
    }

    @Test fun gliOcchiVenutiAvantiNonSonoOcchiali() {
        val f = face(body()); val g = EyeFaces.Face(f.R, f.p, f.wide, doubleArrayOf(.3, .3), DoubleArray(f.p.size) { f.p[it] - (if (it / 3 == 13) 1.0 else 0.0) }, f)
        assertArrayEquals("quello che ha davanti si giudica prima di correggere", f.ahead, g.ahead, 0.0); assertArrayEquals("anche per bocca e naso", f.cover, g.cover, 0.0)
    }

    @Test fun iPuntiRestanoScrittiNelGlb() {
        val b = body(); val fc = face(b); val (m, _) = fit(b, fc, photo(person())); val mesh = Mesh(FloatArray(b.v.size) { when (it % 3) { 0 -> m!!.v[it]; 1 -> -m!!.v[it + 1]; else -> m!!.v[it - 1] } * 1000 }, f, col)
        val now = face(Body(FloatArray(b.v.size) { m!!.v[it] * 1000 }, f, col, b.nor, b.from)); val card = FaceShape.card(now, m, "")
        val r = LayeredEyes.Result(mesh, BooleanArray(mesh.tCount), emptyList(), 0, false, 0, emptyList(), shaped = listOf(m!!.note), cards = listOf(card)); assertTrue(r.note, r.note!!.startsWith("Fisionomia corretta"))
        val out = File.createTempFile("viso", ".glb"); LayeredGlb.write(r, out, "Prova", encode = { byteArrayOf(0) }); val d = out.readBytes(); val n = ByteBuffer.wrap(d).order(ByteOrder.LITTLE_ENDIAN).getInt(12)
        val c = JSONObject(String(d, 20, n)).getJSONArray("scenes").getJSONObject(0).getJSONObject("extras").getJSONArray("foto3d_viso").getJSONObject(0); val p = c.getJSONObject("punti")
        assertEquals("punti", 25, p.length()); assertEquals("misure", 12, c.getJSONObject("misure").length()); assertEquals("prima, dopo e foto", 3, c.getJSONObject("prima_dopo_foto").getJSONArray("viso").length())
        for (k in listOf("menton", "zygion destro", "pronasale")) { val q = p.getJSONArray(k); val i = at[FaceShape.POINTS.getValue(k.substringBefore(' '))[0]] * 3; for (a in 0..2) assertEquals("$k sulla pelle, in metri", m.v[i + a].toDouble(), q.getDouble(a), 2e-6) }
        out.delete()
    }
}
