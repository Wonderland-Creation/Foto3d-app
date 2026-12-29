package it.nik.foto3d.mesh

import it.nik.foto3d.engine.Gltf
import it.nik.foto3d.scan.ScanExport
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Occhi a strati sul telefono, senza motori e senza MediaPipe: la testa è quella dell'app e i punti del viso sono i suoi (come server/prova/prova_occhi.py).
 */
class LayeredEyesTest {
    private class Head(val v: ArrayList<Float>, val f: ArrayList<Int>, val c: ArrayList<Float>, val p: DoubleArray, val eye: List<DoubleArray>, val L: Double, val wide: Double) {
        fun mesh() = Mesh(v.toFloatArray(), f.toIntArray(), c.toFloatArray())
        fun face(ahead: Double = 0.0, q: DoubleArray = p) = EyeFaces.Face(doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), q, wide, doubleArrayOf(ahead, ahead), q)
    }

    /** La testa dell'app infittita, con due sfere al posto degli occhi (salvo [plain]) e le sopracciglia dipinte. Vertici in mm con Z in su. */
    private fun head(plain: Boolean = false): Head {
        val b = File("src/main/assets/testa/testa.bin").readBytes(); val bb = ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN)
        val n = bb.getInt(4); val h = JSONObject(String(b, 8, n)); val nv = h.getInt("n"); val nt = h.getInt("t")
        var pos = FloatArray(nv * 3) { bb.getFloat(8 + n + it * 4) }; var idx = IntArray(nt * 3) { bb.getInt(8 + n + nv * 12 + it * 4) }
        val p = DoubleArray(478 * 3) { Double.NaN }; val lm = h.getJSONArray("landmarks")
        fun put(k: Int, x: Double, y: Double, z: Double) { p[k * 3] = x; p[k * 3 + 1] = y; p[k * 3 + 2] = z }
        for (i in 0 until lm.length()) { val a = lm.getJSONArray(i); val q = a.getInt(1) * 3; put(a.getInt(0), pos[q].toDouble(), pos[q + 2].toDouble(), -pos[q + 1].toDouble()) }       // Y in su
        // il lato sinistro ha meno punti: si specchia; quelli che mancano stanno a metà fra i vicini
        for (tab in listOf(EyeFaces.UP, EyeFaces.DOWN, EyeFaces.BROW, EyeFaces.BROW_LOW)) {
            for (i in tab[0].indices) if (p[tab[0][i] * 3].isFinite()) put(tab[1][i], -p[tab[0][i] * 3], p[tab[0][i] * 3 + 1], p[tab[0][i] * 3 + 2])
            for (l in 0..1) { val k = tab[l].indices.filter { p[tab[l][it] * 3].isFinite() }.map { it.toDouble() }.toDoubleArray()
                val got = Array(3) { c -> DoubleArray(k.size) { p[tab[l][k[it].toInt()] * 3 + c] } }
                for (i in tab[l].indices) put(tab[l][i], Fields.interp(i.toDouble(), k, got[0]), Fields.interp(i.toDouble(), k, got[1]), Fields.interp(i.toDouble(), k, got[2])) }
        }
        val eye = (0..1).map { l -> DoubleArray(3) { c -> (EyeFaces.UP[l] + EyeFaces.DOWN[l]).sumOf { p[it * 3 + c] } / 18 } }
        for (l in 0..1) { val c = eye[l]; val i = EyeFaces.IRIS[l]; put(i, c[0], c[1], c[2]); for (q in 0..3) put(i + 1 + q, c[0] + 5.6 * cos(q * PI / 2), c[1] + 5.6 * sin(q * PI / 2), c[2]) }
        repeat(2) {        // ogni triangolo in quattro
            val vs = FloatList(pos.size * 4); for (x in pos) vs.add(x); val mid = HashMap<Long, Int>(); val f = IntList(idx.size * 4)
            fun half(a: Int, c: Int): Int = mid.getOrPut(minOf(a, c).toLong() shl 32 or maxOf(a, c).toLong()) { for (q in 0..2) vs.add((vs[a * 3 + q] + vs[c * 3 + q]) / 2); vs.size / 3 - 1 }
            for (t in 0 until idx.size / 3) { val a = idx[t * 3]; val c = idx[t * 3 + 1]; val d = idx[t * 3 + 2]; val x = half(a, c); val y = half(c, d); val z = half(d, a)
                for (q in intArrayOf(a, x, z, x, c, y, z, y, d, x, y, z)) f.add(q) }
            pos = vs.toArray(); idx = f.toArray()
        }
        val v = ArrayList(pos.toList()); val f = ArrayList(idx.toList())
        if (!plain) for (c in eye) sphere(v, f, 48) { x, y, z -> floatArrayOf((c[0] + 12.3 * x).toFloat(), -(126.5 + 12.3 * z).toFloat(), (c[1] + 12.3 * y).toFloat()) }
        val col = ArrayList<Float>()
        val brow = (0..1).flatMap { l -> (0 until 60).map { i -> val k = i / 59.0 * 4; val a = minOf(3, k.toInt()); val u = k - a
            DoubleArray(2) { c -> val q = { j: Int -> (p[EyeFaces.BROW[l][j] * 3 + c] + p[EyeFaces.BROW_LOW[l][j] * 3 + c]) / 2 }; q(a) * (1 - u) + q(a + 1) * u } } }
        for (i in 0 until v.size / 3) {
            val hair = -v[i * 3 + 1] > 60 && brow.any { hypot(it[0] - v[i * 3], it[1] - v[i * 3 + 2]) < 4.5 }
            col.addAll(if (hair) listOf(.16f, .11f, .08f) else listOf(.78f, .58f, .48f))
        }
        val L = hypot(p[33 * 3] - p[133 * 3], p[33 * 3 + 1] - p[133 * 3 + 1])
        return Head(v, f, col, p, eye, L, abs(p[454 * 3] - p[234 * 3]))
    }

    private fun sphere(v: ArrayList<Float>, f: ArrayList<Int>, n: Int, at: (Double, Double, Double) -> FloatArray) {
        val b = v.size / 3
        for (i in 0..n) for (j in 0 until 2 * n) { val a = PI * i / n; val c = PI * j / n; for (q in at(sin(a) * cos(c), sin(a) * sin(c), cos(a))) v.add(q) }
        for (i in 0 until n) for (j in 0 until 2 * n) { val a = b + i * 2 * n + j; val c = b + i * 2 * n + (j + 1) % (2 * n)
            for (q in intArrayOf(a, a + 2 * n, c, c, a + 2 * n, c + 2 * n)) f.add(q) }
    }

    private fun run(h: Head, ahead: Double = 0.0, p: DoubleArray = h.p, photo: Pair<FloatArray, Pixels>? = null): LayeredEyes.Result {
        val m = h.mesh()
        return LayeredEyes.onFaces(m, LayeredEyes.body(m), listOf(h.face(ahead, p)), photo?.second, listOfNotNull(photo?.first), { emptyList() }, null, { _, _ -> })
    }

    /** Il pezzo di una parte più vicino a un occhio. */
    private fun near(r: LayeredEyes.Result, name: String, c: DoubleArray) = r.pieces.filter { it.name.startsWith(name) }.minByOrNull { p -> abs((0 until p.v.size / 3).sumOf { p.v[it * 3].toDouble() } / (p.v.size / 3) - c[0]) }!!

    private fun encode(p: Pixels) = byteArrayOf(0xFF.toByte(), 0xD8.toByte(), p.w.toByte())

    /** Scritto e riletto come una superficie sola, il modello è quello di prima. */
    private fun sameAfterGlb(h: Head, r: LayeredEyes.Result) {
        val f = File.createTempFile("occhi", ".glb"); LayeredGlb.write(r, f, "Prova \"testa\"", encode = ::encode)
        val m = h.mesh(); val b = Gltf.read(f.readBytes(), { null }); f.delete()
        assertEquals("tutti i triangoli del motore ci sono ancora", m.tCount, b.tCount)
        fun sum(x: Mesh, k: Float) = DoubleArray(6) { q -> var s = 0.0; for (i in x.idx) s += (if (q < 3) x.pos[i * 3 + q] * k else x.col!![i * 3 + q - 3] * 100f).toDouble(); s / x.idx.size }
        val a = sum(m, 1f); val c = sum(b, 1000f); for (q in 0..5) assertEquals("posizioni e colori di prima ($q)", a[q], c[q], .05)
    }

    @Test fun occhiCigliaESopracciglia() {
        val h = head(); val r = run(h)
        assertEquals(2, r.eyes); assertEquals(2, r.brows); assertFalse(r.glasses)
        for (l in listOf("destro", "sinistro")) for (x in listOf("Palpebre", "Occhio", "Pupilla", "Cornea", "Lacrima", "Ciglia", "Sopracciglio")) assertTrue("$x $l", r.pieces.any { it.name == "$x $l" })
        assertTrue("nessun numero sbagliato", r.pieces.all { p -> p.v.all { it.isFinite() } && p.nor.all { it.isFinite() } && p.f.all { it in 0 until p.v.size / 3 } })
        for (l in 0..1) {
            val c = h.eye[l]; val ball = near(r, "Occhio", c); val skin = near(r, "Palpebre", c); val C = EyeParts.outline(EyeParts.shape(h.p, null, l)); var seen = 0
            // il bulbo sta dietro la pelle dappertutto tranne che nell'apertura
            for (i in 0 until ball.v.size / 3 step 3) {
                val x = ball.v[i * 3].toDouble(); val y = ball.v[i * 3 + 1].toDouble(); var d = 1e9; var z = 0f
                for (k in 0 until skin.v.size / 3) { val e = hypot(skin.v[k * 3] - x, skin.v[k * 3 + 1] - y); if (e < d) { d = e; z = skin.v[k * 3 + 2] } }
                if (d > .02 * h.L || ball.v[i * 3 + 2] <= z + .002 * h.L) continue
                seen++
                val edge = (0 until C.size / 2).minOf { hypot(C[it * 2] - x, C[it * 2 + 1] - y) }
                assertTrue("il bulbo buca la palpebra a ${edge / h.L} occhi dal bordo", EyeParts.inside(C, x, y) || edge < .03 * h.L)
            }
            assertTrue("il bulbo si vede dall'apertura", seen > 20)
            val b = near(r, "Sopracciglio", c)
            assertTrue("le sopracciglia stanno sopra l'occhio", (0 until b.v.size / 3).none { EyeParts.inside(C, b.v[it * 3].toDouble(), b.v[it * 3 + 1].toDouble()) } && (0 until b.v.size / 3).sumOf { b.v[it * 3 + 1].toDouble() } / (b.v.size / 3) > c[1] + .25 * h.L)
        }
        sameAfterGlb(h, r)
    }

    @Test fun occhialiStaccatiDalViso() {
        val h = head()
        for (c in h.eye) { val b = h.v.size / 3
            sphere(h.v, h.f, 40) { x, y, z -> val u = hypot(x, y); val px = c[0] + x * .84 * h.L; val py = c[1] - .12 * h.L + y * .74 * h.L
                floatArrayOf(px.toFloat(), -(plate(px, py, c, h.L) - .015 * h.L + .015 * h.L * (if (z > 0) 1 else -1) * (1 - u.pow(6))).toFloat(), py.toFloat()) }
            repeat(h.v.size / 3 - b) { h.c.addAll(listOf(.02f, .02f, .02f)) } }
        glasses(h, true)
    }

    /** Clean Studio lascia forellini nella lente: dietro si vede la pelle, ma la lente è una sola e intera. */
    @Test fun occhialiColForellini() {
        val h = head()
        for (c in h.eye) { val b = h.v.size / 3; val t0 = h.f.size
            sphere(h.v, h.f, 40) { x, y, z -> val u = hypot(x, y); val px = c[0] + x * .84 * h.L; val py = c[1] - .12 * h.L + y * .74 * h.L
                floatArrayOf(px.toFloat(), -(plate(px, py, c, h.L) - .015 * h.L + .015 * h.L * (if (z > 0) 1 else -1) * (1 - u.pow(6))).toFloat(), py.toFloat()) }
            repeat(h.v.size / 3 - b) { h.c.addAll(listOf(.02f, .02f, .02f)) }
            fun spot(v: Double) = abs(v / .24 - kotlin.math.round(v / .24)) * .24
            val keep = (t0 until h.f.size step 3).filter { t -> val x = (0..2).sumOf { h.v[h.f[t + it] * 3].toDouble() } / 3 - c[0]; val y = (0..2).sumOf { h.v[h.f[t + it] * 3 + 2].toDouble() } / 3 - c[1]; hypot(spot(x / h.L), spot(y / h.L)) > .03 }.flatMap { t -> (0..2).map { h.f[t + it] } }
            assertTrue("i forellini ci sono", keep.size < h.f.size - t0 - 60); while (h.f.size > t0) h.f.removeAt(h.f.size - 1); h.f.addAll(keep) }
        val r = run(h, .24); assertTrue("riconosciuti: ${r.report}", r.glasses); assertEquals(2, r.eyes); assertEquals(r.report.toString(), 2, r.report.count { it.startsWith("lente") })
    }

    /** Una foto disegnata: pelle e due occhi aperti; [glare] = al posto di quello destro il riflesso bianco di una lente. */
    private fun photo(h: Head, q: DoubleArray, glare: Boolean): Pair<FloatArray, Pixels> {
        val k = 1000 / h.wide; val f = FloatArray(q.size) { i -> val x = q[i]; when (i % 3) { 0 -> 600 + x * k; 1 -> 640 - (x - h.eye[0][1]) * k; else -> -(x - h.eye[0][2]) * k }.toFloat() }; val px = IntArray(1200 * 1200) { 0xFFC7947A.toInt() }
        for (l in 0..1) { val o = DoubleArray(32) { i -> val j = i / 2; f[(if (j < 9) EyeFaces.UP[l][j] else EyeFaces.DOWN[l][16 - j]) * 3 + i % 2].toDouble() }; val cx = 600 + h.eye[l][0] * k; val cy = 640 - (h.eye[l][1] - h.eye[0][1]) * k
            for (y in 400 until 900) for (x in 0 until 1200) if (EyeParts.inside(o, x.toDouble(), y.toDouble())) { val d = hypot(x - cx, y - cy) / k; px[y * 1200 + x] = if (l == 0 && glare) 0xFFF4F4F6.toInt() else if (d < 2.2) 0xFF0C0A0A.toInt() else if (d < 5.6) 0xFF5A3A22.toInt() + (x * 7 + y * 13) % 17 * 0x010101 else 0xFF9A928E.toInt() } }
        return f to Pixels(1200, 1200, px)
    }

    /** Dietro agli occhiali il motore a volte fa un bozzo color pelle: se la foto dice che lì c'è un occhio, l'occhio si rifà. Non è una lente. */
    @Test fun occhioGonfioColorPelle() {
        val h = head(plain = true)
        for (c in h.eye) for (i in 0 until h.v.size / 3) { val x = h.v[i * 3].toDouble(); val y = h.v[i * 3 + 2].toDouble()
            if (-h.v[i * 3 + 1] > 60 && hypot((x - c[0]) / (.84 * h.L), (y - c[1] + .12 * h.L) / (.74 * h.L)) < 1) h.v[i * 3 + 1] = -plate(x, y, c, h.L).toFloat() }
        val q = h.p.copyOf(); for (i in 0 until 478) if (!q[i * 3].isFinite()) { q[i * 3] = (i % 21 - 10) * .16 * h.L; q[i * 3 + 1] = h.eye[0][1] - 1.4 * h.L + (i / 21 - 11) * .10 * h.L; q[i * 3 + 2] = h.eye[0][2] }         // MediaPipe li dà tutti
        assertFalse("senza foto non si sa che cosa c'è", run(h, .24, q).changed)
        for (glare in listOf(false, true)) { val r = run(h, .24, q, photo(h, q, glare)); assertEquals("riflesso $glare: ${r.report}", 2, r.eyes); assertFalse("non sono occhiali", r.glasses) }
        val far = run(h, .45, q, photo(h, q, false)); assertEquals("troppo avanti: ${far.report}", 0, far.eyes)
        val d = head(plain = true); for (i in 0 until d.v.size / 3) if (d.eye.any { hypot(it[0] - d.v[i * 3], it[1] - d.v[i * 3 + 2]) < 1.1 * d.L }) for (c in 0..2) d.c[i * 3 + c] = .05f
        val hair = run(d, .24, q, photo(d, q, true)); assertEquals("nero al posto dell'occhio: un riflesso non basta a dire che lì c'è pelle (${hair.report})", 0, hair.eyes)
    }

    @Test fun occhialiTuttUnoColViso() {
        val h = head(plain = true)
        for (c in h.eye) for (i in 0 until h.v.size / 3) {
            val x = h.v[i * 3].toDouble(); val y = h.v[i * 3 + 2].toDouble()
            if (-h.v[i * 3 + 1] > 60 && hypot((x - c[0]) / (.84 * h.L), (y - c[1] + .12 * h.L) / (.74 * h.L)) < 1) { h.v[i * 3 + 1] = -plate(x, y, c, h.L).toFloat(); for (q in 0..2) h.c[i * 3 + q] = .02f }
        }
        glasses(h, false)
    }

    private fun plate(x: Double, y: Double, c: DoubleArray, L: Double) = c[2] + .42 * L - .10 * L * (((x - c[0]) / L).pow(2) + ((y - c[1]) / L).pow(2))

    private fun glasses(h: Head, under: Boolean) {
        val r = run(h, .24)
        assertTrue("riconosciuti: ${r.report}", r.glasses); assertEquals(2, r.eyes)
        assertEquals(2, r.report.count { it.startsWith("lente") && it.endsWith(if (under) "del motore" else "rifatta") })
        val m = h.mesh()
        for (c in h.eye) {
            val lens = near(r, "Lente", c); val corn = near(r, "Cornea", c); val top = (0 until corn.v.size / 3).maxOf { corn.v[it * 3 + 2] }
            assertTrue("l'occhio sta dietro la lente senza toccarla", (0 until lens.v.size / 3).minOf { lens.v[it * 3 + 2] } > top)
            for (t in 0 until m.tCount) if (!r.gone[t]) for (k in 0..2) { val v = m.idx[t * 3 + k] * 3
                assertFalse("davanti all'occhio non resta niente di opaco", hypot(m.pos[v] - c[0], m.pos[v + 2] - c[1]) < .35 * h.L && -m.pos[v + 1] > top + .02 * h.L) }
        }
        sameAfterGlb(h, r)
    }

    @Test fun quandoNonSiDeve() {
        val h = head()
        val shut = h.p.copyOf()
        for (l in 0..1) for (i in 0..8) { val a = EyeFaces.UP[l][i] * 3; val b = EyeFaces.DOWN[l][i] * 3; for (c in 0..2) { val m = (h.p[a + c] + h.p[b + c]) / 2; shut[a + c] = m + (h.p[a + c] - m) * .25; shut[b + c] = m + (h.p[b + c] - m) * .25 } }
        val r = run(h, p = shut)
        assertFalse("gli occhi chiusi restano chiusi", r.changed); assertTrue(r.report.all { "chiuso" in it })
        assertFalse("coperti da qualcosa che non è una lente", run(h, .24).changed)
        val m = h.mesh(); m.col = null
        assertFalse("senza colori non si fa niente", LayeredEyes.build(m, null, { emptyList() }).changed)
        assertFalse("senza visi nemmeno", LayeredEyes.build(h.mesh(), null, { emptyList() }).changed)
    }

    /** I modelli a colori di TRELLIS.2: due pareti sottilissime, vuoti dentro e aperti sotto. Clean Studio li faceva a brandelli. */
    @Test fun ilGuscioSottileDiventaPieno() {
        val v = ArrayList<Float>(); val f = ArrayList<Int>()
        sphere(v, f, 60) { x, y, z -> floatArrayOf((50 * x).toFloat(), (50 * y).toFloat(), (50 * z).toFloat()) }
        val n = v.size / 3; val nt = f.size / 3
        for (i in 0 until n) for (c in 0..2) v.add(v[i * 3 + c] * .996f)
        for (t in 0 until nt) { f.add(f[t * 3] + n); f.add(f[t * 3 + 2] + n); f.add(f[t * 3 + 1] + n) }
        val keep = (0 until f.size / 3).filter { t -> (0..2).all { v[f[t * 3 + it] * 3 + 2] > -40f } }.flatMap { t -> (0..2).map { f[t * 3 + it] } }       // tagliato sotto
        val shell = Mesh(v.toFloatArray(), keep.toIntArray(), FloatArray(v.size) { .5f })
        val r = MeshImprove.run(shell, MeshImprove.Options(res = 96))
        val full = 4 / 3.0 * PI * 125000 - PI * 100 * (150 - 10) / 3
        assertEquals("pieno", 1.0, r.mesh.volume() / full, .06)
        assertTrue("lo dice", r.notes.any { "guscio" in it })
        assertTrue("niente punti neri", r.mesh.col!!.all { it > .4f })
        // un vaso con le pareti vere resta un vaso
        val w = ArrayList<Float>(); val g = ArrayList<Int>()
        sphere(w, g, 60) { x, y, z -> floatArrayOf((50 * x).toFloat(), (50 * y).toFloat(), (50 * z).toFloat()) }
        val k = w.size / 3; val kt = g.size / 3
        for (i in 0 until k) for (c in 0..2) w.add(w[i * 3 + c] * .84f)
        for (t in 0 until kt) { g.add(g[t * 3] + k); g.add(g[t * 3 + 2] + k); g.add(g[t * 3 + 1] + k) }
        val s = MeshImprove.run(Mesh(w.toFloatArray(), g.toIntArray()), MeshImprove.Options(res = 96))
        assertEquals("vuoto dentro", 1.0, s.mesh.volume() / (4 / 3.0 * PI * 125000 * (1 - .84.pow(3))), .06)
    }

    @Test fun iColoriDelGlbTornanoUguali() {
        val m = Mesh(floatArrayOf(0f, 0f, 0f, 10f, 0f, 0f, 0f, 10f, 0f), intArrayOf(0, 1, 2), floatArrayOf(.8f, .5f, .1f, .8f, .5f, .1f, .8f, .5f, .1f))
        val f = File.createTempFile("colori", ".glb"); ScanExport.writeGlb(m, f); val b = Gltf.read(f.readBytes(), { null })
        for (c in 0..2) assertEquals(m.col!![c], b.col!![c], .003f)
        assertNotNull(String(f.readBytes(), Charsets.ISO_8859_1).takeIf { "\"componentType\":5123,\"normalized\":true" in it }); f.delete()
    }
}
