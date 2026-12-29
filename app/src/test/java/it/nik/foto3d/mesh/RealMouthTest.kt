package it.nik.foto3d.mesh

import it.nik.foto3d.engine.Gltf
import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/** La bocca vera sul telefono, senza motori e senza MediaPipe: la testa è quella dell'app, i punti del viso sono i suoi, la foto è disegnata qui (come server/prova/prova_bocca.py). */
class RealMouthTest {
    private val mold = MouthMold.read(File("src/main/assets/bocca/bocca.bin").readBytes())
    private val I = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

    /** La testa dell'app infittita, con la bocca impastata: un rigonfio liscio e una fascia rosa. mm, Z in su. */
    private val b = File("src/main/assets/testa/testa.bin").readBytes()
    private val p = DoubleArray(478 * 3) { Double.NaN }
    private val cx: Double; private val cy: Double; private val cz: Double; private val W: Double; private val wide: Double
    private val mesh: Mesh

    init {
        val bb = ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN); val n = bb.getInt(4); val h = JSONObject(String(b, 8, n)); val nv = h.getInt("n"); val nt = h.getInt("t")
        var pos = FloatArray(nv * 3) { bb.getFloat(8 + n + it * 4) }; var idx = IntArray(nt * 3) { bb.getInt(8 + n + nv * 12 + it * 4) }; val lm = h.getJSONArray("landmarks")
        for (i in 0 until lm.length()) { val a = lm.getJSONArray(i); val q = a.getInt(1) * 3; val k = a.getInt(0) * 3; p[k] = pos[q].toDouble(); p[k + 1] = pos[q + 2].toDouble(); p[k + 2] = -pos[q + 1].toDouble() }
        cx = (p[61 * 3] + p[291 * 3]) / 2; cy = (p[61 * 3 + 1] + p[291 * 3 + 1]) / 2; cz = (p[61 * 3 + 2] + p[291 * 3 + 2]) / 2; W = hypot(p[61 * 3] - p[291 * 3], p[61 * 3 + 1] - p[291 * 3 + 1]); wide = abs(p[454 * 3] - p[234 * 3])
        for (k in 0 until 478) if (!p[k * 3].isFinite()) { p[k * 3] = cx + (k % 21 - 10) * .11 * W; p[k * 3 + 1] = cy + (k / 21 - 11) * .10 * W; p[k * 3 + 2] = cz - .1 * W }        // MediaPipe li dà tutti
        repeat(2) {
            val vs = FloatList(pos.size * 4); for (x in pos) vs.add(x); val mid = HashMap<Long, Int>(); val f = IntList(idx.size * 4)
            fun half(a: Int, c: Int): Int = mid.getOrPut(minOf(a, c).toLong() shl 32 or maxOf(a, c).toLong()) { for (q in 0..2) vs.add((vs[a * 3 + q] + vs[c * 3 + q]) / 2); vs.size / 3 - 1 }
            for (t in 0 until idx.size / 3) { val a = idx[t * 3]; val c = idx[t * 3 + 1]; val d = idx[t * 3 + 2]; val x = half(a, c); val y = half(c, d); val z = half(d, a); for (q in intArrayOf(a, x, z, x, c, y, z, y, d, x, y, z)) f.add(q) }
            pos = vs.toArray(); idx = f.toArray()
        }
        // la lastra che chiude la fessura delle labbra della testa, bombata
        val vs = FloatList(pos.size); val fs = IntList(idx.size); for (x in pos) vs.add(x); for (x in idx) fs.add(x); val m = 60; val base = pos.size / 3
        for (j in 0..m) for (i in 0..m) { val u = 2.0 * i / m - 1; val v = 2.0 * j / m - 1; val r = sqrt(max(0.0, 1 - u * u * .8 - v * v * .8)); vs.add((cx + u * .60 * W).toFloat()); vs.add((-(cz + (.14 * r - .03) * W)).toFloat()); vs.add((cy + v * .34 * W).toFloat()) }
        for (j in 0 until m) for (i in 0 until m) { val a = base + j * (m + 1) + i; for (q in intArrayOf(a, a + 1, a + m + 2, a, a + m + 2, a + m + 1)) fs.add(q) }
        pos = vs.toArray(); val nn = pos.size / 3
        mesh = Mesh(pos, fs.toArray(), FloatArray(nn * 3) { val k = it / 3 * 3; val lip = abs(pos[k + 2] - cy) < .12 * W && abs(pos[k] - cx) < .45 * W && -pos[k + 1] > cz - .3 * W; (if (lip) floatArrayOf(.86f, .52f, .52f) else floatArrayOf(.78f, .58f, .48f))[it % 3] })
    }

    /** I punti di una bocca chiusa o aperta di [gap] larghezze, attorno agli angoli della testa. */
    private fun mouth(gap: Double): DoubleArray {
        val q = p.copyOf(); val cup = doubleArrayOf(0.0, .42, .72, .93, 1.0, .90, 1.0, .93, .72, .42, 0.0)
        for (k in 0..10) { val x = k / 5.0 - 1; val arc = sqrt(max(0.0, 1 - x * x))
            for ((t, y, l) in listOf(Triple(MouthFit.EDGE[0], .17 * cup[k] + gap / 2 * arc, .5), Triple(MouthFit.EDGE[1], -.19 * arc - gap / 2 * arc, .5), Triple(MouthFit.LINE[0], gap / 2 * arc, .44), Triple(MouthFit.LINE[1], -gap / 2 * arc, .44))) {
                q[t[k] * 3] = cx + x * l * W; q[t[k] * 3 + 1] = cy + y * W; q[t[k] * 3 + 2] = cz + .16 * W * arc } }
        return q
    }

    /** Una foto disegnata: pelle, labbra di un colore preciso, denti avorio. Torna i punti in pixel e l'immagine. */
    private fun photo(q: DoubleArray, lips: Int = 0x964A48, teeth: Int = 0xECE2CC): Pair<FloatArray, Pixels> {
        val k = 1000 / wide; val f = FloatArray(q.size) { when (it % 3) { 0 -> 600 + (q[it] - cx) * k; 1 -> 700 - (q[it] - cy) * k; else -> -(q[it] - cz) * k }.toFloat() }; val px = IntArray(1200 * 1200) { 0xFFC7947A.toInt() }
        fun fill(t: Array<IntArray>, c: Int) { val o = DoubleArray(40); for (i in 0..10) for (a in 0..1) o[i * 2 + a] = f[t[0][i] * 3 + a].toDouble(); for (i in 0..8) for (a in 0..1) o[22 + i * 2 + a] = f[t[1][9 - i] * 3 + a].toDouble()
            for (y in 0 until 1200) for (x in 0 until 1200) if (EyeParts.inside(o, x.toDouble(), y.toDouble())) px[y * 1200 + x] = (255 shl 24) or c }
        fill(MouthFit.EDGE, lips); if (f[14 * 3 + 1] - f[13 * 3 + 1] > 4) fill(MouthFit.LINE, teeth)
        return f to Pixels(1200, 1200, px)
    }

    private fun run(q: DoubleArray, ph: Pair<FloatArray, Pixels>?, expect: DoubleArray = q) =
        LayeredEyes.onFaces(mesh, LayeredEyes.body(mesh), listOf(EyeFaces.Face(I, q, wide, doubleArrayOf(0.0, 0.0), expect)), ph?.second, listOfNotNull(ph?.first), { emptyList() }, null, { _, _ -> }, mold, false)

    private fun sound(r: LayeredEyes.Result) = assertTrue("nessun numero sbagliato", r.pieces.all { x -> x.v.all { it.isFinite() } && x.nor.all { it.isFinite() } && x.f.all { it in 0 until x.v.size / 3 } && (x.uv?.all { it in -1e-4f..1.0001f } ?: true) })

    @Test fun loStampoELoStessoDelPc() {
        assertArrayEquals("assets/bocca/bocca.bin è una copia di server/bocca.bin", File("../server/bocca.bin").readBytes(), File("src/main/assets/bocca/bocca.bin").readBytes())
        assertEquals(5.07, mold.wide, .02); assertEquals(28, mold.part.max()); assertEquals("quadrilateri delle labbra", 26944, mold.face.tris.size / 6); assertEquals(.602, mold.tall, .001)
        // suddividere non deve spostare le labbra
        val P = mold.face.fine(DoubleArray(mold.P.size) { mold.P[it].toDouble() }, 3); val off = mold.rings.maxOf { i -> sqrt((0..2).sumOf { c -> val d = P[i * 3 + c] - mold.P[i * 3 + c]; d * d }) }
        assertTrue("sulle labbra i punti si spostano di $off cm", off < .03)
    }

    @Test fun chiusaCiSonoSoloLeLabbraColColoreDellaFoto() {
        val q = mouth(0.0); val r = run(q, photo(q)); assertEquals(r.report.toString(), 1, r.mouths); assertEquals(listOf("Labbra"), r.pieces.map { it.name }.filter { it != "Pelle attorno" }); assertTrue(r.note!!, "denti" !in r.note!!); sound(r)
        val l = r.pieces[0]; val t = l.mat.tex!!
        // il labbro di sotto, al centro
        val near = (0 until l.v.size / 3).sortedBy { hypot(l.v[it * 3] - cx, l.v[it * 3 + 1] - (cy - .10 * W)) + (if (l.v[it * 3 + 2] < cz - .05 * W) 1e9 else 0.0) }.take(40)
        for ((c, want) in listOf(16 to 150, 8 to 74, 0 to 72)) { val got = Fields.median(near.map { i -> ((t.argb[(l.uv!![i * 2 + 1] * (t.h - 1)).toInt() * t.w + (l.uv!![i * 2] * (t.w - 1)).toInt()] shr c) and 255).toDouble() }.toDoubleArray()); assertEquals("colore del labbro", want.toDouble(), got, 34.0) }
        fun high(y: Double) = (0 until l.v.size / 3).filter { abs(l.v[it * 3] - cx) < .02 * W && abs(l.v[it * 3 + 1] - cy - y * W) < .015 * W }.maxOf { l.v[it * 3 + 2] }
        assertTrue("di profilo ci sono due labbra e la rima in mezzo", minOf(high(.08), high(-.09)) > high(0.0) + .015 * W)
        // scritto e riletto come una superficie sola, il modello è quello di prima
        val f = File.createTempFile("bocca", ".glb"); LayeredGlb.write(r, f, "Prova", encode = { byteArrayOf(0xFF.toByte(), 0xD8.toByte(), it.w.toByte()) }); val back = Gltf.read(f.readBytes(), { null }); f.delete()
        assertEquals("tutti i triangoli del motore ci sono ancora", mesh.tCount, back.tCount); assertTrue("la pelle vecchia sotto quella nuova è tolta", r.gone.count { it } > 500)
    }

    @Test fun apertaHaDentiCheNonBucanoLeLabbra() {
        val q = mouth(.26); val r = run(q, photo(q)); assertEquals(r.report.toString(), 1, r.mouths); assertEquals(setOf("Labbra", "Denti", "Gengive", "Lingua", "Fondo"), r.pieces.map { it.name }.toSet() - "Pelle attorno"); assertTrue(r.note!!, "denti" in r.note!!); sound(r)
        val lips = r.pieces.first { it.name == "Labbra" }; val n = 300; val st = 1.4 * W / n; val x0 = cx - .7 * W; val y0 = cy - .7 * W; val none = FloatArray(0)
        val front = Body(lips.v, lips.f, none, none, IntArray(0)).front(lips.v, null, x0, y0, st, n); val gap = DoubleArray(40)
        for (i in 0..10) for (c in 0..1) gap[i * 2 + c] = q[MouthFit.LINE[0][i] * 3 + c]; for (i in 0..8) for (c in 0..1) gap[22 + i * 2 + c] = q[MouthFit.LINE[1][9 - i] * 3 + c]
        for (name in listOf("Denti", "Gengive", "Lingua")) { val v = r.pieces.first { it.name == name }.v; var out = 0; var seen = 0
            for (i in 0 until v.size / 3) { val x = v[i * 3].toDouble(); val y = v[i * 3 + 1].toDouble(); if (EyeParts.inside(gap, x, y)) { seen++; continue }
                val a = ((x - x0) / st + .5).toInt(); val b = ((y - y0) / st + .5).toInt(); if (a !in 0 until n || b !in 0 until n || !front.seen(b * n + a)) continue; if (v[i * 3 + 2] > front.z[b * n + a] + .004 * W) out++ }
            assertTrue("$name: $out punti bucano le labbra", out <= 3); if (name == "Denti") assertTrue("i denti si vedono dall'apertura ($seen)", seen > 200) }
    }

    @Test fun copertaRestaCom_era() {
        val q = mouth(0.0)
        val flowers = run(q, photo(q, lips = 0x7FA060)); assertEquals("fiori nella foto", 0, flowers.mouths); assertTrue(flowers.report.toString(), flowers.report.any { "coperta nella foto" in it })
        val behind = q.copyOf(); for (i in MouthFit.ALL) behind[i * 3 + 2] -= .5 * W          // il viso direbbe che la bocca sta molto più indietro: davanti c'è una mano
        val hand = run(q, null, behind); assertEquals("una mano davanti", 0, hand.mouths); assertTrue(hand.gone.none { it })
    }

    @Test fun senzaFotoValgonoIColoriDelModello() { val r = run(mouth(0.0), null); assertEquals(r.report.toString(), 1, r.mouths); sound(r); assertTrue(r.report.toString(), r.report.any { "colori del modello" in it }) }

    @Test fun inDueOgnunoHaIlSuoViso() {
        // due visi uguali di forma: a dire chi è chi è il posto. E un terzo che nella foto non c'è
        val q = mouth(0.0); val f = photo(q).first
        fun moved(dx: Double) = DoubleArray(q.size) { q[it] + (if (it % 3 == 0) dx else 0.0) }
        fun shot(dx: Float) = FloatArray(f.size) { f[it] + (if (it % 3 == 0) dx else 0f) }
        fun face(dx: Double) = moved(dx).let { EyeFaces.Face(I, it, wide, doubleArrayOf(0.0, 0.0), it) }
        val left = shot(0f); val right = shot(1500f); val m = EyeFaces.match(listOf(face(1.5 * wide), face(0.0), face(9 * wide)), listOf(left, right))
        assertTrue("quello di destra è quello di destra", m[0].photo!!.px === right); assertTrue(m[1].photo!!.px === left); assertTrue("il terzo non c'è", m[2].extra && m[2].photo == null && !m[0].extra)
    }

    /**
     * Lei china la testa, lui è mezzo nascosto dai fiori (i suoi punti nella foto sono approssimati), e accanto c'è una macchia che somiglia alla foto più di lui, al
     * posto giusto ma girata da un'altra parte. Gli stessi numeri in server/prova/prova_bocca.py.
     */
    @Test fun inDueConLaTestaChinaEUnVisoFinto() {
        val q = mouth(0.0); val f = photo(q).first; val mid = DoubleArray(3) { c -> (0 until 468).sumOf { q[it * 3 + c] } / 468 }; val k = 1000 / wide
        fun turn(g: Double, roll: Boolean) = Math.toRadians(g).let { if (roll) doubleArrayOf(cos(it), sin(it), 0.0, -sin(it), cos(it), 0.0, 0.0, 0.0, 1.0) else doubleArrayOf(cos(it), 0.0, sin(it), 0.0, 1.0, 0.0, -sin(it), 0.0, cos(it)) }
        fun wave(y: Double, n: Double) = .35 * n * sin(y / 60)         // quanto sono approssimati, in pixel
        /** Un viso del modello col centro in [c] (larghezze di viso), i punti nel sistema della sua testa, approssimati di [n]. */
        fun face(R: DoubleArray, c: DoubleArray, n: Double = 0.0): EyeFaces.Face {
            val p = DoubleArray(q.size) { i -> val a = i % 3; q[i] - mid[a] + (0..2).sumOf { R[a * 3 + it] * c[it] } * wide + (if (a == 2) wave(-(q[i - 1] - mid[1]) * k, -1000 * n) / k else 0.0) }
            return EyeFaces.Face(R, p, wide, doubleArrayOf(0.0, 0.0), p)
        }
        val cx0 = (0 until 468).sumOf { f[it * 3].toDouble() } / 468; val cy0 = (0 until 468).sumOf { f[it * 3 + 1].toDouble() } / 468; val g = Math.toRadians(50.0); val far = 1.5 * EyeFaces.span(f)
        val her = FloatArray(f.size) { val i = it / 3 * 3; val x = f[i] - cx0; val y = f[i + 1] - cy0; when (it % 3) { 0 -> cx0 + x * cos(g) - y * sin(g); 1 -> cy0 + x * sin(g) + y * cos(g); else -> f[it].toDouble() }.toFloat() }
        val him = FloatArray(f.size) { when (it % 3) { 0 -> f[it] + far; 1 -> f[it].toDouble(); else -> f[it] + wave(f[it - 1] - cy0, 1000.0) }.toFloat() }
        val m = EyeFaces.match(listOf(face(turn(95.0, false), doubleArrayOf(1.5, 0.0, 1.64), .5), face(turn(-50.0, true), doubleArrayOf(0.0, 0.0, 0.0)), face(I, doubleArrayOf(1.5, 0.0, 0.0))), listOf(her, him))
        assertTrue("lei è lei", m[1].photo?.px === her); assertTrue("lui è lui, anche se i suoi punti sono approssimati", m[2].photo?.px === him); assertTrue("il viso finto non è nessuno", m[0].photo == null && m[0].extra)
    }
}
