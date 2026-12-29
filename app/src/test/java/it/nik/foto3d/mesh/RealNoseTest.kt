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
import kotlin.math.acos
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/** Il naso vero sul telefono, senza motori e senza MediaPipe: la testa è quella dell'app col naso impastato, la foto è disegnata qui (come server/prova/prova_naso.py). */
class RealNoseTest {
    private val mold = NoseMold.read(File("src/main/assets/naso/naso.bin").readBytes())
    private val lips by lazy { MouthMold.read(File("src/main/assets/bocca/bocca.bin").readBytes()) }
    private val I = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    private val p = DoubleArray(478 * 3) { Double.NaN }
    private val cx: Double; private val cy: Double; private val cz: Double; private val L: Double; private val wide: Double
    private val mesh: Mesh

    init {        // mm, Z in su: il davanti è −Y
        val b = File("src/main/assets/testa/testa.bin").readBytes(); val bb = ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN); val n = bb.getInt(4); val h = JSONObject(String(b, 8, n)); val nv = h.getInt("n"); val nt = h.getInt("t")
        var pos = FloatArray(nv * 3) { bb.getFloat(8 + n + it * 4) }; var idx = IntArray(nt * 3) { bb.getInt(8 + n + nv * 12 + it * 4) }; val lm = h.getJSONArray("landmarks")
        for (i in 0 until lm.length()) { val a = lm.getJSONArray(i); val q = a.getInt(1) * 3; val k = a.getInt(0) * 3; p[k] = pos[q].toDouble(); p[k + 1] = pos[q + 2].toDouble(); p[k + 2] = -pos[q + 1].toDouble() }
        L = hypot(p[129 * 3] - p[358 * 3], p[129 * 3 + 1] - p[358 * 3 + 1]); cx = p[2 * 3]; cy = p[2 * 3 + 1]; cz = p[2 * 3 + 2]; wide = abs(p[454 * 3] - p[234 * 3])
        repeat(2) {
            val vs = FloatList(pos.size * 4); for (x in pos) vs.add(x); val mid = HashMap<Long, Int>(); val f = IntList(idx.size * 4)
            fun half(a: Int, c: Int): Int = mid.getOrPut(minOf(a, c).toLong() shl 32 or maxOf(a, c).toLong()) { for (q in 0..2) vs.add((vs[a * 3 + q] + vs[c * 3 + q]) / 2); vs.size / 3 - 1 }
            for (t in 0 until idx.size / 3) { val a = idx[t * 3]; val c = idx[t * 3 + 1]; val d = idx[t * 3 + 2]; val x = half(a, c); val y = half(c, d); val z = half(d, a); for (q in intArrayOf(a, x, z, x, c, y, z, y, d, x, y, z)) f.add(q) }
            pos = vs.toArray(); idx = f.toArray()
        }
        // il naso impastato: la fessura fra narici e labbro è piena, le narici sono dipinte
        for (i in 0 until pos.size / 3) { val z = -pos[i * 3 + 1]; if (z < cz - .45 * L) continue; val d = hypot((pos[i * 3] - cx) / (.62 * L), (pos[i * 3 + 2] - cy - .12 * L) / (.34 * L)); if (d < 1) pos[i * 3 + 1] = -max(z.toDouble(), cz + .05 * L + .20 * L * sqrt(1 - d * d)).toFloat() }
        mesh = Mesh(pos, idx, FloatArray(pos.size) { val k = it / 3 * 3; val hole = (-1..1 step 2).any { l -> hypot((pos[k] - cx - l * .24 * L) / .13, (pos[k + 2] - cy - .10 * L) / .08) < L }; (if (hole) floatArrayOf(.20f, .10f, .08f) else floatArrayOf(.78f, .58f, .48f))[it % 3] })
        for (i in 0 until 468) if (!p[i * 3].isFinite()) { p[i * 3] = cx + (i % 21 - 10) * .16 * L; p[i * 3 + 1] = cy + (i / 21 - 11) * .16 * L; p[i * 3 + 2] = front(p[i * 3], p[i * 3 + 1], .12) ?: (cz - .5 * L) }        // MediaPipe li dà tutti
        for (i in 468 until 478) for (c in 0..2) p[i * 3 + c] = p[33 * 3 + c]
    }

    /** La quota della testa vista di fronte, attorno a un punto. */
    private fun front(x: Double, y: Double, r: Double): Double? { val a = mesh.pos; var z = -1e9; for (i in 0 until a.size / 3) if (-a[i * 3 + 1] > cz - .45 * L && hypot(a[i * 3] - x, a[i * 3 + 2] - y) < r * L) z = max(z, -a[i * 3 + 1].toDouble()); return if (z > -1e8) z else null }

    /** I punti del naso dello stampo messi su quella testa, con le ali larghe [big]. */
    private fun nose(big: Double = 1.0): DoubleArray {
        val q = p.copyOf(); val k = L / mold.wide; val base = mold.lm.indexOf(NoseFit.BASE); fun at(j: Int, c: Int) = mold.mark(j) { mold.P[it * 3 + c].toDouble() }
        for ((j, i) in mold.lm.withIndex()) { q[i * 3] = cx + (at(j, 0) - at(base, 0)) * k * big; q[i * 3 + 1] = cy + (at(j, 1) - at(base, 1)) * k; q[i * 3 + 2] = front(q[i * 3], q[i * 3 + 1], .05) ?: (cz + (at(j, 2) - at(base, 2)) * k) }
        return q
    }

    /** Una foto disegnata: pelle, due narici scure (quella di destra di chi guarda più alta di [lift]), labbra; [over] = il colore di quello che copre il naso;
     *  [shut] = le narici non si vedono; [dim] = mezzo viso all'ombra, più arancio, col bordo netto lungo il dorso. */
    private fun photo(q: DoubleArray, lift: Double = 0.0, over: Int? = null, shut: Boolean = false, dim: Boolean = false): Pair<FloatArray, Pixels> {
        val k = 1000 / wide; val f = FloatArray(q.size) { when (it % 3) { 0 -> 600 + (q[it] - cx) * k; 1 -> 640 - (q[it] - cy) * k; else -> -(q[it] - cz) * k }.toFloat() }; val px = IntArray(1200 * 1200) { 0xFFC7947A.toInt() }
        val o = DoubleArray(40); for (i in 0..10) for (a in 0..1) o[i * 2 + a] = f[MouthFit.EDGE[0][i] * 3 + a].toDouble(); for (i in 0..8) for (a in 0..1) o[22 + i * 2 + a] = f[MouthFit.EDGE[1][9 - i] * 3 + a].toDouble()
        for (y in 0 until 1200) for (x in 0 until 1200) { val i = y * 1200 + x; if (y > 600 && EyeParts.inside(o, x.toDouble(), y.toDouble())) px[i] = 0xFF964A48.toInt()
            if (!shut) for (l in -1..1 step 2) if (hypot((x - 600 - l * .24 * L * k) / (.115 * L * k), (y - 640 + (.10 + if (l > 0) lift else 0.0) * L * k) / (.070 * L * k)) < 1) px[i] = 0xFF26100E.toInt()
            if (dim && x >= 600) { var c = 255; for ((s, m) in listOf(16 to .42f, 8 to .26f, 0 to .17f)) c = (c shl 8) or (toScreen(toLight(((px[i] shr s) and 255) / 255f) * m) * 255 + .5f).toInt(); px[i] = c }
            if (over != null && y > 640 - .95 * L * k && y < 1000) px[i] = over }
        return f to Pixels(1200, 1200, px)
    }

    private fun run(q: DoubleArray, ph: Pair<FloatArray, Pixels>?, expect: DoubleArray = q, mouth: MouthMold? = null) =
        LayeredEyes.onFaces(mesh, LayeredEyes.body(mesh), listOf(EyeFaces.Face(I, q, wide, doubleArrayOf(0.0, 0.0), expect)), ph?.second, listOfNotNull(ph?.first), { emptyList() }, null, { _, _ -> }, mouth, false, mold)

    private fun sound(r: LayeredEyes.Result) = assertTrue("nessun numero sbagliato", r.pieces.all { x -> x.v.all { it.isFinite() } && x.nor.all { it.isFinite() } && x.f.all { it in 0 until x.v.size / 3 } && (x.uv?.all { it in -1e-4f..1.0001f } ?: true) })
    private fun texel(n: EyePiece, t: Pixels, i: Int, shift: Int) = ((t.argb[(n.uv!![i * 2 + 1] * (t.h - 1)).toInt() * t.w + (n.uv!![i * 2] * (t.w - 1)).toInt()] shr shift) and 255).toDouble()

    @Test fun loStampoELoStessoDelPc() {
        assertArrayEquals("assets/naso/naso.bin è una copia di server/naso.bin", File("../server/naso.bin").readBytes(), File("src/main/assets/naso/naso.bin").readBytes())
        assertEquals(3.9, mold.wide, .05); assertEquals("quadrilateri del naso", 26624, mold.face.tris.size / 6); assertTrue("due narici profonde", (0 until mold.deepF.size).filter { mold.deepF[it] > 1.8 }.map { mold.X[it * 3] > 0 }.toSet().size == 2)
        assertTrue("nello stampo la narice sta dentro alla pelle", (0 until mold.deepF.size).filter { mold.deepF[it] > 1 }.all { mold.wall[it] > .2 })
    }

    @Test fun nariciCaveEColoreDellaFoto() {
        val q = nose(); val r = run(q, photo(q)); assertEquals(r.report.toString(), 1, r.noses); assertTrue(r.note!!, "aperte come nella foto" in r.note!!); sound(r)
        val n = r.pieces.single { it.name == "Naso" }; val t = n.mat.tex!!; val v = n.v; val np = v.size / 3; assertTrue("colore, rilievo dei pori, umido e ombra dentro", n.mat.bump != null && n.mat.wet != null && n.mat.shady)
        val tip = (0 until np).filter { abs(v[it * 3] - cx) < .1 * L }.maxByOrNull { v[it * 3 + 2] }!!; val near = (0 until np).sortedBy { i -> (0..2).sumOf { c -> val d = (v[i * 3 + c] - v[tip * 3 + c]).toDouble(); d * d } }.take(60)
        for ((c, want) in listOf(16 to 199, 8 to 148, 0 to 122)) assertEquals("la punta ha il colore della pelle", want.toDouble(), Fields.median(near.map { texel(n, t, it, c) }.toDoubleArray()), 30.0)
        for (l in -1..1 step 2) { val z = (0 until np).filter { abs(v[it * 3] - cx - l * .25 * L) < .05 * L && abs(v[it * 3 + 1] - cy - .30 * L) < .05 * L }; val deep = z.maxOf { v[it * 3 + 2] } - z.minOf { v[it * 3 + 2] }; assertTrue("la narice è cava: pelle fuori e parete dentro distano ${deep / L} di naso", deep > .25 * L)
            val low = z.sortedBy { v[it * 3 + 2] }.take(20); assertTrue("in fondo è scuro e rosso", Fields.median(low.map { texel(n, t, it, 16) }.toDoubleArray()).let { it < 110 && it >= Fields.median(low.map { i -> texel(n, t, i, 0) }.toDoubleArray()) }) }
        // le narici dipinte dal motore non ci sono più
        val a = mesh.pos; val left = (0 until mesh.tCount).count { s -> !r.gone[s] && run { var x = 0.0; var y = 0.0; var z = 0.0; for (k in 0..2) { val i = mesh.idx[s * 3 + k] * 3; x += a[i] / 3; y += a[i + 2] / 3; z -= a[i + 1] / 3 }; abs(x - cx) < .40 * L && y - cy > 0 && y - cy < .40 * L && z > cz } }; assertEquals("pelle vecchia sotto quella nuova", 0, left)
        // scritto e riletto come una superficie sola, il modello è quello di prima
        val f = File.createTempFile("naso", ".glb"); LayeredGlb.write(r, f, "Prova", encode = { byteArrayOf(0xFF.toByte(), 0xD8.toByte(), it.w.toByte()) }); val d = f.readBytes(); f.delete()
        assertTrue("l'ombra delle narici è nel file", "occlusionTexture" in String(d, 20, ByteBuffer.wrap(d).order(ByteOrder.LITTLE_ENDIAN).getInt(12))); assertEquals("tutti i triangoli del motore ci sono ancora", mesh.tCount, Gltf.read(d, { null }).tCount)
    }

    @Test fun laFotoComanda() {
        fun wide(big: Double): Double { val q = nose(big); val r = run(q, photo(q)); assertEquals(r.report.toString(), 1, r.noses); return Regex("largo ([0-9.]+)").find(r.report.first { "naso" in it })!!.groupValues[1].toDouble() }
        assertEquals("un naso più largo del 15% viene più largo", 1.15, wide(1.15) / wide(1.0), .05)
        val q = nose(); fun rim(lift: Double): List<Double> { val n = run(q, photo(q, lift)).pieces.single { it.name == "Naso" }; val o = (0 until n.v.size / 3).filter { texel(n, n.mat.wet!!, it, 16) in 61.0..189.0 }; return listOf(-1, 1).map { l -> o.filter { (n.v[it * 3] - cx) * l > 0 }.map { n.v[it * 3 + 1] }.average() } }          // appena dentro all'orlo
        val a = rim(0.0); val b = rim(.05); assertTrue("una narice più alta nella foto viene più alta (${(b[1] - a[1]) / L})", b[1] - a[1] > .015 * L); assertTrue("l'altra no (${(b[0] - a[0]) / L})", abs(b[0] - a[0]) < .010 * L)
    }

    @Test fun ritrovaDaDoveEStataScattata() {       // testa girata di 18 gradi, un po' china, presa da vicino come un selfie
        val q = nose(); val g = Math.toRadians(18.0); val h = .12; val Z = 9 * L; val ry = doubleArrayOf(cos(g), 0.0, sin(g), 0.0, 1.0, 0.0, -sin(g), 0.0, cos(g)); val rx = doubleArrayOf(1.0, 0.0, 0.0, 0.0, cos(h), -sin(h), 0.0, sin(h), cos(h))
        val R = DoubleArray(9) { i -> (0..2).sumOf { rx[i / 3 * 3 + it] * ry[it * 3 + i % 3] } }; val k = 1000 / wide; val c = doubleArrayOf(cx, cy, cz)
        val f = FloatArray(q.size) { i -> val s = i / 3 * 3; val x = DoubleArray(3) { r -> (0..2).sumOf { R[r * 3 + it] * (q[s + it] - c[it]) } }; val d = 1 - x[2] / Z; when (i % 3) { 0 -> 600 + x[0] * k / d; 1 -> 640 - x[1] * k / d; else -> -x[2] * k }.toFloat() }
        val cam = RealNose.Camera(q, f, L); val e = mold.lm.map { val m = cam.model(f[it * 3].toDouble(), f[it * 3 + 1].toDouble(), q[it * 3 + 2]); hypot(m[0] - q[it * 3], m[1] - q[it * 3 + 1]) / L }; assertTrue("i punti tornano a posto (${e.max()})", Fields.percentile(e.toDoubleArray(), 95.0) < .01)
        val mid = DoubleArray(3) { a -> Fields.median((0 until 468).map { q[it * 3 + a] }.toDoubleArray()) }; val to = DoubleArray(3) { c[it] + Z * R[6 + it] - mid[it] }; val l = sqrt(to.sumOf { it * it }); val bad = Math.toDegrees(acos((0..2).sumOf { cam.look[it] * to[it] / l }.coerceIn(-1.0, 1.0))); assertTrue("il punto di vista si ritrova ($bad gradi)", bad < 2.5)
    }

    @Test fun lOmbraDellaFotoNonFinisceSullaPelle() {
        val q = nose(); val n = run(q, photo(q, dim = true)).pieces.single { it.name == "Naso" }; val t = n.mat.tex!!
        val (a, b) = listOf(-1, 1).map { l -> val z = (0 until n.v.size / 3).filter { abs(n.v[it * 3] - cx - l * .25 * L) < .06 * L && abs(n.v[it * 3 + 1] - cy - .55 * L) < .08 * L }; listOf(16, 8, 0).map { s -> Fields.median(z.map { texel(n, t, it, s) }.toDoubleArray()) } }
        for (c in 0..2) { assertEquals("mezzo naso all'ombra: la pelle è una sola ($a e $b)", a[c], b[c], 14.0); assertEquals("ed è quella giusta", doubleArrayOf(199.0, 148.0, 122.0)[c], b[c], 32.0) }
    }

    @Test fun laPuntaCopreLeNarici() {
        val q = nose(); fun tall(r: LayeredEyes.Result): Double { val n = r.pieces.single { it.name == "Naso" }; val o = (0 until n.v.size / 3).filter { texel(n, n.mat.wet!!, it, 16) in 61.0..189.0 && n.v[it * 3] < cx }.map { n.v[it * 3 + 1] }; return (o.max() - o.min()) / L }
        val shut = run(q, photo(q, shut = true)); assertTrue(shut.report.toString(), shut.report.any { "coperta/coperta" in it }); val a = tall(run(q, photo(q))); val b = tall(shut); assertTrue("si chiudono ($a → $b di naso)", b < .75 * a)
    }

    @Test fun iTriangoliGrandiSiTaglianoLungoIlBordo() {
        val v = floatArrayOf(-1f, -1f, 0f, 1f, -1f, 0f, 1f, 1f, 0f, -1f, 1f, 0f); val b = Body(v, intArrayOf(0, 1, 2, 0, 2, 3), FloatArray(12) { .5f }, FloatArray(12) { if (it % 3 == 2) 1f else 0f }, intArrayOf(0, 1)); val gone = BooleanArray(2)
        val cut = LayeredEyes.Cut(b, v, intArrayOf(0, 1), .1, { x, y -> hypot(x, y) / .5 * .93 }) { _, _, _ -> true }; val p = LayeredEyes.trim(b, v, gone, listOf(cut), "Pelle attorno")!!; assertTrue("i due di prima sono tolti", gone.all { it } && cut.gone.isEmpty())
        var area = 0.0; for (t in 0 until p.f.size / 3) { val i = t * 9; area += abs((p.v[i + 3] - p.v[i]) * (p.v[i + 7] - p.v[i + 1]) - (p.v[i + 6] - p.v[i]) * (p.v[i + 4] - p.v[i + 1])) / 2.0 }
        assertEquals("resta tutto quello fuori dal buco tondo", 4 - Math.PI / 4, area, .02); assertTrue((0 until p.v.size / 3).all { hypot(p.v[it * 3], p.v[it * 3 + 1]) > .49 })
    }

    /** I motori del telefono a volte fanno una rampa dal labbro alla punta del naso. Gli stessi numeri in server/prova/prova_naso.py. */
    @Test fun laRampaSottoAlNasoSiRaddrizza() {
        val q = DoubleArray(478 * 3) { Double.NaN }; fun put(i: Int, x: Double, y: Double) { q[i * 3] = x; q[i * 3 + 1] = y; q[i * 3 + 2] = 0.0 }
        put(129, -.5, .1); put(358, .5, .1); for ((i, x) in listOf(98 to -.3, 97 to -.12, 2 to 0.0, 326 to .12, 327 to .3)) put(i, x, 0.0)
        val lip = DoubleArray(18) { if (it % 2 == 0) (it / 2 - 4) * .2 else -.5 }; val n = 101; val st = .02
        fun flat(ramp: Double): Pair<FloatArray, FloatArray> { val z = FloatArray(n * n) { max(0.0, (it / n * st - 1 + .5) * ramp).toFloat() }; val off = RealNose.straighten(z, n, -1.0, -1.0, st, lip, q); return z to off }
        val (z, off) = flat(1.0); fun at(a: FloatArray, x: Double, y: Double) = a[((y + 1) / st).roundToInt() * n + ((x + 1) / st).roundToInt()].toDouble()
        assertEquals("sotto al naso la pelle sta poco più avanti dell'orlo del labbro", .12, at(z, 0.0, -.1), .001); assertEquals("quello che manca è quello che si è tolto", .28, at(off, 0.0, -.1), .001)
        assertEquals("ai lati si sfuma", .2947, at(z, .5, -.1), .001); assertEquals("la guancia non si tocca", .4, at(z, .7, -.1), 1e-6); assertEquals("sopra alla base c'è il naso: non si tocca", .6, at(z, 0.0, .1), 1e-6)
        assertTrue("dove non c'è rampa non si toglie niente", flat(.1).second.all { it == 0f })
    }

    @Test fun iBaffiArrivanoFinoAlNaso() {
        val q = nose(); val lipTop = q[1] ; val m = Mesh(mesh.pos, mesh.idx, mesh.col!!.copyOf()); val dark = floatArrayOf(.20f, .15f, .12f)
        for (i in 0 until m.pos.size / 3) { val y = (m.pos[i * 3 + 2] - cy) / L; if (abs(m.pos[i * 3] - cx) < .62 * L && y < -.02 && y > -.75 && -m.pos[i * 3 + 1] > cz - .6 * L) for (c in 0..2) m.col!![i * 3 + c] = dark[c] }
        fun under(x: Mesh): Double { val n = LayeredEyes.onFaces(x, LayeredEyes.body(x), listOf(EyeFaces.Face(I, q, wide, doubleArrayOf(0.0, 0.0), q)), photo(q).second, listOf(photo(q).first), { emptyList() }, null, { _, _ -> }, null, false, mold).pieces.single { it.name == "Naso" }
            return Fields.median((0 until n.v.size / 3).filter { abs(n.v[it * 3] - cx) < .15 * L && n.v[it * 3 + 1] < cy - .06 * L && n.v[it * 3 + 1] > cy - .16 * L }.map { texel(n, n.mat.tex!!, it, 8) }.toDoubleArray()) }
        val bare = under(mesh); val hairy = under(m); assertTrue("sotto al naso il colore è quello dei baffi ($bare → $hairy)", hairy < .62 * bare && lipTop.isFinite())
    }

    @Test fun quandoNonSiDeve() {
        val q = nose(); val mask = run(q, photo(q, over = 0xFF96B0CD.toInt())); assertEquals("mascherina nella foto", 0, mask.noses); assertTrue(mask.report.toString(), mask.report.any { "coperto nella foto" in it })
        val behind = q.copyOf(); for (i in intArrayOf(129, 358, 203, 423, 142, 371, 126, 355, 36, 266, 209, 429)) behind[i * 3 + 2] -= .5 * L; val hand = run(q, null, behind); assertEquals("una mano davanti", 0, hand.noses); assertTrue(hand.gone.none { it })
        val rnd = java.util.Random(3); val odd = q.copyOf(); for (i in mold.lm) { odd[i * 3] = cx + rnd.nextGaussian() * .5 * L; odd[i * 3 + 1] = cy + rnd.nextGaussian() * .5 * L }; assertEquals("non è un naso di persona", 0, run(odd, null).noses)
        val plain = run(q, null); assertEquals(plain.report.toString(), 1, plain.noses); sound(plain); assertTrue(plain.report.toString(), plain.report.any { "stampo/stampo, colori del modello" in it })
    }

    @Test fun conLaBoccaOgnunoHaLaSuaPelle() {
        val q = nose(); val r = run(q, photo(q), mouth = lips); assertEquals(r.report.toString(), 1, r.noses); assertEquals(r.report.toString(), 1, r.mouths); sound(r); assertTrue(r.note!!, r.note!!.indexOf("Naso") < r.note!!.indexOf("Bocca"))
        val n = r.pieces.first { it.name == "Naso" }; val m = r.pieces.first { it.name == "Labbra" }.v; val side = 300; val st = 1.8 * L / side; val x0 = cx - .9 * L; val y0 = cy - .6 * L; val none = FloatArray(0); val front = Body(n.v, n.f, none, none, IntArray(0)).front(n.v, null, x0, y0, st, side)
        val over = (0 until m.size / 3).count { i -> val a = ((m[i * 3] - x0) / st + .5).toInt(); val b = ((m[i * 3 + 1] - y0) / st + .5).toInt(); a in 0 until side && b in 0 until side && front.seen(b * side + a) && m[i * 3 + 2] > front.z[b * side + a] + .02 * L }; assertTrue("la pelle della bocca non passa sopra a quella del naso ($over punti)", over < .01 * m.size / 3)
    }
}
