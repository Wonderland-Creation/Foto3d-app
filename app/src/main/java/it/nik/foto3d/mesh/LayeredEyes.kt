package it.nik.foto3d.mesh

import it.nik.foto3d.mesh.EyeFaces.BROW
import it.nik.foto3d.mesh.EyeFaces.BROW_LOW
import it.nik.foto3d.mesh.EyeFaces.DOWN
import it.nik.foto3d.mesh.EyeFaces.IRIS
import it.nik.foto3d.mesh.EyeFaces.UP
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Occhi, naso ([RealNose]) e bocca ([RealMouth]) veri su un modello a colori: il motore li dipinge su una superficie impastata, qui si rifanno a strati (iride incassata, pupilla, cornea
 * trasparente, lacrima), con ciglia e sopracciglia a peli e, se c'è, gli occhiali di vetro. Tutto sul telefono, senza rete. Sul PC lo stesso lavoro lo fa
 * server/occhi.py. Occhi chiusi o coperti da qualcosa che non è una lente restano com'erano; il modello da stampare non si tocca mai.
 */
object LayeredEyes {
    private val SIDE = arrayOf("destro", "sinistro")
    private const val LENS_MIN = .42       // quanta luce passa almeno: dietro lenti nerissime gli occhi ci sono lo stesso, e si devono vedere
    internal const val SKIN_ROUGH = .85f
    private const val LENS_ALPHA = .30f    // quanto la lente copre il vetro della cornea che ha dietro

    /** [mesh] = il modello di prima (mm, Z in su); [gone] = i suoi triangoli da non mostrare; [pieces] = i pezzi nuovi (mm, Y in su). */
    class Result(val mesh: Mesh, val gone: BooleanArray, val pieces: List<EyePiece>, val eyes: Int, val glasses: Boolean, val brows: Int, val report: List<String>,
                 val mouths: Int = 0, val teeth: Boolean = false, val noses: Int = 0, val nostrils: Boolean = false) {
        val changed get() = eyes > 0 || glasses || mouths > 0 || noses > 0
        val note get() = if (!changed) null else listOfNotNull(
            if (eyes > 0) "Occhi rifatti a strati ($eyes): iride, cornea, ciglia" + (if (brows > 0) ", sopracciglia a peli" else "") else null,
            if (glasses) "Occhiali: le lenti sono di vetro e sotto ci sono gli occhi" else null,
            if (noses > 0) "Naso rifatto" + (if (noses > 1) " ($noses)" else "") + ": punta, ali e narici cave" + (if (nostrils) ", aperte come nella foto" else "") else null,
            if (mouths > 0) "Bocca rifatta" + (if (mouths > 1) " ($mouths)" else "") + ": labbra" + (if (teeth) ", denti, gengive e lingua" else "") else null).joinToString(". ")
    }

    private var mold: MouthMold? = null
    @Synchronized internal fun mold(read: () -> ByteArray) = mold ?: MouthMold.read(read()).also { mold = it }
    private var noseMold: NoseMold? = null
    @Synchronized internal fun noseMold(read: () -> ByteArray) = noseMold ?: NoseMold.read(read()).also { noseMold = it }

    /**
     * [photo] = la foto principale; [find] = i visi di un'immagine, 478 punti in pixel; [sharp] = i colori della foto per punti del modello in mm (punti,
     * colori di base → colori), se si hanno: la pelle nuova viene più nitida. [mouth] = legge lo stampo della bocca (assets/bocca/bocca.bin); null = la bocca
     * resta com'è; [nose] lo stesso per il naso (assets/naso/naso.bin). [eyes] = false: gli occhi restano com'erano.
     */
    fun build(mesh: Mesh, photo: Pixels?, find: (Pixels) -> List<FloatArray>, sharp: ((FloatArray, FloatArray) -> FloatArray)? = null,
              mouth: (() -> ByteArray)? = null, eyes: Boolean = true, nose: (() -> ByteArray)? = null, progress: (String, Float) -> Unit = { _, _ -> }): Result {
        val none = { why: String -> Result(mesh, BooleanArray(mesh.tCount), emptyList(), 0, false, 0, listOf(why)) }
        if (mesh.col == null) return none("modello senza colori")
        val whole = body(mesh)
        val sh: ((FloatArray, FloatArray) -> FloatArray)? = sharp?.let { f -> { p, c -> f(FloatArray(p.size) { when (it % 3) { 0 -> p[it]; 1 -> -p[it + 1]; else -> p[it - 1] } }, c) } }
        val what = if (eyes) "Occhi" else "Viso"
        progress("$what: guardo la foto…", .02f)
        val seen = if (photo == null) emptyList() else EyeFaces.search(photo, intArrayOf(2, 3), find)
        if (photo != null && seen.isEmpty()) return none("nessun viso nella foto")
        progress("$what: cerco i visi sul modello…", .15f)
        val faces = EyeFaces.onModel(whole, find)
        if (faces.isEmpty()) return none("nessun viso sul modello")
        return onFaces(mesh, whole, faces, photo, seen, find, sh, progress, mouth?.let { mold(it) }, eyes, nose?.let { noseMold(it) })
    }

    internal fun body(mesh: Mesh): Body {
        fun yUp(a: FloatArray) = FloatArray(a.size) { when (it % 3) { 0 -> a[it]; 1 -> a[it + 1]; else -> -a[it - 1] } }        // davanti −Y → +Z
        return Body(yUp(mesh.pos), mesh.idx, mesh.col!!, yUp(mesh.normals()), IntArray(mesh.tCount) { it })
    }

    /** Dai visi già trovati: [faces] sul modello, [seen] nella foto. */
    internal fun onFaces(mesh: Mesh, whole: Body, faces: List<EyeFaces.Face>, photo: Pixels?, seen: List<FloatArray>, find: (Pixels) -> List<FloatArray>,
                         sh: ((FloatArray, FloatArray) -> FloatArray)?, progress: (String, Float) -> Unit, mold: MouthMold? = null, withEyes: Boolean = true, noseMold: NoseMold? = null): Result {
        val gone = BooleanArray(mesh.tCount); val out = ArrayList<EyePiece>(); val rep = ArrayList<String>(); var eyes = 0; var brows = 0; var glasses = false; var mouths = 0; var teeth = false; var noses = 0; var nostrils = false
        val cornea = EyeMaterial("Cornea", rough = .03f, glass = 1.376f); val tearMat = EyeMaterial("Lacrima", rough = .05f, glass = 1.336f)
        val hole = EyeMaterial("Pupilla", .002f, .002f, .002f, rough = 1f, dark = true)
        val who = EyeFaces.match(faces, seen)
        for ((nv, fc) in faces.withIndex()) {
            if (who[nv].extra) { rep.add("viso ${nv + 1}: nella foto non c'è"); continue }
            val ph = who[nv].photo; val R = fc.R; var p = fc.p; var b = whole
            val tag = if (faces.size == 1) "" else " ${nv + 1}"
            var zone: RealNose.Zone? = null; val turned = if (mold != null || noseMold != null) whole.turned(R) else FloatArray(0)
            if (noseMold != null) {    // prima della bocca, che poi si ferma dove comincia lui
                progress("Naso: viso ${nv + 1} di ${faces.size}…", .40f + .5f * nv / faces.size)
                val (made, why) = try { RealNose.build(noseMold, whole, turned, fc, photo, ph, sh, BooleanArray(2) { fc.ahead[it] > EyeGlasses.AHEAD }, tag, nv.toLong()) } catch (x: OutOfMemoryError) { null to "memoria piena" } catch (x: RuntimeException) { null to "non riuscito ($x)" }
                if (made != null) { out.add(made.piece); for (t in made.gone) gone[t] = true; zone = made.zone; noses++; if (made.seen) nostrils = true }
                rep.add("naso$tag: ${made?.note ?: why}")
            }
            if (mold != null) {        // un guaio con la bocca non deve costare gli occhi
                progress("Bocca: viso ${nv + 1} di ${faces.size}…", .45f + .5f * nv / faces.size)
                val (made, why) = try { RealMouth.build(mold, whole, turned, fc, photo, ph, sh, tag, nv.toLong(), zone) } catch (x: OutOfMemoryError) { null to "memoria piena" } catch (x: RuntimeException) { null to "non riuscita ($x)" }
                if (made != null) { out.addAll(made.pieces); for (t in made.gone) gone[t] = true; mouths++; if (made.open > 0) teeth = true }
                rep.add("bocca$tag: ${made?.note ?: why}")
            }
            if (!withEyes) continue
            progress("Occhi: viso ${nv + 1} di ${faces.size}…", .55f + .4f * nv / faces.size)
            fun world(v: DoubleArray) = FloatArray(v.size).also { o -> for (k in 0 until v.size / 3) { val q = EyeFaces.back(R, v[k * 3], v[k * 3 + 1], v[k * 3 + 2]); for (c in 0..2) o[k * 3 + c] = q[c].toFloat() } }
            fun turnBack(n: FloatArray) = world(DoubleArray(n.size) { n[it].toDouble() })
            fun piece(name: String, s: Solid, m: EyeMaterial, nor: FloatArray? = null, center: DoubleArray? = null, on: EyePiece? = null): EyePiece {
                val v = world(s.v)
                val sh1 = s.shade?.let { t -> FloatArray(t.size * 3) { t[it / 3] } }
                return EyePiece(name + tag, v, s.f, nor?.let(::turnBack) ?: Body.normals(v, s.f), m, s.uv, sh1, center?.let { world(it) }, on).also { out.add(it) }
            }
            // ---- occhiali: si toglie la lente, sotto si lavora come su un viso scoperto, poi si rimette di vetro
            val lens = arrayOfNulls<EyeGlasses.Lens>(2); val covered = BooleanArray(2); val trust = booleanArrayOf(true, true)
            var w = b.turned(R)
            for (l in 0..1) if (fc.ahead[l] > EyeGlasses.AHEAD) { lens[l] = EyeGlasses.find(b, w, fc.expect, l, photo, ph); covered[l] = lens[l] == null }
            var hidden = BooleanArray(b.tris)
            val worn = lens.filterNotNull()
            if (worn.isNotEmpty()) {
                val off = BooleanArray(b.tris); val mask = BooleanArray(b.tris)
                for (x in worn) { for (t in x.gone) off[t] = true; for (t in x.all) mask[t] = true }
                for (t in off.indices) if (off[t]) gone[t] = true
                b = b.without(off, worn.map { Body.Surface(world(it.skin.v), it.skin.f, it.skinCol) })
                hidden = BooleanArray(b.tris) { b.from[it] < mask.size && mask[b.from[it]] }
                w = b.turned(R); p = p.copyOf()
                val c = DoubleArray(2) { q -> Fields.median(DoubleArray(p.size / 3) { p[it * 3 + q] }.filter { it.isFinite() }.toDoubleArray()) }
                val v = b.view(R, c[0], c[1], 1.7 * fc.wide, 1100)
                val q = find(v.im).firstOrNull()?.let { v.lift(it) }
                for (l in 0..1) {        // gli occhi che il motore ha fatto sotto; se non ce ne sono, dove li mette la forma del viso
                    val x = lens[l] ?: continue
                    val k = UP[l] + DOWN[l] + IntArray(5) { IRIS[l] + it } + BROW[l] + BROW_LOW[l]
                    fun mean(a: DoubleArray, c: Int) = k.sumOf { a[it * 3 + c] } / k.size
                    val from = if (x.under && q != null && EyeFaces.finite(q, *k) && hypot(mean(q, 0) - mean(fc.expect, 0), mean(q, 1) - mean(fc.expect, 1)) < .4 * x.L) q else fc.expect
                    for (i in k) for (c1 in 0..2) p[i * 3 + c1] = from[i * 3 + c1]
                    trust[l] = ph != null && (x.light == null || x.light.average() >= .35)      // dietro una lente scura dalla foto non si legge né il colore né la forma
                }
            }
            val tones = Array(2) { if (photo != null && ph != null && trust[it]) EyeParts.tones(photo, ph.px, it) else EyeParts.Tones(null, null, null) }
            // i due occhi hanno lo stesso colore: quello che si vede meglio vale per tutti e due
            fun med(a: List<DoubleArray>) = DoubleArray(3) { c -> Fields.median(DoubleArray(a.size) { a[it][c] }) }
            val irises = tones.mapNotNull { it.iris }; val whites = tones.mapNotNull { it.white }; val hairs = tones.mapNotNull { it.hair }
            val white = if (whites.isEmpty()) .62 else Fields.median(whites.toDoubleArray())
            val iris = if (irises.isEmpty()) doubleArrayOf(.24, .16, .11) else med(irises).let { c -> val k = if (whites.isEmpty()) 1.0 else (.62 / white).coerceIn(1.0, 1.4); DoubleArray(3) { c[it] * k } }   // nella foto l'occhio è all'ombra
            val hair = if (hairs.isEmpty()) null else med(hairs)
            val extra = BooleanArray(b.tris)           // triangoli da togliere, nella numerazione di b
            val lids = arrayOfNulls<Lid>(2)
            for (l in 0..1) {
                val e = EyeParts.shape(p, if (trust[l]) ph else null, l)
                if (!e.ok || e.L <= .08 * fc.wide) { rep.add("${SIDE[l]}$tag: non si vede"); continue }
                if (covered[l]) { rep.add("${SIDE[l]}$tag: coperto, ma non da una lente"); continue }
                val z = (UP[l] + DOWN[l]).map { p[it * 3 + 2] }.filter { it.isFinite() }.toDoubleArray()
                if (z.isEmpty()) { rep.add("${SIDE[l]}$tag: non si vede"); continue }
                val tri = around(b, w, hidden, e.cx - 1.1 * e.L, e.cy - 1.1 * e.L, e.cx + 1.1 * e.L, e.cy + 1.1 * e.L, Fields.median(z) - 2.5 * e.L)
                val (g, why) = EyeParts.lid(b, w, tri, l, e, z, sh, R)
                if (g == null) { rep.add("${SIDE[l]}$tag: $why"); continue }
                // la pelle vecchia che sta sotto quella nuova
                for (t in tri) {
                    fun mid(c: Int) = ((w[b.f[t * 3] * 3 + c] + w[b.f[t * 3 + 1] * 3 + c] + w[b.f[t * 3 + 2] * 3 + c]) / 3).toDouble()
                    val x = mid(0); val y = mid(1)
                    val i = ((x - g.x0) / g.step + .5).toInt().coerceIn(0, g.n - 1); val j = ((y - g.y0) / g.step + .5).toInt().coerceIn(0, g.n - 1); val k = j * g.n + i
                    if (g.s[k] < .27f && abs(mid(2) - g.z[k]) < .55 * g.L && abs(x - e.cx) < .95 * g.L && abs(y - e.cy) < .95 * g.L) extra[t] = true
                }
                lids[l] = g
                rep.add("${SIDE[l]}$tag: apertura %.3f".format(java.util.Locale.ROOT, g.open))
            }
            for (t in extra.indices) if (extra[t] && b.from[t] < gone.size) gone[b.from[t]] = true
            val (g0, g1) = lids[0] to lids[1]
            if (g0 != null && g1 != null) {      // guardano tutti e due dalla stessa parte: misurati uno alla volta uscivano un po' divergenti
                val d = arrayOf(g0, g1).map { g -> DoubleArray(2) { (g.look[it] - g.o[it]) / g.R } }
                for ((g, k) in listOf(g0 to 0, g1 to 1)) g.look = DoubleArray(2) { g.o[it] + g.R * (d[k][it] * .15 + (d[0][it] + d[1][it]) / 2 * .85) }
            }
            var next = whole.tris                      // da qui in poi i numeri sono delle pelli rifatte sotto le lenti
            for (l in 0..1) {
                val x = lens[l] ?: continue
                val nt = x.skin.f.size / 3; val keep = BooleanArray(nt) { true }
                for (t in extra.indices) if (extra[t] && b.from[t] in next until next + nt) keep[b.from[t] - next] = false
                next += nt
                val f = (0 until nt).filter { keep[it] }.flatMap { listOf(x.skin.f[it * 3], x.skin.f[it * 3 + 1], x.skin.f[it * 3 + 2]) }.toIntArray()
                val v = world(x.skin.v); val side = SIDE[l] + tag
                fun lit(c: FloatArray) = FloatArray(c.size) { toLight(c[it]) }
                out.add(EyePiece("Pelle sotto la lente $side", v, f, Body.normals(v, x.skin.f), EyeMaterial("Pelle sotto le lenti", rough = SKIN_ROUGH, twoSided = true), col = lit(x.skinCol)))
                if (x.cut.f.isNotEmpty()) out.add(EyePiece("Montatura $side", x.cut.v, x.cut.f, Body.normals(x.cut.v, x.cut.f), EyeMaterial("Montatura", rough = .6f, twoSided = true), col = lit(x.cut.col)))
                piece("Cerchio ${SIDE[l]}", x.rim, EyeMaterial("Cerchio", toLight(x.tone[0].toFloat()), toLight(x.tone[1].toFloat()), toLight(x.tone[2].toFloat()), rough = .35f))
                val raw = DoubleArray(3) { max(x.light?.get(it) ?: .5, .06) }; val k = max(1.0, LENS_MIN / raw.average()); val t = FloatArray(3) { min(1.0, raw[it] * k).toFloat() }
                piece("Lente ${SIDE[l]}", x.glass, EyeMaterial("Vetro degli occhiali", t[0], t[1], t[2], alpha = LENS_ALPHA, rough = .02f, glass = 1.5f, shine = .35f), x.glassNor)
                glasses = true
                rep.add("lente $side: luce %.2f %.2f %.2f, pelle %s".format(java.util.Locale.ROOT, t[0], t[1], t[2], if (x.under) "del motore" else "rifatta"))
            }
            if (g0 == null && g1 == null) continue
            // niente riflessi suoi sul bulbo: li fa la cornea che ha davanti, e due volte l'iride scura usciva velata di grigio
            val ballMat = EyeMaterial("Bulbo", rough = .9f, tex = EyeParts.ballSkin(iris, (white / .62).coerceIn(.70, 1.0), nv + 1L), shine = 0f)
            fun dark(k: Double, lo: Double, hi: Double, d: DoubleArray) = FloatArray(3) { toLight(((hair ?: d)[it] * k).coerceIn(lo, hi).toFloat()) }
            val lc = dark(.60, .012, .16, doubleArrayOf(.12, .09, .07)); val bc = dark(.55, .015, .40, doubleArrayOf(.17, .12, .09))
            val lashMat = EyeMaterial("Ciglia", lc[0], lc[1], lc[2], rough = .55f); val browMat = EyeMaterial("Sopracciglia", bc[0], bc[1], bc[2], rough = .75f)
            for (l in 0..1) {
                val g = lids[l] ?: continue; val side = SIDE[l]
                progress("Occhi: ${if (l == 0) "occhio destro" else "occhio sinistro"}…", .5f + .45f * (nv + l / 2f) / faces.size)
                val (skin, nor, im) = EyeParts.lidMesh(g)
                piece("Palpebre $side", skin, EyeMaterial("Pelle occhi", rough = SKIN_ROUGH, tex = im, twoSided = true), nor)
                val (ball, pupil, corn, tear) = EyeParts.ball(g)
                val main = piece("Occhio $side", ball!!, ballMat, center = g.o)
                piece("Pupilla $side", pupil!!, hole, on = main); piece("Cornea $side", corn!!, cornea, on = main)
                if (tear != null) piece("Lacrima $side", tear, tearMat)
                val k = BROW[l] + BROW_LOW[l]
                if (EyeFaces.finite(p, *k)) {
                    val zb = Fields.median(BROW[l].map { p[it * 3 + 2] }.toDoubleArray()) - 2 * g.L; val a = .6 * g.L
                    val tri = around(b, w, hidden, k.minOf { p[it * 3] } - a, k.minOf { p[it * 3 + 1] } - a, k.maxOf { p[it * 3] } + a, k.maxOf { p[it * 3 + 1] } + a, zb)
                    val (hairs1, why) = EyeParts.brow(b, w, tri, p, l, g.L, g.C, nv * 2L + l)
                    if (hairs1 != null) { piece("Sopracciglio $side", hairs1, browMat); brows++ } else rep.add("sopracciglio $side$tag: $why")
                }
                piece("Ciglia $side", EyeParts.lashes(g, nv * 2L + l), lashMat)
                eyes++
            }
        }
        progress("Finito", 1f)
        return Result(mesh, gone, out, eyes, glasses, brows, rep, mouths, teeth, noses, nostrils)
    }

    /** I triangoli davanti a un riquadro, senza quelli [hidden]. */
    internal fun around(b: Body, w: FloatArray, hidden: BooleanArray, x0: Double, y0: Double, x1: Double, y1: Double, z0: Double): IntArray {
        val o = IntList(1 shl 14)
        for (t in 0 until b.tris) {
            if (hidden[t]) continue
            val a = b.f[t * 3] * 3; val c = b.f[t * 3 + 1] * 3; val d = b.f[t * 3 + 2] * 3
            if (max(w[a], max(w[c], w[d])) > x0 && min(w[a], min(w[c], w[d])) < x1 && max(w[a + 1], max(w[c + 1], w[d + 1])) > y0 &&
                min(w[a + 1], min(w[c + 1], w[d + 1])) < y1 && max(w[a + 2], max(w[c + 2], w[d + 2])) > z0) o.add(t)
        }
        return o.toArray()
    }
}
