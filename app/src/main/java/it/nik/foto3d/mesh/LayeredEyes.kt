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
 * Occhi, naso ([RealNose]), bocca ([RealMouth]) e orecchie ([RealEar]) veri, capelli e barba a ciocche ([Strands]) su un modello a colori, dopo averne corretto la fisionomia ([FaceShape]): il motore li dipinge su una superficie impastata, qui si rifanno a strati (iride incassata, pupilla, cornea
 * trasparente, lacrima), con ciglia e sopracciglia a peli e, se c'è, gli occhiali di vetro. Tutto sul telefono, senza rete. Sul PC lo stesso lavoro lo fa
 * server/occhi.py. Occhi chiusi o coperti da qualcosa che non è una lente restano com'erano. Il modello da stampare qui non si tocca: quello è lavoro di [PrintFace].
 */
object LayeredEyes {
    private val SIDE = arrayOf("destro", "sinistro")
    private const val LENS_MIN = .42       // quanta luce passa almeno: dietro lenti nerissime gli occhi ci sono lo stesso, e si devono vedere
    internal const val SKIN_ROUGH = .85f
    private const val LENS_ALPHA = .30f    // quanto la lente copre il vetro della cornea che ha dietro

    /** [mesh] = il modello (mm, Z in su), col viso già corretto se si è potuto ([shaped] = cosa è cambiato; [cards] = i punti e le misure di ogni viso); [gone] = i suoi triangoli da non mostrare; [pieces] = i pezzi nuovi (mm, Y in su). */
    class Result(val mesh: Mesh, val gone: BooleanArray, val pieces: List<EyePiece>, val eyes: Int, val glasses: Boolean, val brows: Int, val report: List<String>,
                 val mouths: Int = 0, val teeth: Boolean = false, val noses: Int = 0, val nostrils: Boolean = false, val shaped: List<String> = emptyList(), val cards: List<Map<String, Any?>> = emptyList(),
                 val ears: Int = 0, val hairs: List<String> = emptyList()) {
        val changed get() = eyes > 0 || glasses || mouths > 0 || noses > 0 || shaped.isNotEmpty() || ears > 0 || hairs.isNotEmpty()
        val note get() = if (!changed) null else listOfNotNull(
            if (shaped.isEmpty()) null else if (shaped.size == 1) shaped[0] else "Fisionomia corretta sui punti della foto (${shaped.size} visi)",
            if (eyes > 0) "Occhi rifatti a strati ($eyes): iride, cornea, ciglia" + (if (brows > 0) ", sopracciglia a peli" else "") else null,
            if (glasses) "Occhiali: le lenti sono di vetro e sotto ci sono gli occhi" else null,
            if (noses > 0) "Naso rifatto" + (if (noses > 1) " ($noses)" else "") + ": punta, ali e narici cave" + (if (nostrils) ", aperte come nella foto" else "") else null,
            if (ears > 0) "Orecchie rifatte ($ears): posto e misura dal modello, pieghe di un orecchio medio" else null, if (hairs.isNotEmpty()) hairs.joinToString(", ").replaceFirstChar { it.uppercase() } + " a ciocche" else null,
            if (mouths > 0) "Bocca rifatta" + (if (mouths > 1) " ($mouths)" else "") + ": labbra" + (if (teeth) ", denti, gengive e lingua" else "") else null).joinToString(". ")
    }

    private const val EDGE = .93            // dove finisce la pelle vecchia: lì quella nuova le sta appena sopra

    /**
     * La pelle vecchia che sta sotto a una toppa. [far] = quanto un punto (x, y della testa raddrizzata) è lontano dal centro della toppa: 1 dove finisce;
     * [may] = quali triangoli la riguardano, dal loro centro; [step] = quanto è fine il taglio di quelli a cavallo del bordo.
     */
    internal class Cut(b: Body, w: FloatArray, tri: IntArray, val step: Double, val far: (Double, Double) -> Double, may: (Double, Double, Double) -> Boolean) {
        val gone = ArrayList<Int>(); val near = HashSet<Int>()
        init {
            for (t in tri) {
                var x = 0.0; var y = 0.0; var z = 0.0; var worst = -1e9
                for (k in 0..2) { val i = b.f[t * 3 + k] * 3; x += w[i] / 3.0; y += w[i + 1] / 3.0; z += w[i + 2] / 3.0; worst = max(worst, far(w[i].toDouble(), w[i + 1].toDouble())) }
                if (!may(x, y, z)) continue
                near.add(t); if (far(x, y) < .88 && worst < .94) gone.add(t)
            }
        }
    }

    /**
     * I triangoli grandi a cavallo del bordo di una toppa si tagliano lungo il bordo: interi sbordano sopra alla pelle nuova, tolti lasciano un buco. Segna in
     * [gone] quelli tagliati e torna quel che ne resta, null se non c'è niente. Quelli piccoli (sotto il passo) o restano o se ne vanno.
     */
    internal fun trim(b: Body, w: FloatArray, gone: BooleanArray, cuts: List<Cut>, name: String): EyePiece? {
        val v = FloatList(1 shl 12); val nor = FloatList(1 shl 12); val col = FloatList(1 shl 12); var n = 0
        for (t in cuts.flatMapTo(java.util.TreeSet()) { it.near }) {
            if (gone[t]) continue
            val mine = cuts.filter { t in it.near }; val i0 = b.f[t * 3] * 3; val i1 = b.f[t * 3 + 1] * 3; val i2 = b.f[t * 3 + 2] * 3; val step = mine.minOf { it.step }
            fun len(p: Int, q: Int): Double { val x = (w[p] - w[q]).toDouble(); val y = (w[p + 1] - w[q + 1]).toDouble(); val z = (w[p + 2] - w[q + 2]).toDouble(); return kotlin.math.sqrt(x * x + y * y + z * z) }
            val long = max(len(i0, i1), max(len(i1, i2), len(i2, i0)));             fun e(p: Double, q: Double): Double { val r = 1 - p - q; val x = p * w[i0] + q * w[i1] + r * w[i2]; val y = p * w[i0 + 1] + q * w[i1 + 1] + r * w[i2 + 1]; return mine.minOf { it.far(x, y) } - EDGE }
            if (long < 1.3 * step) { if (e(1 / 3.0, 1 / 3.0) < 0) gone[t] = true; continue }          // uno piccolo sta tutto da una parte: basta il centro
            var hit = false; for (i in 0..6) for (j in 0..6 - i) if (!hit && e(i / 6.0, j / 6.0) < 0) hit = true
            if (!hit) continue
            gone[t] = true
            fun put(p: Double, q: Double) { val r = 1 - p - q; for (c in 0..2) { v.add((p * b.v[i0 + c] + q * b.v[i1 + c] + r * b.v[i2 + c]).toFloat()); nor.add((p * b.nor[i0 + c] + q * b.nor[i1 + c] + r * b.nor[i2 + c]).toFloat()); col.add(toLight((p * b.col[i0 + c] + q * b.col[i1 + c] + r * b.col[i2 + c]).toFloat().coerceIn(0f, 1f))) }; n++ }
            val m = kotlin.math.ceil(long / step).toInt().coerceIn(1, 40); val s = Array(m + 1) { i -> DoubleArray(m + 1 - i) { j -> e(i / m.toDouble(), j / m.toDouble()) } }
            fun piece(i: IntArray, j: IntArray) {              // un pezzetto: intero, niente, o la parte fuori dal bordo
                val x = DoubleArray(3) { s[i[it]][j[it]] }; val up = x.count { it > 0 }; if (up == 0) return
                fun p(k: Int) = i[k] / m.toDouble()
                fun q(k: Int) = j[k] / m.toDouble()
                if (up == 3) { for (k in 0..2) put(p(k), q(k)); return }
                val a = (0..2).first { (x[it] > 0) == (up == 1) }; val c = (a + 1) % 3; val d = (a + 2) % 3                 // l'angolo da solo
                val u = x[a] / (x[a] - x[c]); val z = x[a] / (x[a] - x[d]); val p1 = p(a) + (p(c) - p(a)) * u; val q1 = q(a) + (q(c) - q(a)) * u; val p2 = p(a) + (p(d) - p(a)) * z; val q2 = q(a) + (q(d) - q(a)) * z
                if (up == 1) { put(p(a), q(a)); put(p1, q1); put(p2, q2) } else { put(p1, q1); put(p(c), q(c)); put(p(d), q(d)); put(p1, q1); put(p(d), q(d)); put(p2, q2) }
            }
            for (i in 0 until m) for (j in 0 until m - i) { piece(intArrayOf(i, i + 1, i), intArrayOf(j, j, j + 1)); if (j < m - i - 1) piece(intArrayOf(i + 1, i + 1, i), intArrayOf(j, j + 1, j + 1)) }
        }
        return if (n == 0) null else EyePiece(name, v.toArray(), IntArray(n) { it }, nor.toArray(), EyeMaterial("Pelle attorno", rough = SKIN_ROUGH, twoSided = true), col = col.toArray())
    }

    private var mold: MouthMold? = null
    @Synchronized internal fun mold(read: () -> ByteArray) = mold ?: MouthMold.read(read()).also { mold = it }
    private var noseMold: NoseMold? = null
    @Synchronized internal fun noseMold(read: () -> ByteArray) = noseMold ?: NoseMold.read(read()).also { noseMold = it }

    private var earMold: EarMold? = null
    @Synchronized internal fun earMold(read: () -> ByteArray) = earMold ?: EarMold.read(read()).also { earMold = it }
    private var faceMold: FaceMold? = null
    @Synchronized internal fun faceMold(read: () -> ByteArray) = faceMold ?: FaceMold.read(read()).also { faceMold = it }

    /** Orecchie, capelli e barba: [ears] = legge assets/orecchio/orecchio.bin (null = le orecchie restano com'erano); [hair] = quanto ogni pixel di un'immagine è capelli, 0-1 (null se la
     *  rete non c'è); [grow] = capelli, barba e baffi a ciocche; [head] = legge assets/viso/viso.bin, che dice dove sta un orecchio rispetto al viso. */
    class Around(val ears: (() -> ByteArray)?, val hair: ((Pixels) -> FloatArray?)?, val grow: Boolean, val head: () -> ByteArray)

    /**
     * [photo] = la foto principale; [find] = i visi di un'immagine, 478 punti in pixel; [sharp] = i colori della foto per punti del modello in mm (punti,
     * colori di base → colori), se si hanno: la pelle nuova viene più nitida. [mouth] = legge lo stampo della bocca (assets/bocca/bocca.bin); null = la bocca
     * resta com'è; [nose] lo stesso per il naso (assets/naso/naso.bin); [shape] per la fisionomia (assets/viso/viso.bin). [eyes] = false: gli occhi restano com'erano.
     */
    fun build(mesh: Mesh, photo: Pixels?, find: (Pixels) -> List<FloatArray>, sharp: ((FloatArray, FloatArray) -> FloatArray)? = null,
              mouth: (() -> ByteArray)? = null, eyes: Boolean = true, nose: (() -> ByteArray)? = null, shape: (() -> ByteArray)? = null, around: Around? = null, progress: (String, Float) -> Unit = { _, _ -> }): Result {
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
        val s = reshape(mesh, whole, faces, seen, shape?.let { faceMold(it) }, find, true) { t -> progress(t, .30f) }
        // la foto dà i colori alla pelle dov'era prima che il viso si spostasse
        val from = if (sh == null || s.made.isEmpty()) sh else { p: FloatArray, c: FloatArray -> sh(s.made.foldRight(p) { m, q -> m.source(q) }, c) }
        val r = onFaces(s.mesh, s.whole, s.faces, photo, seen, find, from, progress, mouth?.let { mold(it) }, eyes, nose?.let { noseMold(it) }, around)
        return Result(r.mesh, r.gone, r.pieces, r.eyes, r.glasses, r.brows, s.report + r.report, r.mouths, r.teeth, r.noses, r.nostrils, s.made.map { it.note }, s.cards, r.ears, r.hairs)
    }

    /** Il modello coi visi corretti ([made]), i visi riletti e una scheda per ognuno. */
    internal class Shaped(val mesh: Mesh, val whole: Body, val faces: List<EyeFaces.Face>, val made: List<FaceShape.Made>, val cards: List<Map<String, Any?>>, val report: List<String>)

    /** La fisionomia di ogni viso ([FaceShape]), prima di rifarne i pezzi. [mold] = null: resta quella del motore, ma i punti si scrivono lo stesso. */
    internal fun reshape(mesh: Mesh, whole: Body, faces: List<EyeFaces.Face>, seen: List<FloatArray>, mold: FaceMold?, find: (Pixels) -> List<FloatArray>, painted: Boolean, progress: (String) -> Unit): Shaped {
        val who = EyeFaces.match(faces, seen); val now = faces.toMutableList(); var b = whole; val made = ArrayList<FaceShape.Made>(); val cards = ArrayList<Map<String, Any?>>(); val rep = ArrayList<String>()
        for (nv in faces.indices) {
            if (who[nv].extra) continue
            val ph = who[nv].photo; var m: FaceShape.Made? = null; var why = if (mold == null) "spenta" else "senza foto"
            if (mold != null && ph != null) {
                progress("Fisionomia: viso ${nv + 1} di ${faces.size}…")
                val (x, no) = try { FaceShape.build(mold, b, now[nv], ph.px, find, painted) } catch (e: OutOfMemoryError) { null to "memoria piena" } catch (e: RuntimeException) { null to "non riuscita ($e)" }
                why = no
                if (x != null) {
                    val old = b.v; val nor = b.nor.copyOf(); val a = Body.normals(old, b.f); val c = Body.normals(x.v, b.f)          // le normali girano quanto è girata la superficie
                    for (i in 0 until old.size / 3) if (a[i * 3] != c[i * 3] || a[i * 3 + 1] != c[i * 3 + 1] || a[i * 3 + 2] != c[i * 3 + 2]) { var l = 0f; for (q in 0..2) { nor[i * 3 + q] += c[i * 3 + q] - a[i * 3 + q]; l += nor[i * 3 + q] * nor[i * 3 + q] }; l = kotlin.math.sqrt(l); if (l > 1e-6f) for (q in 0..2) nor[i * 3 + q] /= l }
                    val nb = Body(x.v, b.f, b.col, nor, b.from); val f = now[nv]; val at = EyeFaces.center(f.p).let { EyeFaces.back(f.R, it[0], it[1], it[2]) }; x.move(at, 0)
                    val g = EyeFaces.facing(nb, f.R, at, f.wide, find)
                    if (g == null || !EyeFaces.finite(g.p, 33, 263, 10, 152)) why = "col viso corretto i punti non si ritrovano"
                    else {
                        // chi gli sta accanto si è mosso un filo anche lui
                        fun carried(o: EyeFaces.Face, p: DoubleArray): DoubleArray { val q = DoubleArray(p.size); for (i in 0 until p.size / 3) { val t = EyeFaces.back(o.R, p[i * 3], p[i * 3 + 1], p[i * 3 + 2]); x.move(t, 0); for (r in 0..2) q[i * 3 + r] = o.R[r * 3] * t[0] + o.R[r * 3 + 1] * t[1] + o.R[r * 3 + 2] * t[2] }; return q }
                        for (k in now.indices) now[k] = if (k == nv) EyeFaces.Face(g.R, g.p, g.wide, g.ahead, g.expect, f) else now[k].let { EyeFaces.Face(it.R, carried(it, it.p), it.wide, it.ahead, carried(it, it.expect), it) }
                        b = nb; m = x; made.add(x)
                    }
                }
            }
            cards.add(FaceShape.card(now[nv], m, why)); rep.add("fisionomia${if (faces.size == 1) "" else " ${nv + 1}"}: ${m?.report ?: why}")
        }
        if (made.isEmpty()) return Shaped(mesh, whole, faces, made, cards, rep)
        return Shaped(Mesh(FloatArray(b.v.size) { when (it % 3) { 0 -> b.v[it]; 1 -> -b.v[it + 1]; else -> b.v[it - 1] } }, mesh.idx, mesh.col), b, now, made, cards, rep)       // Y in su → Z in su
    }

    internal fun body(mesh: Mesh): Body {
        fun yUp(a: FloatArray) = FloatArray(a.size) { when (it % 3) { 0 -> a[it]; 1 -> a[it + 1]; else -> -a[it - 1] } }        // davanti −Y → +Z
        return Body(yUp(mesh.pos), mesh.idx, mesh.col!!, yUp(mesh.normals()), IntArray(mesh.tCount) { it })
    }

    /** Dai visi già trovati: [faces] sul modello, [seen] nella foto. */
    internal fun onFaces(mesh: Mesh, whole: Body, faces: List<EyeFaces.Face>, photo: Pixels?, seen: List<FloatArray>, find: (Pixels) -> List<FloatArray>,
                         sh: ((FloatArray, FloatArray) -> FloatArray)?, progress: (String, Float) -> Unit, mold: MouthMold? = null, withEyes: Boolean = true, noseMold: NoseMold? = null, around: Around? = null): Result {
        val gone = BooleanArray(mesh.tCount); val out = ArrayList<EyePiece>(); val rep = ArrayList<String>(); var eyes = 0; var brows = 0; var glasses = false; var mouths = 0; var teeth = false; var noses = 0; var nostrils = false; var ears = 0; val hairs = ArrayList<String>(); val trims = ArrayList<() -> EyePiece?>()
        val cornea = EyeMaterial("Cornea", rough = .03f, glass = 1.376f); val tearMat = EyeMaterial("Lacrima", rough = .05f, glass = 1.336f)
        val hole = EyeMaterial("Pupilla", .002f, .002f, .002f, rough = 1f, dark = true)
        val who = EyeFaces.match(faces, seen)
        for ((nv, fc) in faces.withIndex()) {
            if (who[nv].extra) { rep.add("viso ${nv + 1}: nella foto non c'è"); continue }
            val ph = who[nv].photo; val R = fc.R; var p = fc.p; var b = whole
            val tag = if (faces.size == 1) "" else " ${nv + 1}"
            var zone: RealNose.Zone? = null; val cuts = ArrayList<Cut>(); val turned = if (mold != null || noseMold != null || around != null) whole.turned(R) else FloatArray(0)
            if (noseMold != null) {    // prima della bocca, che poi si ferma dove comincia lui
                progress("Naso: viso ${nv + 1} di ${faces.size}…", .40f + .5f * nv / faces.size)
                val (made, why) = try { RealNose.build(noseMold, whole, turned, fc, photo, ph, sh, BooleanArray(2) { fc.ahead[it] > EyeGlasses.AHEAD }, tag, nv.toLong(), mold?.let { RealMouth.outline(it, fc.p, photo, ph) }) } catch (x: OutOfMemoryError) { null to "memoria piena" } catch (x: RuntimeException) { null to "non riuscito ($x)" }
                if (made != null) { out.add(made.piece); for (t in made.gone) gone[t] = true; zone = made.zone; cuts.add(made.cut); noses++; if (made.seen) nostrils = true }
                rep.add("naso$tag: ${made?.note ?: why}")
            }
            if (mold != null) {        // un guaio con la bocca non deve costare gli occhi
                progress("Bocca: viso ${nv + 1} di ${faces.size}…", .45f + .5f * nv / faces.size)
                val (made, why) = try { RealMouth.build(mold, whole, turned, fc, photo, ph, sh, tag, nv.toLong(), zone) } catch (x: OutOfMemoryError) { null to "memoria piena" } catch (x: RuntimeException) { null to "non riuscita ($x)" }
                if (made != null) { out.addAll(made.pieces); for (t in made.gone) gone[t] = true; cuts.add(made.cut); mouths++; if (made.open > 0) teeth = true }
                rep.add("bocca$tag: ${made?.note ?: why}")
            }
            if (cuts.isNotEmpty()) trims.add { trim(whole, turned, gone, cuts, "Pelle attorno$tag") }
            if (around != null) {      // anche questi sul modello intero
                progress("Orecchie, capelli e barba: viso ${nv + 1} di ${faces.size}…", .50f + .4f * nv / faces.size)
                try {
                    val hm = faceMold(around.head); val all = Strands.whole(hm, fc.p)
                    if (all == null) rep.add("orecchie e capelli$tag: il viso non si vede abbastanza") else {
                        var hd: Strands.Head? = null; val away = ArrayList<(Double, Double, Double) -> Double>()
                        if (around.hair != null) hd = try { Strands.Head(whole, turned, all, around.hair, if (photo != null && ph != null) Strands.rough(ph.px, photo) else null).takeIf { it.ready } } catch (x: OutOfMemoryError) { rep.add("capelli$tag: memoria piena"); null }
                        if (around.ears != null) for ((l, x) in RealEar.both(earMold(around.ears), hm, whole, turned, fc, tag, hd?.let { h -> { q -> h.hair(q) } }).withIndex()) {
                            val made = x.first; rep.add("orecchio ${SIDE[l]}$tag: ${made?.note ?: x.second}"); if (made == null) continue
                            out.add(made.piece); for (t in made.gone) gone[t] = true; away.add(made.far); ears++; trims.add { trim(whole, made.side, gone, listOf(made.cut), "Pelle attorno all'orecchio ${SIDE[l]}$tag") }
                        }
                        if (around.grow && hd != null) {
                            for (x in out) if (x.name == "Naso$tag" || x.name == "Labbra$tag") hd.over(Body(x.v, x.f, x.v, x.v, x.f).turned(R), x.f)
                            val lo = FloatArray(3) { Float.MAX_VALUE }; val hi = FloatArray(3) { -Float.MAX_VALUE }; for (i in whole.v.indices) { lo[i % 3] = min(lo[i % 3], whole.v[i]); hi[i % 3] = max(hi[i % 3], whole.v[i]) }
                            val (ps, note) = hd.grow(R, tag, away, nv + 1L, min(1.0, hd.W / (0..2).maxOf { hi[it] - lo[it] } / .07)); out.addAll(ps); for (x in ps) x.name.removeSuffix(tag).lowercase().let { if (it !in hairs) hairs.add(it) }; rep.add("peli$tag: $note")
                        } else if (around.grow) rep.add("peli$tag: manca la rete dei capelli")
                    }
                } catch (x: OutOfMemoryError) { rep.add("orecchie e capelli$tag: memoria piena") } catch (x: RuntimeException) { rep.add("orecchie e capelli$tag: non riusciti ($x)") }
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
            val glare = BooleanArray(2)            // sotto un riflesso l'occhio c'è: la forma la dicono i punti della foto, il colore lo presta l'altro
            for (l in 0..1) if (fc.ahead[l] > EyeGlasses.AHEAD) {
                lens[l] = EyeGlasses.find(b, w, fc.expect, l, photo, ph); if (lens[l] != null) continue
                val t = if (photo != null && ph != null && fc.ahead[l] < EyeGlasses.SWOLLEN && EyeGlasses.bright(b, w, p, l)) EyeParts.tones(photo, ph.px, l) else null
                glare[l] = t != null && t.iris == null && (t.white ?: 0.0) > EyeGlasses.GLARE_LIGHT; covered[l] = !glare[l] && t?.iris == null
            }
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
            val tones = Array(2) { if (photo != null && ph != null && trust[it] && !glare[it]) EyeParts.tones(photo, ph.px, it) else EyeParts.Tones(null, null, null) }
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
                    // due pelli quasi alla stessa quota sfarfallano: quella di sotto va via fin dove la nuova la copre
                    fun under() = (0..2).all { c -> val v = b.f[t * 3 + c] * 3; g.s[((w[v + 1] - g.y0) / g.step + .5).toInt().coerceIn(0, g.n - 1) * g.n + ((w[v] - g.x0) / g.step + .5).toInt().coerceIn(0, g.n - 1)] < .372f }
                    val dz = abs(mid(2) - g.z[k])
                    if ((g.s[k] < .27f && dz < .55 * g.L || dz < .05 * g.L && under()) && abs(x - e.cx) < .95 * g.L && abs(y - e.cy) < .95 * g.L) extra[t] = true
                }
                lids[l] = g
                rep.add("${SIDE[l]}$tag: apertura %.3f".format(java.util.Locale.ROOT, g.open))
            }
            for (t in extra.indices) if (extra[t] && b.from[t] < gone.size) gone[b.from[t]] = true
            val (g0, g1) = lids[0] to lids[1]
            EyeParts.together(g0, g1)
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
        for (x in trims) x()?.let { out.add(it) }           // per ultimi: gli occhi possono aver già tolto qualche triangolo
        progress("Finito", 1f)
        return Result(mesh, gone, out, eyes, glasses, brows, rep, mouths, teeth, noses, nostrils, ears = ears, hairs = hairs)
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
