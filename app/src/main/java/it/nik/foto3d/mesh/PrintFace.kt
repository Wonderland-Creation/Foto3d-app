package it.nik.foto3d.mesh

import it.nik.foto3d.mesh.EyeFaces.BROW
import it.nik.foto3d.mesh.EyeFaces.DOWN
import it.nik.foto3d.mesh.EyeFaces.UP
import it.nik.foto3d.mesh.Fields.smooth
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * La pelle nuova di un naso o di una bocca, prima di diventare un pezzo del GLB: punti [P] nella testa raddrizzata, triangoli, quanto si è dentro ([inn]: centimetri
 * nella narice, o quanto si è verso la rima delle labbra), texture. [L] = la misura del pezzo; [far] = quanto (x, y) è lontano, 1 dove la toppa finisce; [high] = la quota del modello lì; [box] = dove si sanno: x, y, lato.
 */
internal class Patch(val P: DoubleArray, val T: IntArray, val inn: DoubleArray, val uv: FloatArray, val tex: Pixels, val L: Double, far: (Double, Double) -> Double, val high: (Double, Double) -> Double, box: DoubleArray) {
    val far = within(box, far)
    companion object { fun within(b: DoubleArray, f: (Double, Double) -> Double) = { x: Double, y: Double -> if (x < b[0] || y < b[1] || x > b[0] + b[2] || y > b[1] + b[2]) 9.0 else f(x, y) } }
}

/**
 * Naso, bocca e occhi veri **dentro** al modello da stampare. [LayeredEyes] li appoggia sul modello a colori come fogli a parte, che una stampante non può fare: qui
 * la pelle vecchia si taglia, la nuova si cuce al suo posto e resta una superficie sola, chiusa. Narici cave ma poco profonde, bocca aperta coi denti attaccati al
 * fondo, occhi in rilievo con l'iride incisa; niente ciglia, cornee e lenti. Le orecchie si cuciono di fianco, capelli e barba diventano ciocche scolpite ([Relief]). Quello che non si riesce a cucire resta com'era.
 */
object PrintFace {
    private const val CAVE = .55           // centimetri di narice da tenere, su un naso vero: più in fondo la testina non arriva e le pareti si assottigliano
    private const val OPEN = .45           // una narice che nella foto la punta copre resta aperta così: un taglietto di tre decimi la stampante lo salta
    private const val THIN = 5.0           // un naso più stretto di così (mm): le narici restano due fossette
    private const val MOUTH = .20          // quanto può andare in fondo una bocca aperta, in larghezze di bocca
    private const val SLOPE = .035         // quanto è larga la discesa dalle labbra ai denti
    private const val SHORE = 3.0          // quanto scende ripido, dentro all'occhio, l'orlo delle palpebre
    private const val LINE = .985          // dove si uniscono le due labbra
    private const val PINNA = .30          // quanto è spesso il padiglione di un orecchio, in centimetri
    private const val WALL = 1.0           // sotto a questi millimetri si spezza: si riempie dietro
    private const val SMALL = 9.0          // un viso più stretto di così (mm) non ha posto per le ciocche
    private val SIDE = arrayOf("destro", "sinistro")
    private const val SHELL = "la pelle del modello è un guscio bucato, non c'è un bordo intero a cui cucire: prima rifai la superficie con Clean Studio"
    /** Come comincia la nota di un modello col viso già fuso: la scrive anche il computer. */
    const val DONE = "Rifatti anche nella forma da stampare:"

    class Result(val mesh: Mesh, val noses: Int, val mouths: Int, val teeth: Boolean, val eyes: Int, val report: List<String>, val shaped: List<List<String>> = emptyList(), val ears: Int = 0, val hairs: List<String> = emptyList()) {
        val changed get() = noses + mouths + eyes + shaped.size + ears + hairs.size > 0
        /** Perché non è cambiato niente, da dire a chi l'ha chiesto. */
        val why get() = if (changed) null else if (report.any { SHELL in it }) SHELL else "su questo modello non c'è un viso da rifare"
        val note get() = if (!changed) null else "$DONE " + listOfNotNull(
            if (shaped.isEmpty()) null else "fisionomia" + (if (shaped.size == 1 && shaped[0].isNotEmpty()) shaped[0].joinToString(", ", " (", ")") else ""),
            if (noses > 0) (if (noses > 1) "$noses nasi" else "naso") else null, if (mouths > 0) (if (mouths > 1) "$mouths bocche" else "bocca") + (if (teeth) " coi denti" else "") else null,
            if (eyes > 0) "occhi ($eyes)" else null, if (ears > 0) (if (ears > 1) "orecchie ($ears)" else "un orecchio") else null, if (hairs.isEmpty()) null else hairs.joinToString(", ") + " in rilievo").joinToString(", ")
    }

    /** [mesh] = il modello chiuso da stampare (mm, Z in su, davanti −Y), coi colori se ci sono; [photo] = la foto principale; [find] = i visi di un'immagine (478 punti in pixel). */
    fun build(mesh: Mesh, photo: Pixels?, find: (Pixels) -> List<FloatArray>, mouth: (() -> ByteArray)?, nose: (() -> ByteArray)?, eyes: Boolean = true, shape: (() -> ByteArray)? = null, around: LayeredEyes.Around? = null, progress: (String, Float) -> Unit = { _, _ -> }): Result {
        val none = { why: String -> Result(mesh, 0, 0, false, 0, listOf(why)) }
        val m = if (mesh.col == null) Mesh(mesh.pos, mesh.idx, clay(mesh)) else mesh; val whole = LayeredEyes.body(m)
        progress("Viso da stampare: guardo la foto…", .02f)
        val seen = if (photo == null) emptyList() else EyeFaces.search(photo, intArrayOf(2, 3), find); if (photo != null && seen.isEmpty()) return none("nessun viso nella foto")
        progress("Viso da stampare: cerco i visi sul modello…", .15f)
        val faces = EyeFaces.onModel(whole, find); if (faces.isEmpty()) return none("nessun viso sul modello")
        val s = LayeredEyes.reshape(m, whole, faces, seen, shape?.let { LayeredEyes.faceMold(it) }, find, mesh.col != null) { t -> progress("Viso da stampare: ${t.replaceFirstChar { it.lowercase() }}", .25f) }
        val now = if (s.made.isEmpty()) mesh else Mesh(s.mesh.pos, mesh.idx, mesh.col)
        val r = onFaces(now, s.whole, s.faces, photo, seen, mouth?.let { LayeredEyes.mold(it) }, nose?.let { LayeredEyes.noseMold(it) }, eyes, around, progress)
        return Result(r.mesh, r.noses, r.mouths, r.teeth, r.eyes, s.report + r.report, s.made.map { it.words }, r.ears, r.hairs)
    }

    /** Un modello senza colori si guarda come una statua illuminata da davanti: i visi si trovano lo stesso. */
    private fun clay(m: Mesh): FloatArray { val n = m.normals(); return FloatArray(m.pos.size) { val i = it / 3 * 3; val c = .22f + .62f * max(0f, -.80f * n[i + 1] + .60f * n[i + 2]) + .16f * abs(n[i + 1]); c * (if (it % 3 == 0) 1f else if (it % 3 == 1) .84f else .74f) } }

    internal fun onFaces(mesh: Mesh, whole: Body, faces: List<EyeFaces.Face>, photo: Pixels?, seen: List<FloatArray>, mold: MouthMold?, noseMold: NoseMold?, withEyes: Boolean, around: LayeredEyes.Around? = null, progress: (String, Float) -> Unit): Result {
        val rep = ArrayList<String>(); var ears = 0; val hairs = ArrayList<String>(); var noses = 0; var mouths = 0; var eyes = 0; var teeth = false; val who = EyeFaces.match(faces, seen)
        var v = whole.v; var f = whole.f; var col = whole.col
        val start = Sheet(DoubleArray(0), f, col).open(); var bad = start
        for ((nv, fc) in faces.withIndex()) {
            if (who[nv].extra) { rep.add("viso ${nv + 1}: nella foto non c'è"); continue }
            val R = fc.R; val ph = who[nv].photo; val tag = if (faces.size == 1) "" else " ${nv + 1}"; val at = (nv + .0f) / faces.size; val part = 1f / faces.size
            var w = Body(v, f, col, NONE, NO).turned(R); var s = finer(Sheet(DoubleArray(w.size) { w[it].toDouble() }, f, col), fc); w = FloatArray(s.v.size) { s.v[it].toFloat() }; var done = false; var nosed = false; var mouthed = false
            fun body(): Body { val x = FloatArray(s.v.size); Fields.par(s.n) { k -> val q = EyeFaces.back(R, s.v[k * 3], s.v[k * 3 + 1], s.v[k * 3 + 2]); for (c in 0..2) x[k * 3 + c] = q[c].toFloat() }; return Body(x, s.f, s.col, Body.normals(x, s.f), NO) }
            var b = body()
            /** Mette la superficie nuova al posto di quella di prima, se è chiusa come lei. */
            fun take(name: String, made: Pair<Sheet?, String>): Boolean {
                val t = made.first; if (t == null) { rep.add("$name$tag: ${made.second}"); return false }
                val left = t.open(); if (left > bad + bad / 100) {          // un modello chiuso resta chiuso; in uno che ha già mille spigoli doppi due in più non cambiano niente
                    rep.add("$name$tag: la cucitura lascia ${left - bad} lati aperti"); return false }
                bad = left; s = t; w = FloatArray(t.v.size) { t.v[it].toFloat() }; b = body(); done = true; rep.add("$name$tag: ${made.second}"); return true
            }
            fun <T> safe(f: () -> Pair<T?, String>): Pair<T?, String> = try { f() } catch (x: OutOfMemoryError) { null to "memoria piena" } catch (x: RuntimeException) { null to "non riuscito ($x)" }
            // capelli e barba si riconoscono dal colore: prima che naso e bocca nuovi lo coprano
            val all = if (around == null) null else Strands.whole(LayeredEyes.faceMold(around.head), fc.p); var hd: Strands.Head? = null
            if (all != null && around!!.hair != null && mesh.col != null) { progress("Viso da stampare: capelli…", .29f + .65f * at)
                hd = try { Strands.Head(b, w, all, around.hair, if (photo != null && ph != null) Strands.rough(ph.px, photo) else null).takeIf { it.ready } } catch (x: OutOfMemoryError) { rep.add("capelli$tag: memoria piena"); null } }
            if (noseMold != null) {
                progress("Viso da stampare: naso…", .30f + .65f * at)
                val (made, why) = safe { RealNose.build(noseMold, b, w, fc, photo, ph, null, BooleanArray(2) { fc.ahead[it] > EyeGlasses.AHEAD }, tag, nv.toLong(), mold?.let { RealMouth.outline(it, fc.p, photo, ph) }, OPEN, false) }
                if (made == null) rep.add("naso$tag: $why") else if (take("naso", safe { graft(s, noseSkin(made.patch, noseMold), made.patch.far, made.patch.high, .95, made.patch.L, 1.1, .12) })) { noses++; nosed = true }
            }
            if (mold != null) {
                progress("Viso da stampare: bocca…", .30f + .65f * (at + .45f * part))
                val (made, why) = safe { RealMouth.build(mold, b, w, fc, photo, ph, null, tag, nv.toLong(), null, !nosed) }
                if (made == null) rep.add("bocca$tag: $why") else if (take("bocca", safe { val (k, no) = mouthSkin(made); if (k == null) null to no else graft(s, k, made.patch.far, made.patch.high, .93, made.patch.L, .8, .12) })) { mouths++; mouthed = true; if (made.open > 0) teeth = true }
            }
            if (withEyes) {
                progress("Viso da stampare: occhi…", .30f + .65f * (at + .75f * part)); val lids = arrayOfNulls<Lid>(2)
                for (l in 0..1) {
                    val e = EyeParts.shape(fc.p, ph, l); val name = "occhio ${SIDE[l]}"
                    if (!e.ok || e.L <= .08 * fc.wide) { rep.add("$name$tag: non si vede"); continue }
                    if (fc.ahead[l] > EyeGlasses.AHEAD) { rep.add("$name$tag: ha davanti gli occhiali o altro"); continue }
                    val z = (UP[l] + DOWN[l]).map { fc.p[it * 3 + 2] }.filter { it.isFinite() }.toDoubleArray(); if (z.isEmpty()) { rep.add("$name$tag: non si vede"); continue }
                    val (g, why) = safe { EyeParts.lid(b, w, LayeredEyes.around(b, w, BooleanArray(b.tris), e.cx - 1.1 * e.L, e.cy - 1.1 * e.L, e.cx + 1.1 * e.L, e.cy + 1.1 * e.L, Fields.median(z) - 2.5 * e.L), l, e, z, null, R).let { it.first to (it.second ?: "") } }
                    if (g == null) rep.add("$name$tag: $why") else lids[l] = g
                }
                // tutti e due o nessuno: uno in rilievo e l'altro impastato si notano più di due impastati
                if (lids.count { it != null } == 1) { rep.add("occhi$tag: se ne può fare uno solo, restano com'erano"); lids.fill(null) }
                val before = s; val was = bad; var good = 0
                EyeParts.together(lids[0], lids[1]); val tones = (0..1).map { if (photo != null && ph != null) EyeParts.tones(photo, ph.px, it).iris else null }; val iris = tones[0] ?: tones[1] ?: doubleArrayOf(.24, .16, .11)
                for (l in 0..1) { val g = lids[l] ?: continue; if (take("occhio ${SIDE[l]}", safe { graft(s, eyeSkin(g, iris), Patch.within(doubleArrayOf(g.x0, g.y0, (g.n - 1) * g.step)) { x, y -> g.at(g.s, x, y) }, { x, y -> g.at(g.z, x, y) }, .37, g.L, .8, .05) })) good++ }
                if (good == 1) { rep.add("occhi$tag: uno solo si lascia cucire, restano com'erano"); s = before; bad = was; w = FloatArray(s.v.size) { s.v[it].toFloat() }; b = body(); done = nosed || mouthed } else eyes += good
            }
            if (around != null) {
                val away = ArrayList<(Double, Double, Double) -> Double>()
                if (all == null) rep.add("orecchie e capelli$tag: il viso non si vede abbastanza") else {
                    if (around.ears != null) {
                        progress("Viso da stampare: orecchie…", .30f + .65f * (at + .85f * part)); val made = try { RealEar.both(LayeredEyes.earMold(around.ears), LayeredEyes.faceMold(around.head), b, w, fc, tag, hd?.let { h -> { q -> h.hair(q) } }) } catch (x: RuntimeException) { rep.add("orecchie$tag: non riuscito ($x)"); emptyList() }
                        for ((l, x) in made.withIndex()) {
                            val g = x.first?.graft; if (g == null) { rep.add("orecchio ${SIDE[l]}$tag: ${x.second}"); continue }; val thin = g.k * PINNA < WALL
                            if (take("orecchio ${SIDE[l]}", safe { val (t, why) = graft(g.aside(s), if (thin) g.full() else g.skin, g.edge, g.high, .93, g.L, .2, .12); t?.let { g.back(it) } to (if (t == null) "attaccato a qualcos'altro (un cappello, una mano) o su pelle bucata: resta com'era" else why + ", " + x.first!!.note + if (thin) ", pieno dietro" else "") })) { ears++; away.add(x.first!!.far) }
                        }
                    }
                    if (around.grow) {
                        progress("Viso da stampare: ciocche…", .30f + .65f * (at + .92f * part))
                        if (mesh.col == null) rep.add("capelli$tag: servono i colori") else if (hd == null) rep.add("capelli$tag: manca la rete dei capelli") else if (hd.W < SMALL) rep.add("capelli$tag: la testa è troppo piccola") else {
                            val c = listOf(Strands.Head.Carve(12), Strands.Head.Carve(6)); hd.follow(w, b.f); val (names, note) = hd.grow(R, tag, away, nv + 1L, 1.0, c); hd = null
                            if (names.isEmpty()) rep.add("capelli$tag: $note") else if (take("capelli", safe { Relief.carve(s, c, away) to note })) for (x in names) x.name.lowercase().let { if (it !in hairs) hairs.add(it) }
                        }
                    }
                }
            }
            if (done) { s = s.crumbs(64); b = body(); v = b.v; f = b.f; col = b.col }
        }
        progress("Viso da stampare: finito", 1f)
        if (noses + mouths + eyes + ears + hairs.size == 0) return Result(mesh, 0, 0, false, 0, rep)
        val out = FloatArray(v.size) { when (it % 3) { 0 -> v[it]; 1 -> -v[it + 1]; else -> v[it - 1] } }        // Y in su → Z in su
        return Result(Mesh(out, f, if (mesh.col == null) null else col), noses, mouths, teeth, eyes, rep, ears = ears, hairs = hairs)
    }

    /** Il viso coi triangoli piccoli: su quelli grandi la pelle nuova, che segue la vecchia, uscirebbe a faccette. */
    private fun finer(s: Sheet, fc: EyeFaces.Face): Sheet {
        val k = (UP[0] + UP[1] + DOWN[0] + DOWN[1] + MouthFit.ALL).filter { EyeFaces.finite(fc.p, it) }; if (k.isEmpty()) return s
        fun lo(c: Int) = k.minOf { fc.p[it * 3 + c] }
        fun hi(c: Int) = k.maxOf { fc.p[it * 3 + c] }
        val a = .10 * fc.wide; val x0 = lo(0) - a; val x1 = hi(0) + a; val y0 = lo(1) - a; val y1 = hi(1) + a; val z0 = lo(2) - 1.5 * a
        return s.refine(.008 * fc.wide) { q, t -> (0..2).all { val p = q.f[t * 3 + it] * 3; q.v[p] in x0..x1 && q.v[p + 1] in y0..y1 && q.v[p + 2] > z0 } }
    }

    /** I segni sui triangoli di [old] (i capelli da dipingere) sui triangoli di [now]: quasi tutti sono gli stessi, gli altri prendono dal più vicino. */
    fun carry(old: Mesh, mark: BooleanArray, now: Mesh): BooleanArray {
        val (lo, hi) = old.bounds(); val n = 128; val cell = max(hi[0] - lo[0], max(hi[1] - lo[1], hi[2] - lo[2])) / n + 1e-6f
        fun mid(m: Mesh, t: Int, c: Int) = (m.pos[m.idx[t * 3] * 3 + c] + m.pos[m.idx[t * 3 + 1] * 3 + c] + m.pos[m.idx[t * 3 + 2] * 3 + c]) / 3
        fun at(m: Mesh, t: Int, c: Int) = ((mid(m, t, c) - lo[c]) / cell).toInt().coerceIn(0, n - 1)
        val start = IntArray(n * n * n + 1); val key = IntArray(old.tCount) { at(old, it, 0) + n * (at(old, it, 1) + n * at(old, it, 2)) }; for (k in key) start[k + 1]++
        for (i in 0 until n * n * n) start[i + 1] += start[i]
        val fill = start.copyOf(); val list = IntArray(old.tCount); for (t in key.indices) list[fill[key[t]]++] = t
        val o = BooleanArray(now.tCount)
        Fields.par(now.tCount) { t ->
            val x = mid(now, t, 0); val y = mid(now, t, 1); val z = mid(now, t, 2); val i = at(now, t, 0); val j = at(now, t, 1); val k = at(now, t, 2); var best = Float.MAX_VALUE; var who = -1; var r = 0
            while (r < n && (who < 0 || best > (r - 1) * cell * (r - 1) * cell)) {        // a gusci: ci si ferma quando più in là non può essercene uno più vicino
                for (c in max(0, k - r)..min(n - 1, k + r)) for (b in max(0, j - r)..min(n - 1, j + r)) for (a in max(0, i - r)..min(n - 1, i + r)) {
                    if (max(abs(a - i), max(abs(b - j), abs(c - k))) != r) continue
                    val g = a + n * (b + n * c); for (q in start[g] until start[g + 1]) { val u = list[q]; val dx = mid(old, u, 0) - x; val dy = mid(old, u, 1) - y; val dz = mid(old, u, 2) - z; val d = dx * dx + dy * dy + dz * dz; if (d < best) { best = d; who = u } }
                }
                r++
            }
            o[t] = who >= 0 && mark[who]
        }
        return o
    }

    private val NONE = FloatArray(0); private val NO = IntArray(0)

    // ------------------------------------------------------------------ il trapianto
    /**
     * Al posto della pelle di [s] fino alla linea [far] = [c] mette [patch], tagliata alla stessa linea. [deep] = fin quanto dietro alla superficie davanti può andare la pelle da
     * togliere, in [L]: pieghe, narici e bocche del motore se ne vanno con lei. [band] = quanto attorno alla linea si infittisce.
     */
    private fun graft(s: Sheet, patch: Sheet, far: (Double, Double) -> Double, high: (Double, Double) -> Double, c: Double, L: Double, deep: Double, band: Double): Pair<Sheet?, String> {
        var why = "contorno spezzato"; val steps = doubleArrayOf(c, c - .2 * band, c - .5 * band, c - .8 * band)
        for (k in steps) {
            val r = s.refine(.04 * L) { q, t -> var x = 0.0; var y = 0.0; var z = 0.0; for (i in 0..2) { val p = q.f[t * 3 + i] * 3; x += q.v[p] / 3; y += q.v[p + 1] / 3; z += q.v[p + 2] / 3 }; val d = abs(z - high(x, y)); d < deep * L && abs(far(x, y) - k) < band }
            val mine = BooleanArray(r.n) { val x = r.v[it * 3]; val y = r.v[it * 3 + 1]; val d = r.v[it * 3 + 2] - high(x, y); d > -deep * L && d < .9 * L && far(x, y) < k + 4 * band }
            val cut = r.split({ mine[it] }) { x, y, _, _ -> far(x, y) - k }; val A = cut.s
            val seeds = IntList(1024); for (t in 0 until A.tris) if (cut.side[t] < 0) { var x = 0.0; var y = 0.0; var z = 0.0; for (i in 0..2) { val p = A.f[t * 3 + i] * 3; x += A.v[p] / 3; y += A.v[p + 1] / 3; z += A.v[p + 2] / 3 }; if (abs(z - high(x, y)) < .03 * L && far(x, y) < k - .4 * band) seeds.add(t) }
            val off = A.flood(seeds.toArray()) { cut.side[it] < 0 }; val (left, rims) = A.without(off)
            // il bordo giusto è quello davanti: gli altri sono buchi verso l'interno, e si tappano
            val main = rims.firstOrNull { q -> Fields.median(DoubleArray(q.size) { abs(left.v[q[it] * 3 + 2] - high(left.v[q[it] * 3], left.v[q[it] * 3 + 1])) }) < .03 * L && Fields.median(DoubleArray(q.size) { abs(far(left.v[q[it] * 3], left.v[q[it] * 3 + 1]) - k) }) < .2 * band } ?: run { why = SHELL; null } ?: continue
            val extra = rims.filter { it !== main }; if (extra.any { left.length(it) > .6 * L }) { why = SHELL; continue }
            val kept = IntList(left.f.size); for (x in left.f) kept.add(x); val hole = left.fill(kept, extra)
            val B0 = patch.split({ true }) { x, y, _, _ -> far(x, y) - k }; val B1 = B0.s
            var core = -1; var least = 1e300; for (t in 0 until B1.tris) if (B0.side[t] < 0) { val p = B1.f[t * 3] * 3; val d = far(B1.v[p], B1.v[p + 1]); if (d < least) { least = d; core = t } }
            if (core < 0) continue; val on = B1.flood(intArrayOf(core)) { B0.side[it] < 0 }; val B = B1.only { on[it] }; val edge = B.rims() ?: continue; if (edge.size != 1) { why = "la pelle nuova ha ${edge.size} bordi"; continue }
            if (left.length(main) < .7 * B.length(edge[0])) { why = SHELL; continue }
            val made = hole.sew(main, B, edge[0], .10 * L) ?: continue
            return made.only { true } to "cucito su %d punti".format(main.size)
        }
        return null to why
    }

    // ------------------------------------------------------------------ le tre toppe
    /** I colori di una texture nei punti che la usano. */
    private fun paint(p: Patch) = FloatArray(p.P.size) { val i = it / 3; val x = (p.uv[i * 2] * p.tex.w).toInt().coerceIn(0, p.tex.w - 1); val y = (p.uv[i * 2 + 1] * p.tex.h).toInt().coerceIn(0, p.tex.h - 1); ((p.tex.argb[y * p.tex.w + x] shr (16 - 8 * (it % 3))) and 255) / 255f }

    /** Il naso con le narici che finiscono presto, chiuse da un fondo. */
    private fun noseSkin(p: Patch, m: NoseMold): Sheet {
        val c = if (p.L < THIN) .18 else CAVE; val s = Sheet(p.P, p.T, paint(p), p.inn).split({ true }) { _, _, _, t -> t - c }; val o = s.s.only { s.side[it] < 0 }
        val rims = o.rims() ?: throw IllegalStateException("narici spezzate"); val f = IntList(o.f.size + 512); for (i in o.f) f.add(i)
        return o.fill(f, rims.filter { r -> r.all { o.tag!![it] > c - .02 } })
    }

    /** Le labbra, chiuse sulla rima; se la bocca è aperta il fondo è quello che si vede da davanti: denti, gengive e lingua attaccati. */
    private fun mouthSkin(made: RealMouth.Made): Pair<Sheet?, String> {
        val p = made.patch; val W = p.L; val s = Sheet(p.P, p.T, paint(p), p.inn).split({ true }) { _, _, _, t -> t - LINE }; val out = biggest(s.s) { s.side[it] < 0 } ?: return null to "rima spezzata"; val lips = s.s.only { out[it] }          // oltre la rima lo stampo gira indietro, dietro alle labbra
        val rims = lips.rims() ?: return null to "rima spezzata"; val ring = rims.filter { r -> r.all { lips.tag!![it] > LINE - .02 } }; if (ring.isEmpty() || ring.drop(1).any { lips.length(it) > .1 * W }) return null to "rima in pezzi: " + ring.joinToString { "%d punti, %.2f".format(java.util.Locale.ROOT, it.size, lips.length(it) / W) }
        val r = ring[0]
        if (made.open <= 0) {          // chiusa: il labbro di sopra si cuce a quello di sotto, da un angolo all'altro
            val a = r.indices.minByOrNull { lips.v[r[it] * 3] }!!; val b = r.indices.maxByOrNull { lips.v[r[it] * 3] }!!
            fun walk(from: Int, to: Int): IntArray { val o = IntList(r.size); var i = from; while (true) { o.add(r[i]); if (i == to) break; i = (i + 1) % r.size }; return o.toArray() }
            val one = walk(a, b); val two = walk(b, a).reversedArray(); fun mean(q: IntArray) = q.sumOf { lips.v[it * 3 + 1] } / q.size
            val up = if (mean(one) >= mean(two)) one else two; val low = if (up === one) two else one
            val f = IntList(lips.f.size + r.size * 3); for (i in lips.f) f.add(i); lips.zip(f, up, low); return Sheet(lips.v, f.toArray(), lips.col) to ""
        }
        // aperta: si guarda dentro da davanti, e si riporta tutto poco dietro alle labbra
        val x0 = r.minOf { lips.v[it * 3] }; val x1 = r.maxOf { lips.v[it * 3] }; val y0 = r.minOf { lips.v[it * 3 + 1] }; val y1 = r.maxOf { lips.v[it * 3 + 1] }; val st = W / 170; val n = (max(x1 - x0, y1 - y0) / st).toInt() + 7; val ox = x0 - 3 * st; val oy = y0 - 3 * st
        val zr = Fields.median(DoubleArray(r.size) { lips.v[r[it] * 3 + 2] }); val z = FloatArray(n * n) { Float.NaN }; val col = FloatArray(n * n * 3)
        for (q in made.inner) { val g = RealMouth.raster(q.v, q.f, ox, oy, st, n); for (k in z.indices) if (g.seen(k) && (z[k].isNaN() || g.z[k] > z[k])) { z[k] = g.z[k]; val t = g.tri[k] * 3; for (c in 0..2) col[k * 3 + c] = toScreen(g.w1[k] * q.col[q.f[t] * 3 + c] + g.w2[k] * q.col[q.f[t + 1] * 3 + c] + (1 - g.w1[k] - g.w2[k]) * q.col[q.f[t + 2] * 3 + c]) } }
        val deep = MOUTH * W; val h = Fields.gauss(FloatArray(n * n) { if (z[it].isNaN()) (zr - deep).toFloat() else { val d = zr - z[it]; (zr - (if (d > 0) deep * tanh(d / deep) else d)).toFloat() } }, n, n, .7f)
        val C = DoubleArray(r.size * 2) { lips.v[r[it / 2] * 3 + it % 2] }
        /** Quanto si è fuori dalla rima (sotto zero = dentro), e a che quota è lì. */
        fun out(x: Double, y: Double, z: DoubleArray? = null): Double { var d = 1e300; for (i in r.indices) { val j = (i + 1) % r.size; val ax = C[i * 2]; val ay = C[i * 2 + 1]; val dx = C[j * 2] - ax; val dy = C[j * 2 + 1] - ay; val l = dx * dx + dy * dy; val t = if (l > 0) (((x - ax) * dx + (y - ay) * dy) / l).coerceIn(0.0, 1.0) else 0.0; val q = hypot(ax + dx * t - x, ay + dy * t - y); if (q < d) { d = q; z?.set(0, lips.v[r[i] * 3 + 2] * (1 - t) + lips.v[r[j] * 3 + 2] * t) } }; return if (EyeParts.inside(C, x, y)) -d else d }
        Fields.par(n) { j -> val e = DoubleArray(1); for (i in 0 until n) { val d = -out(ox + st * i, oy + st * j, e); val t = smooth(d / (SLOPE * W)); val k = j * n + i; h[k] = (e[0] * (1 - t) + h[k] * t).toFloat() } }              // dalle labbra ai denti si scende in pendenza, non a strapiombo
        val grid = grid(n, ox, oy, st, h, col) { true }.split({ true }) { x, y, _, _ -> out(x, y) }; val G = grid.s; val comp = biggest(G) { grid.side[it] < 0 } ?: return null to "apertura troppo sottile"; val D0 = G.only { comp[it] }; val edge = D0.rims() ?: return null to "apertura spezzata"; if (edge.size != 1) return null to "apertura in ${edge.size} pezzi"
        for (i in edge[0]) { val j = r.minByOrNull { hypot(lips.v[it * 3] - D0.v[i * 3], lips.v[it * 3 + 1] - D0.v[i * 3 + 1]) }!!; D0.v[i * 3 + 2] = lips.v[j * 3 + 2] }            // il fondo parte dalla rima
        return lips.sew(r, D0, edge[0]) to "rima non cucita"
    }

    /** L'occhio in rilievo: palpebre e bulbo in una superficie sola, l'iride un gradino sotto e la pupilla un altro. */
    private fun eyeSkin(g: Lid, iris: DoubleArray): Sheet {
        val n = g.n; val L = g.L; val h = shored(g); val col = FloatArray(n * n * 3); val step = min(max(.045 * L, .30), .07 * L); val white = floatArrayOf(.90f, .88f, .85f)
        for (k in 0 until n * n) {
            val x = g.x0 + g.step * (k % n); val y = g.y0 + g.step * (k / n); val d2 = (x - g.o[0]) * (x - g.o[0]) + (y - g.o[1]) * (y - g.o[1]); val q = hypot(x - g.look[0], y - g.look[1]) / g.ri; for (c in 0..2) col[k * 3 + c] = g.col[c][k].coerceIn(0f, 1f)
            if (g.s[k] < .05f && d2 < g.R * g.R) { val z = g.o[2] + sqrt(g.R * g.R - d2) - step * smooth((1 - q) / .14 + .5) - step * smooth((EyeParts.PUPIL - q) / .16 + .5)
                if (z > h[k]) { h[k] = z.toFloat(); for (c in 0..2) col[k * 3 + c] = if (q < EyeParts.PUPIL) .03f else if (q < 1) iris[c].toFloat() else white[c] } }
        }
        val jump = max(1, (.09 / g.step).toInt()).coerceAtMost(2); if (jump == 1) return grid(n, g.x0, g.y0, g.step, h, col) { g.s[it] < .46f }
        val m = (n - 1) / jump + 1; fun of(k: Int) = k / m * jump * n + k % m * jump
        return grid(m, g.x0, g.y0, g.step * jump, FloatArray(m * m) { h[of(it)] }, FloatArray(m * m * 3) { col[of(it / 3) * 3 + it % 3] }) { g.s[of(it)] < .46f }
    }

    /** Le quote delle palpebre, puntellate da dentro: dove il bulbo è incassato l'orlo resterebbe un foglietto di due decimi, qui invece scende in pendenza. */
    private fun shored(g: Lid): FloatArray {
        val n = g.n; val h = FloatArray(n * n) { if (g.s[it] >= 0) g.H[it] else -1e9f }; val a = (SHORE * g.step).toFloat(); val b = a * 1.4142f
        repeat(2) {
            for (j in 1 until n - 1) for (i in 1 until n - 1) { val k = j * n + i; if (g.s[k] < 0) h[k] = max(h[k], max(max(h[k - 1], h[k - n]) - a, max(h[k - n - 1], h[k - n + 1]) - b)) }
            for (j in n - 2 downTo 1) for (i in n - 2 downTo 1) { val k = j * n + i; if (g.s[k] < 0) h[k] = max(h[k], max(max(h[k + 1], h[k + n]) - a, max(h[k + n + 1], h[k + n - 1]) - b)) }
        }
        return FloatArray(n * n) { max(h[it], g.H[it]) }
    }

    /** Una griglia di quote come superficie, dove [on]. */
    internal fun grid(n: Int, x0: Double, y0: Double, st: Double, h: FloatArray, col: FloatArray, on: (Int) -> Boolean): Sheet {
        val f = IntList(n * n * 6)
        for (j in 0 until n - 1) for (i in 0 until n - 1) { val a = j * n + i; val b = a + 1; val e = a + n; val d = e + 1; if (!(on(a) && on(b) && on(e) && on(d))) continue; for (x in if (abs(h[a] - h[d]) <= abs(h[b] - h[e])) intArrayOf(a, b, d, a, d, e) else intArrayOf(a, b, e, b, d, e)) f.add(x) }
        return Sheet(DoubleArray(n * n * 3) { val k = it / 3; when (it % 3) { 0 -> x0 + st * (k % n); 1 -> y0 + st * (k / n); else -> h[k].toDouble() } }, f.toArray(), col).only { true }
    }

    /** Il pezzo più grande fra i triangoli [ok]. */
    private fun biggest(s: Sheet, ok: (Int) -> Boolean): BooleanArray? {
        val done = BooleanArray(s.tris); var best: BooleanArray? = null; var most = 0
        for (t in 0 until s.tris) if (!done[t] && ok(t)) { val q = s.flood(intArrayOf(t), ok); var c = 0; for (i in q.indices) if (q[i]) { done[i] = true; c++ }; if (c > most) { most = c; best = q } }
        return best
    }
}
